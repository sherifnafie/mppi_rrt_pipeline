import jax
import jax.numpy as jnp
import numpy as np
import mujoco
try:
    from mujoco import mjx  # type: ignore
except Exception:  # pragma: no cover - only triggers on old mujoco builds
    mjx = None

from .config import BASE_DOFS


def build_rollout_fn(
    mjx_model,
    cfg,
    dt: float,
    active_qpos_mask: jnp.ndarray,
    active_ctrl_mask: jnp.ndarray,
    ctrl_to_qvel: jnp.ndarray,
    base_cost_weights: jnp.ndarray,
    ee_body_id: int,
    ee_upright_axis: np.ndarray,
    backend: str | None = None,
):
    """
    Returns a JIT-compiled batched rollout evaluator using proper MJX patterns:
    - Creates template data ONCE, then batches via tree operations
    - Uses jax.lax.scan for efficient time stepping
    - Vmaps over control sequences, not data creation

    Path tracking is performed in base space only (first BASE_DOFS).
    Arm pose cost incentivizes keeping the arm near a supplied target pose.
    """
    if mjx is None:
        raise RuntimeError("MJX not available; cannot build rollout fn. Upgrade mujoco for GPU MJX support.")

    horizon = cfg.horizon
    num_samples = cfg.num_samples
    collision_penalty = jnp.asarray(cfg.collision_penalty, dtype=jnp.float32)
    control_penalty = jnp.asarray(cfg.control_penalty, dtype=jnp.float32)
    spill_penalty = jnp.asarray(cfg.spill_penalty, dtype=jnp.float32)
    terminal_weight = jnp.asarray(cfg.terminal_weight, dtype=jnp.float32)
    ee_id = ee_body_id if ee_body_id is not None else -1
    ee_axis = jnp.asarray(ee_upright_axis, dtype=jnp.float32)
    ee_axis = ee_axis / (jnp.linalg.norm(ee_axis) + 1e-8)

    ctrl_low = jnp.asarray(mjx_model.actuator_ctrlrange[:, 0], dtype=jnp.float32)
    ctrl_high = jnp.asarray(mjx_model.actuator_ctrlrange[:, 1], dtype=jnp.float32)

    # Create template data ONCE - will be batched at runtime
    _template_data = mjx.make_data(mjx_model)

    def interpolate_base_by_distance(base_path: jnp.ndarray, path_distances: jnp.ndarray, s: jnp.ndarray) -> jnp.ndarray:
        """Interpolate along the base path using cumulative distance coordinates."""
        total_length = path_distances[-1]
        s_clamped = jnp.clip(s, 0.0, total_length)
        idx = jnp.searchsorted(path_distances, s_clamped, side="right") - 1
        idx = jnp.clip(idx, 0, base_path.shape[0] - 2)
        s0 = path_distances[idx]
        s1 = path_distances[idx + 1]
        alpha = (s_clamped - s0) / jnp.maximum(s1 - s0, 1e-6)
        return (1.0 - alpha) * base_path[idx] + alpha * base_path[idx + 1]

    def spill_cost(xmat_row: jnp.ndarray) -> jnp.ndarray:
        rot = xmat_row.reshape(3, 3)
        z_component = jnp.dot(rot[2, :], ee_axis)
        return jnp.maximum(0.0, 1.0 - z_component)

    # Pre-define batched forward (vmapped) so MJX sees per-sample data.
    @jax.vmap
    def _batched_forward(data):
        return mjx.forward(mjx_model, data)

    def batched_rollout(
        qpos0: jnp.ndarray,
        u_samples: jnp.ndarray,  # Shape: (num_samples, horizon, nu)
        base_path: jnp.ndarray,
        path_distances: jnp.ndarray,
        base_goal: jnp.ndarray,
        s0: jnp.ndarray,
        desired_speed: jnp.ndarray,
        arm_target: jnp.ndarray,
        arm_weight: jnp.ndarray,
        ) -> jnp.ndarray:
        """
        Batched rollout using proper MJX patterns for GPU efficiency.
        Uses lightweight kinematic integration (qpos += ctrl * dt) plus mjx.forward
        for contacts, matching the CPU fallback behavior for speed.
        Returns costs array of shape (num_samples,).
        """
        n_samples = u_samples.shape[0]
        nq = qpos0.shape[0]
        nv = _template_data.qvel.shape[0]

        # Batch initial state: replicate qpos0 across all samples
        batched_qpos = jnp.broadcast_to(qpos0, (n_samples, nq))
        batched_qvel = jnp.zeros((n_samples, nv), dtype=jnp.float32)

        # Create batched data by broadcasting template
        batched_data = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (n_samples,) + x.shape),
            _template_data
        ).replace(qpos=batched_qpos, qvel=batched_qvel)

        # Initialize per-sample state
        batched_s = jnp.full((n_samples,), s0, dtype=jnp.float32)
        batched_cost = jnp.zeros((n_samples,), dtype=jnp.float32)

        def step_fn(carry, t):
            """Single time step across all samples in parallel."""
            data, s_batch, cost_batch = carry

            # Get controls for this timestep: (n_samples, nu)
            ctrl_batch = u_samples[:, t, :] * active_ctrl_mask
            ctrl_batch = jnp.clip(ctrl_batch, ctrl_low, ctrl_high)
            # Simple kinematic integration (ctrl -> qvel via actuator gear).
            qvel_batch = ctrl_batch * ctrl_to_qvel
            new_qpos = data.qpos + qvel_batch * dt
            data = data.replace(ctrl=ctrl_batch, qpos=new_qpos, qvel=jnp.zeros_like(data.qvel))
            data = _batched_forward(data)

            # Vectorized cost computation (no vmap needed - pure array ops)
            # Base path tracking - vectorized interpolation
            total_length = path_distances[-1]
            s_clamped = jnp.clip(s_batch, 0.0, total_length)
            idx = jnp.searchsorted(path_distances, s_clamped, side="right") - 1
            idx = jnp.clip(idx, 0, base_path.shape[0] - 2)
            s0_interp = path_distances[idx]
            s1_interp = path_distances[idx + 1]
            alpha = (s_clamped - s0_interp) / jnp.maximum(s1_interp - s0_interp, 1e-6)
            desired_base = (1.0 - alpha[:, None]) * base_path[idx] + alpha[:, None] * base_path[idx + 1]

            current_base = data.qpos[:, :BASE_DOFS]
            base_err = (current_base - desired_base) * active_qpos_mask[:BASE_DOFS]
            base_cost = jnp.sum(base_err * base_cost_weights * base_err, axis=1)

            # Arm pose cost
            current_arm = data.qpos[:, BASE_DOFS:]
            arm_err = current_arm - arm_target
            arm_cost = arm_weight * jnp.sum(arm_err * arm_err, axis=1)

            # Control penalty
            ctrl_cost = control_penalty * jnp.sum(ctrl_batch * ctrl_batch, axis=1)

            # Collision penalty
            collision_cost = collision_penalty * jnp.where(data.ncon > 0, 1.0, 0.0)

            step_cost = base_cost + arm_cost + ctrl_cost + collision_cost

            # Spill cost if ee_id is valid
            if ee_id >= 0:
                # Vectorized spill cost: align configured EE axis with +world Z.
                ee_xmat = data.xmat[:, ee_id, :].reshape(-1, 3, 3)
                z_component = jnp.sum(ee_xmat[:, 2, :] * ee_axis[None, :], axis=1)
                tilt = 1.0 - z_component
                step_cost = step_cost + spill_penalty * jnp.maximum(0.0, tilt)

            cost_batch = cost_batch + step_cost
            s_batch = s_batch + desired_speed * dt

            return (data, s_batch, cost_batch), None

        # Run all timesteps using scan
        (final_data, _, final_cost), _ = jax.lax.scan(
            step_fn,
            (batched_data, batched_s, batched_cost),
            jnp.arange(horizon)
        )

        # Terminal cost
        final_base = final_data.qpos[:, :BASE_DOFS]
        final_base_err = (final_base - base_goal) * active_qpos_mask[:BASE_DOFS]
        terminal_cost = terminal_weight * jnp.sum(final_base_err * final_base_err, axis=1)

        return final_cost + terminal_cost

    return jax.jit(batched_rollout, backend=backend) if backend else jax.jit(batched_rollout)


def build_rollout_fn_cpu(
    model: mujoco.MjModel,
    cfg,
    dt: float,
    active_qpos_mask: jnp.ndarray,
    active_ctrl_mask: jnp.ndarray,
    ctrl_to_qvel: jnp.ndarray,
    base_cost_weights: jnp.ndarray,
    ee_body_id: int,
    ee_upright_axis: np.ndarray,
):
    """
    Slower CPU fallback using plain MuJoCo (no JAX/MJX available).
    Path tracking is performed in base space only (first BASE_DOFS).
    Arm pose cost incentivizes keeping the arm near a supplied target pose.
    """
    horizon = cfg.horizon
    collision_penalty = float(cfg.collision_penalty)
    control_penalty = float(cfg.control_penalty)
    spill_penalty = float(cfg.spill_penalty)
    terminal_weight = float(cfg.terminal_weight)
    ee_id = ee_body_id if ee_body_id is not None else -1
    active_q_mask_np = np.asarray(active_qpos_mask, dtype=float)
    active_ctrl_mask_np = np.asarray(active_ctrl_mask, dtype=float)
    base_w_np = np.asarray(base_cost_weights, dtype=float)
    ctrl_to_qvel_np = np.asarray(ctrl_to_qvel, dtype=float)
    ctrl_low = np.asarray(model.actuator_ctrlrange[:, 0], dtype=float)
    ctrl_high = np.asarray(model.actuator_ctrlrange[:, 1], dtype=float)
    ee_axis = np.asarray(ee_upright_axis, dtype=float)
    ee_norm = np.linalg.norm(ee_axis)
    if ee_norm < 1e-8:
        ee_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        ee_axis = ee_axis / ee_norm

    def interpolate_base(base_path_np: np.ndarray, path_distances: np.ndarray, s: float) -> np.ndarray:
        """
        CPU version of the distance-based interpolation for base path.
        """
        if base_path_np.shape[0] == 1:
            return base_path_np[0]

        total_length = path_distances[-1] if path_distances.size > 0 else 0.0
        s_clamped = np.clip(s, 0.0, total_length)

        idx = int(np.searchsorted(path_distances, s_clamped, side="right") - 1)
        idx = int(np.clip(idx, 0, base_path_np.shape[0] - 2))

        s0 = path_distances[idx]
        s1 = path_distances[idx + 1]
        denom = max(s1 - s0, 1e-6)
        alpha = (s_clamped - s0) / denom
        return (1.0 - alpha) * base_path_np[idx] + alpha * base_path_np[idx + 1]

    def spill_cost(xmat_row: np.ndarray) -> float:
        rot = xmat_row.reshape(3, 3)
        z_component = float(np.dot(rot[2, :], ee_axis))
        tilt = 1.0 - z_component
        return max(0.0, float(tilt))

    def rollout(qpos0, u_samples, base_path, path_distances, base_goal, s0, desired_speed, arm_target, arm_weight):
        costs = []
        data = mujoco.MjData(model)
        arm_target_np = np.asarray(arm_target, dtype=float)
        arm_weight_f = float(arm_weight)
        for u_seq in u_samples:
            qpos = np.array(qpos0, dtype=float)
            s = float(s0)
            cost = 0.0
            for t in range(horizon):
                ctrl = u_seq[t] * active_ctrl_mask_np
                ctrl = np.clip(ctrl, ctrl_low, ctrl_high)
                qvel = ctrl * ctrl_to_qvel_np

                # Simple kinematic integration; avoids dynamic simulation cost.
                qpos = qpos + qvel * dt
                qpos = np.asarray(qpos, dtype=float)

                data.qpos[:] = qpos
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)

                # Base path tracking: only track first BASE_DOFS against base path
                desired_base = interpolate_base(base_path, path_distances, s)
                current_base = qpos[:BASE_DOFS]
                base_err = (current_base - desired_base) * active_q_mask_np[:BASE_DOFS]
                cost += float(np.dot(base_err * base_w_np, base_err))

                # Arm pose cost: incentivize keeping arm near target
                current_arm = qpos[BASE_DOFS:]
                arm_err = current_arm - arm_target_np
                cost += arm_weight_f * float(np.dot(arm_err, arm_err))

                # Control effort penalty
                cost += control_penalty * float(np.dot(ctrl, ctrl))

                if data.ncon > 0:
                    cost += collision_penalty
                if ee_id >= 0:
                    cost += spill_penalty * spill_cost(np.array(data.xmat[ee_id]))

                s += desired_speed * dt

            # Terminal cost: base goal only
            final_base = qpos[:BASE_DOFS]
            final_base_err = (final_base - base_goal) * active_q_mask_np[:BASE_DOFS]
            cost += terminal_weight * float(np.dot(final_base_err, final_base_err))
            costs.append(cost)
        return np.asarray(costs, dtype=float)

    return rollout
