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
    base_cost_weights: jnp.ndarray,
    tucked_arm_pose: jnp.ndarray,
    arm_pose_weight: float,
    ee_body_id: int,
):
    """
    Returns a JIT + vmap-ed rollout evaluator:
    - integrates controls on MJX
    - accumulates base path tracking, arm pose, control effort, collision, spill, and terminal costs

    Path tracking is performed in base space only (first BASE_DOFS).
    Arm pose cost incentivizes keeping the arm in a tucked configuration.
    """
    if mjx is None:
        raise RuntimeError("MJX not available; cannot build rollout fn. Upgrade mujoco for GPU MJX support.")
    horizon = cfg.horizon
    collision_penalty = jnp.asarray(cfg.collision_penalty, dtype=jnp.float32)
    control_penalty = jnp.asarray(cfg.control_penalty, dtype=jnp.float32)
    spill_penalty = jnp.asarray(cfg.spill_penalty, dtype=jnp.float32)
    terminal_weight = jnp.asarray(cfg.terminal_weight, dtype=jnp.float32)
    arm_weight = jnp.asarray(arm_pose_weight, dtype=jnp.float32)
    ee_id = ee_body_id if ee_body_id is not None else -1

    def interpolate_base_by_distance(base_path: jnp.ndarray, path_distances: jnp.ndarray, s: jnp.ndarray) -> jnp.ndarray:
        """
        Interpolate along the base path using cumulative distance coordinates.
        s is clamped into [0, total_length] before interpolation.
        Returns base pose (x, y, yaw).
        """
        if base_path.shape[0] == 1:
            return base_path[0]

        total_length = path_distances[-1] if path_distances.shape[0] > 0 else jnp.array(0.0, dtype=jnp.float32)
        s_clamped = jnp.clip(s, 0.0, total_length)

        idx = jnp.searchsorted(path_distances, s_clamped, side="right") - 1
        idx = jnp.clip(idx, 0, base_path.shape[0] - 2)

        s0 = path_distances[idx]
        s1 = path_distances[idx + 1]
        denom = jnp.maximum(s1 - s0, 1e-6)
        alpha = (s_clamped - s0) / denom

        b0 = base_path[idx]
        b1 = base_path[idx + 1]
        return (1.0 - alpha) * b0 + alpha * b1

    def spill_cost(xmat_row: jnp.ndarray) -> jnp.ndarray:
        rot = xmat_row.reshape(3, 3)
        up_world = rot[:, 2]
        tilt = 1.0 - up_world[2]
        return jnp.maximum(0.0, tilt)

    def single_rollout(
        qpos0: jnp.ndarray,
        u_seq: jnp.ndarray,
        base_path: jnp.ndarray,
        path_distances: jnp.ndarray,
        base_goal: jnp.ndarray,
        s0: jnp.ndarray,
        desired_speed: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Roll out one control sequence and accumulate costs.
        Base tracking uses the base path, arm pose cost uses tucked_arm_pose.
        """
        d = mjx.make_data(mjx_model)
        d = d.replace(qpos=qpos0, qvel=jnp.zeros_like(d.qvel))
        s = s0
        cost = 0.0
        for _ in range(horizon):
            ctrl = u_seq[0] * active_ctrl_mask
            u_seq = jnp.roll(u_seq, -1, axis=0)
            d = d.replace(ctrl=ctrl)
            d = mjx.step(mjx_model, d)

            # Base path tracking: only track first BASE_DOFS against base path
            desired_base = interpolate_base_by_distance(base_path, path_distances, s)
            current_base = d.qpos[:BASE_DOFS]
            base_err = (current_base - desired_base) * active_qpos_mask[:BASE_DOFS]
            cost += jnp.dot(base_err * base_cost_weights, base_err)

            # Arm pose cost: incentivize keeping arm in tucked pose
            current_arm = d.qpos[BASE_DOFS:]
            arm_err = current_arm - tucked_arm_pose
            cost += arm_weight * jnp.dot(arm_err, arm_err)

            # Control effort penalty
            cost += control_penalty * jnp.dot(ctrl, ctrl)

            # Penalties that do not terminate the rollout.
            cost += collision_penalty * jnp.where(d.ncon > 0, 1.0, 0.0)
            if ee_id >= 0:
                cost += spill_penalty * spill_cost(d.xmat[ee_id])

            s = s + desired_speed * dt

        # Terminal cost: base goal only (arm goal handled separately via arm_pose_cost)
        final_base = d.qpos[:BASE_DOFS]
        final_base_err = (final_base - base_goal) * active_qpos_mask[:BASE_DOFS]
        cost += terminal_weight * jnp.dot(final_base_err, final_base_err)
        return cost

    return jax.jit(
        jax.vmap(
            single_rollout,
            in_axes=(None, 0, None, None, None, None, None),
        )
    )


def build_rollout_fn_cpu(
    model: mujoco.MjModel,
    cfg,
    dt: float,
    active_qpos_mask: jnp.ndarray,
    active_ctrl_mask: jnp.ndarray,
    base_cost_weights: jnp.ndarray,
    tucked_arm_pose: jnp.ndarray,
    arm_pose_weight: float,
    ee_body_id: int,
):
    """
    Slower CPU fallback using plain MuJoCo (no JAX/MJX available).
    Path tracking is performed in base space only (first BASE_DOFS).
    Arm pose cost incentivizes keeping the arm in a tucked configuration.
    """
    horizon = cfg.horizon
    collision_penalty = float(cfg.collision_penalty)
    control_penalty = float(cfg.control_penalty)
    spill_penalty = float(cfg.spill_penalty)
    terminal_weight = float(cfg.terminal_weight)
    arm_weight = float(arm_pose_weight)
    ee_id = ee_body_id if ee_body_id is not None else -1
    active_q_mask_np = np.asarray(active_qpos_mask, dtype=float)
    active_ctrl_mask_np = np.asarray(active_ctrl_mask, dtype=float)
    base_w_np = np.asarray(base_cost_weights, dtype=float)
    tucked_arm_np = np.asarray(tucked_arm_pose, dtype=float)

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
        up_world = rot[:, 2]
        tilt = 1.0 - up_world[2]
        return max(0.0, float(tilt))

    def rollout(qpos0, u_samples, base_path, path_distances, base_goal, s0, desired_speed):
        costs = []
        data = mujoco.MjData(model)
        for u_seq in u_samples:
            qpos = np.array(qpos0, dtype=float)
            s = float(s0)
            cost = 0.0
            for t in range(horizon):
                ctrl = u_seq[t] * active_ctrl_mask_np

                # Simple kinematic integration; avoids dynamic simulation cost.
                qpos = qpos + ctrl * dt
                qpos = np.asarray(qpos, dtype=float)

                data.qpos[:] = qpos
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)

                # Base path tracking: only track first BASE_DOFS against base path
                desired_base = interpolate_base(base_path, path_distances, s)
                current_base = qpos[:BASE_DOFS]
                base_err = (current_base - desired_base) * active_q_mask_np[:BASE_DOFS]
                cost += float(np.dot(base_err * base_w_np, base_err))

                # Arm pose cost: incentivize keeping arm in tucked pose
                current_arm = qpos[BASE_DOFS:]
                arm_err = current_arm - tucked_arm_np
                cost += arm_weight * float(np.dot(arm_err, arm_err))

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
