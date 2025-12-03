import jax
import jax.numpy as jnp
import numpy as np
import mujoco
try:
    from mujoco import mjx  # type: ignore
except Exception:  # pragma: no cover - only triggers on old mujoco builds
    mjx = None


def build_rollout_fn(
    mjx_model,
    cfg,
    dt: float,
    active_qpos_mask: jnp.ndarray,
    active_ctrl_mask: jnp.ndarray,
    state_cost_weights: jnp.ndarray,
    ee_body_id: int,
):
    """
    Returns a JIT + vmap-ed rollout evaluator:
    - integrates controls on MJX
    - accumulates path tracking, control effort, collision, spill, and terminal costs
    Progress inputs are in waypoint units (same convention as path_progress).
    """
    if mjx is None:
        raise RuntimeError("MJX not available; cannot build rollout fn. Upgrade mujoco for GPU MJX support.")
    horizon = cfg.horizon
    collision_penalty = jnp.asarray(cfg.collision_penalty, dtype=jnp.float32)
    control_penalty = jnp.asarray(cfg.control_penalty, dtype=jnp.float32)
    spill_penalty = jnp.asarray(cfg.spill_penalty, dtype=jnp.float32)
    terminal_weight = jnp.asarray(cfg.terminal_weight, dtype=jnp.float32)
    ee_id = ee_body_id if ee_body_id is not None else -1

    def interpolate(path: jnp.ndarray, progress: jnp.ndarray) -> jnp.ndarray:
        """
        Helper used during rollout to get a desired configuration at a fractional
        waypoint index. Inputs: path array (N, nq), progress in waypoint units.
        Output: interpolated qpos clamped to the path endpoints.
        """
        max_idx = path.shape[0] - 1
        progress = jnp.clip(progress, 0.0, max_idx)
        i0 = jnp.floor(progress).astype(jnp.int32)
        i1 = jnp.minimum(i0 + 1, max_idx)
        alpha = progress - i0.astype(jnp.float32)
        q0 = path[i0]
        q1 = path[i1]
        return (1.0 - alpha) * q0 + alpha * q1

    def spill_cost(xmat_row: jnp.ndarray) -> jnp.ndarray:
        rot = xmat_row.reshape(3, 3)
        up_world = rot[:, 2]
        tilt = 1.0 - up_world[2]
        return jnp.maximum(0.0, tilt)

    def single_rollout(
        qpos0: jnp.ndarray,
        u_seq: jnp.ndarray,
        path: jnp.ndarray,
        goal: jnp.ndarray,
        progress0: jnp.ndarray,
        progress_rate: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Roll out one control sequence and accumulate costs.
        progress0/progress_rate follow the waypoint-units convention.
        """
        d = mjx.make_data(mjx_model)
        d = d.replace(qpos=qpos0, qvel=jnp.zeros_like(d.qvel))
        progress = progress0
        cost = 0.0
        for _ in range(horizon):
            ctrl = u_seq[0] * active_ctrl_mask
            u_seq = jnp.roll(u_seq, -1, axis=0)
            d = d.replace(ctrl=ctrl)
            d = mjx.step(mjx_model, d)

            # Path tracking + smoothness.
            desired = interpolate(path, progress)
            err = (d.qpos - desired) * active_qpos_mask
            cost += jnp.dot(err * state_cost_weights, err)
            cost += control_penalty * jnp.dot(ctrl, ctrl)

            # Penalties that do not terminate the rollout.
            cost += collision_penalty * jnp.where(d.ncon > 0, 1.0, 0.0)
            if ee_id >= 0:
                cost += spill_penalty * spill_cost(d.xmat[ee_id])

            progress = progress + progress_rate * dt

        final_err = (d.qpos - goal) * active_qpos_mask
        cost += terminal_weight * jnp.dot(final_err, final_err)
        return cost

    return jax.jit(
        jax.vmap(
            single_rollout,
            in_axes=(None, 0, None, None, None, None),
        )
    )


def build_rollout_fn_cpu(
    model: mujoco.MjModel,
    cfg,
    dt: float,
    active_qpos_mask: jnp.ndarray,
    active_ctrl_mask: jnp.ndarray,
    state_cost_weights: jnp.ndarray,
    ee_body_id: int,
):
    """
    Slower CPU fallback using plain MuJoCo (no JAX/MJX available).
    """
    horizon = cfg.horizon
    collision_penalty = float(cfg.collision_penalty)
    control_penalty = float(cfg.control_penalty)
    spill_penalty = float(cfg.spill_penalty)
    terminal_weight = float(cfg.terminal_weight)
    ee_id = ee_body_id if ee_body_id is not None else -1
    active_q_mask_np = np.asarray(active_qpos_mask, dtype=float)
    active_ctrl_mask_np = np.asarray(active_ctrl_mask, dtype=float)
    state_w_np = np.asarray(state_cost_weights, dtype=float)

    def interpolate(path_np: np.ndarray, progress: float) -> np.ndarray:
        """
        CPU version of the rollout helper: given a path array (N, nq) and a
        fractional waypoint index, return the clamped linear interpolation.
        Keeps the interface identical to the MJX version.
        """
        max_idx = path_np.shape[0] - 1
        progress = np.clip(progress, 0.0, max_idx)
        i0 = int(np.floor(progress))
        i1 = min(i0 + 1, max_idx)
        alpha = progress - i0
        return (1.0 - alpha) * path_np[i0] + alpha * path_np[i1]

    def spill_cost(xmat_row: np.ndarray) -> float:
        rot = xmat_row.reshape(3, 3)
        up_world = rot[:, 2]
        tilt = 1.0 - up_world[2]
        return max(0.0, float(tilt))

    def rollout(qpos0, u_samples, path, goal, progress0, progress_rate):
        costs = []
        data = mujoco.MjData(model)
        for u_seq in u_samples:
            qpos = np.array(qpos0, dtype=float)
            progress = float(progress0)
            cost = 0.0
            for t in range(horizon):
                ctrl = u_seq[t] * active_ctrl_mask_np

                # Simple kinematic integration; avoids dynamic simulation cost.
                qpos = qpos + ctrl * dt
                qpos = np.asarray(qpos, dtype=float)

                data.qpos[:] = qpos
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)

                desired = interpolate(path, progress)
                err = (qpos - desired) * active_q_mask_np
                cost += float(np.dot(err * state_w_np, err))
                cost += control_penalty * float(np.dot(ctrl, ctrl))

                if data.ncon > 0:
                    cost += collision_penalty
                if ee_id >= 0:
                    cost += spill_penalty * spill_cost(np.array(data.xmat[ee_id]))

                progress += progress_rate * dt

            final_err = (qpos - goal) * active_q_mask_np
            cost += terminal_weight * float(np.dot(final_err, final_err))
            costs.append(cost)
        return np.asarray(costs, dtype=float)

    return rollout
