import jax
import jax.numpy as jnp
from mujoco import mjx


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
    """
    horizon = cfg.horizon
    collision_penalty = jnp.asarray(cfg.collision_penalty, dtype=jnp.float32)
    control_penalty = jnp.asarray(cfg.control_penalty, dtype=jnp.float32)
    spill_penalty = jnp.asarray(cfg.spill_penalty, dtype=jnp.float32)
    terminal_weight = jnp.asarray(cfg.terminal_weight, dtype=jnp.float32)
    ee_id = ee_body_id if ee_body_id is not None else -1

    def interpolate(path: jnp.ndarray, progress: jnp.ndarray) -> jnp.ndarray:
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
