import numpy as np
import jax
import jax.numpy as jnp
import mujoco
try:
    from mujoco import mjx  # type: ignore
except Exception:  # pragma: no cover - only triggers on old mujoco builds
    mjx = None
from typing import Optional, Sequence, Union
from .config import MPPIConfig, PathInput
from .costs import build_rollout_fn, build_rollout_fn_cpu
from .debug import DebugFlags, create_debug


# ============== MPPI DEBUG CONFIGURATION ==============
# Edit these settings to control debug output and visualization.
# Set DEBUG_ENABLED = False to disable all debugging.

DEBUG_ENABLED = True
DEBUG_PRINT_EVERY = 10  # Print stats every N steps

DEBUG_FLAGS = DebugFlags(
    frequency=True,      # Print control loop Hz
    costs=True,          # Print cost stats (min/max/mean)
    controls=False,      # Print base_u vs final_u comparison
    rollouts=True,       # Enable in-sim trajectory visualization
    verbose=True,        # Extra debug output (collision info, etc.)
)
# ======================================================


class MPPI:
    """
    MJX-backed Model Predictive Path Integral controller.

    Accepts discrete or continuous paths, rolls out many noisy control sequences,
    and returns the first control of the soft-min weighted best sequence.
    Cost terms live in mppi/costs.py to keep structure clear.
    - Path inputs: list of waypoints (dict with 'qpos' or raw arrays) or callable s in [0,1]->qpos
    - Path tracking is parameterized by distance along the path (s in path-units).

    Debug configuration: Edit DEBUG_ENABLED and DEBUG_FLAGS at top of this file.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        config: Optional[MPPIConfig] = None,
        seed: int = 0,
    ):
        self.model = model
        self.cfg = config or MPPIConfig()
        self.dt = float(model.opt.timestep)
        self.nq = model.nq
        self.nu = model.nu
        self.rng = jax.random.PRNGKey(seed)

        # Setup debug (configured at top of this file)
        if DEBUG_ENABLED:
            self.debug = create_debug(enabled=True, model=model, print_every=DEBUG_PRINT_EVERY)
            self.debug.flags = DEBUG_FLAGS
        else:
            self.debug = None

        if self.cfg.active_dofs is None:
            active_dofs = np.arange(self.nq, dtype=int)
        else:
            active_dofs = np.array(self.cfg.active_dofs, dtype=int)
        # Masks let us freeze parts of the robot (e.g., base-only experiments).
        self.active_dofs = active_dofs
        self.active_qpos_mask = jnp.array(self._mask_from_indices(active_dofs, self.nq), dtype=jnp.float32)
        self.active_ctrl_mask = jnp.array(self._mask_from_indices(active_dofs, self.nu), dtype=jnp.float32)
        self.noise_sigma = self._prepare_noise_sigma(self.cfg.noise_sigma, active_dofs)

        self.ee_body_id = self._lookup_body_id(self.cfg.ee_body_name)

        self.state_cost_weights = jnp.ones((self.nq,), dtype=jnp.float32).at[:3].set(0.5)

        self.desired_speed = float(self.cfg.desired_speed)
        self.path_length = 0.0  # total distance along the current path
        self.path_distances: Optional[jnp.ndarray] = None

        # Prefer MJX (GPU-capable); fall back to a slower CPU rollout if missing.
        self._use_mjx = (mjx is not None) and hasattr(mjx, "make_model") and hasattr(mjx, "step")
        if self._use_mjx:
            self.mjx_model = mjx.make_model(model)
            # Compile rollout/cost evaluation once; used every control step.
            self._rollout_fn = build_rollout_fn(
                self.mjx_model,
                self.cfg,
                self.dt,
                self.active_qpos_mask,
                self.active_ctrl_mask,
                self.state_cost_weights,
                self.ee_body_id,
            )
            self._rollout_fn_cpu = None
        else:
            print("[MPPI] MJX backend not available; falling back to CPU rollout (install mujoco>=3.1 for MJX).")
            self.mjx_model = None
            self._rollout_fn = None
            self._rollout_fn_cpu = build_rollout_fn_cpu(
                self.model,
                self.cfg,
                self.dt,
                self.active_qpos_mask,
                self.active_ctrl_mask,
                self.state_cost_weights,
                self.ee_body_id,
            )

    def compute_control(self, current_state, path: PathInput, path_distance: float, goal_qpos: Optional[np.ndarray] = None):
        """
        Control update flow (path_distance measured in distance units along the path):
        1) convert path into a dense array (discrete or sampled continuous)
        2) generate nominal + noisy sequences around the distance-parameterized reference
        3) roll out and soft-min the first control
        """
        # Convert path to array (supports discrete waypoints or callable continuous paths).
        path_array = self._prepare_path(path)
        if path_array is None or path_array.shape[0] == 0:
            return None

        path_distances = self._cumulative_distances(path_array)
        self.path_distances = path_distances
        self.path_length = float(path_distances[-1]) if path_distances.size > 0 else 0.0

        qpos0 = np.asarray(current_state["qpos"], dtype=float)
        goal = self._select_goal(goal_qpos, path_array)

        # Nominal sequence aims along the path; samples add zero-mean noise around it.
        base_seq = self._nominal_sequence(qpos0, path_array, path_distances, path_distance)

        self.rng, sub = jax.random.split(self.rng)
        noise = jax.random.normal(sub, (self.cfg.num_samples, self.cfg.horizon, self.nu))
        noise = noise * self.noise_sigma
        noise = noise * self.active_ctrl_mask
        u_samples = base_seq[None, :, :] + noise

        # Evaluate all samples in parallel on MJX, then soft-min for the first control.
        if self._use_mjx:
            costs = self._rollout_fn(
                jnp.asarray(qpos0, dtype=jnp.float32),
                u_samples,
                path_array,
                path_distances,
                jnp.asarray(goal, dtype=jnp.float32),
                jnp.asarray(path_distance, dtype=jnp.float32),
                jnp.asarray(self.desired_speed, dtype=jnp.float32),
            )
            costs_np = np.asarray(costs)
            u_samples_np = np.asarray(u_samples)
        else:
            costs_np = self._rollout_fn_cpu(
                np.asarray(qpos0, dtype=float),
                np.asarray(u_samples),
                np.asarray(path_array),
                np.asarray(path_distances),
                np.asarray(goal, dtype=float),
                float(path_distance),
                float(self.desired_speed),
            )
            u_samples_np = np.asarray(u_samples)

        best = float(np.min(costs_np))
        weights = np.exp(-(costs_np - best) / self.cfg.temperature)
        weights = weights / (np.sum(weights) + 1e-8)
        u_seq = np.tensordot(weights, u_samples_np, axes=1)
        u0 = u_seq[0] * np.asarray(self.active_ctrl_mask)

        # Record debug data if debug instance is attached
        if self.debug is not None:
            self.debug.record_step(
                qpos=qpos0,
                base_seq=np.asarray(base_seq),
                u_samples=u_samples_np,
                costs=costs_np,
                weights=weights,
                final_u_seq=u_seq,
                u0=u0,
                path_distance=path_distance,
                desired_speed=self.desired_speed,
                goal=goal,
            )

        return np.asarray(u0)

    def reset(self):
        self.path_length = 0.0
        self.path_distances = None
        self.desired_speed = float(self.cfg.desired_speed)

    # ---------- helpers ----------
    def _mask_from_indices(self, indices: np.ndarray, length: int) -> np.ndarray:
        mask = np.zeros((length,), dtype=np.float32)
        safe = indices[(indices >= 0) & (indices < length)]
        mask[safe] = 1.0
        return mask

    def _prepare_noise_sigma(
        self,
        noise_sigma: Union[float, Sequence[float], np.ndarray],
        active_dofs: np.ndarray,
    ) -> jnp.ndarray:
        """
        Broadcast/validate noise_sigma to shape (nu,), supporting scalars,
        full-length vectors, or vectors that match the active DOF count.
        """
        sigma = np.asarray(noise_sigma, dtype=float)
        if sigma.ndim == 0:
            sigma = np.full((self.nu,), float(sigma))
        elif sigma.shape == (self.nu,):
            sigma = sigma.copy()
        elif sigma.shape == (active_dofs.size,):
            full = np.zeros((self.nu,), dtype=float)
            full[active_dofs] = sigma
            sigma = full
        else:
            raise ValueError(
                f"noise_sigma must be a scalar or have length {self.nu} "
                f"(all controls) or {active_dofs.size} (active_dofs); got shape {sigma.shape}"
            )
        sigma = np.maximum(sigma, 0.0)
        sigma = sigma * np.asarray(self.active_ctrl_mask, dtype=float)
        return jnp.asarray(sigma, dtype=jnp.float32)

    def _lookup_body_id(self, body_name: Optional[str]) -> Optional[int]:
        if not body_name:
            return None
        try:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        except Exception:
            return None

    def _prepare_path(self, path: PathInput) -> Optional[jnp.ndarray]:
        """
        Convert input path to a dense array; samples callables uniformly in [0,1].
        Discrete paths accept dicts with 'qpos' or raw arrays. Returned array has shape (N, nq).
        """
        if path is None:
            return None
        if callable(path):
            samples = []
            for i in range(self.cfg.continuous_samples):
                s = i / max(1, self.cfg.continuous_samples - 1)
                samples.append(np.asarray(path(s), dtype=float))
            arr = np.stack(samples, axis=0)
        else:
            arr = np.asarray(
                [p["qpos"] if isinstance(p, dict) else p for p in path],
                dtype=float,
            )
        if arr.size == 0:
            return None
        if arr.ndim == 1:
            arr = arr[None, :]
        return jnp.asarray(arr, dtype=jnp.float32)

    def _select_goal(self, goal_qpos: Optional[np.ndarray], path_array: jnp.ndarray) -> np.ndarray:
        """Use explicit goal if provided; otherwise return the last path waypoint."""
        if goal_qpos is not None:
            return np.asarray(goal_qpos, dtype=float)
        return np.asarray(path_array[-1], dtype=float)

    def _nominal_sequence(
        self,
        qpos0: np.ndarray,
        path_array: jnp.ndarray,
        path_distances: jnp.ndarray,
        path_distance: float,
    ) -> jnp.ndarray:
        """
        Nominal controls follow the distance-parameterized reference using finite differences.
        q_ref_t = interpolate(s_t) with s_t = path_distance + desired_speed * t * dt.
        u_nom_t = (q_ref_{t+1} - q_ref_t) / dt.
        """
        s_values = path_distance + self.desired_speed * self.dt * np.arange(self.cfg.horizon + 1)
        refs = []
        for s in s_values:
            q_ref = self._interp_path_by_distance_np(path_array, path_distances, s)
            if q_ref is None:
                q_ref = qpos0
            refs.append(q_ref)
        refs_arr = np.asarray(refs, dtype=float)
        diffs = np.diff(refs_arr, axis=0)
        seq = diffs / max(self.dt, 1e-6)
        seq = seq * np.asarray(self.active_ctrl_mask)
        return jnp.asarray(seq, dtype=jnp.float32)

    def _interp_path_by_distance_np(
        self,
        path_array: jnp.ndarray,
        path_distances: jnp.ndarray,
        s: float,
    ) -> Optional[np.ndarray]:
        """Linear interpolation of path at distance s along the path."""
        if path_array.shape[0] == 0:
            return None
        if path_array.shape[0] == 1:
            return np.asarray(path_array[0])

        distances = np.asarray(path_distances, dtype=float)
        total_length = distances[-1] if distances.size > 0 else 0.0
        s_clamped = float(np.clip(s, 0.0, total_length))
        idx = int(np.searchsorted(distances, s_clamped, side="right") - 1)
        idx = int(np.clip(idx, 0, path_array.shape[0] - 2))
        s0, s1 = distances[idx], distances[idx + 1]
        denom = max(s1 - s0, 1e-6)
        alpha = (s_clamped - s0) / denom
        q0 = np.asarray(path_array[idx])
        q1 = np.asarray(path_array[idx + 1])
        return (1.0 - alpha) * q0 + alpha * q1

    def _cumulative_distances(self, path_array: jnp.ndarray) -> jnp.ndarray:
        """
        Precompute cumulative arc-length along the path in configuration space.
        Returns s_nodes where s_nodes[i] is distance from start to waypoint i.
        """
        path_np = np.asarray(path_array, dtype=float)
        if path_np.shape[0] == 0:
            return jnp.zeros((0,), dtype=jnp.float32)
        diffs = np.diff(path_np, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        s_nodes = np.concatenate(([0.0], np.cumsum(seg_lengths)))
        return jnp.asarray(s_nodes, dtype=jnp.float32)
