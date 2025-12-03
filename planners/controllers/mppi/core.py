import numpy as np
import jax
import jax.numpy as jnp
import mujoco
try:
    from mujoco import mjx  # type: ignore
except Exception:  # pragma: no cover - only triggers on old mujoco builds
    mjx = None
from typing import Optional
from .config import MPPIConfig, PathInput
from .costs import build_rollout_fn, build_rollout_fn_cpu


class MPPI:
    """
    MJX-backed Model Predictive Path Integral controller.

    Accepts discrete or continuous paths, rolls out many noisy control sequences,
    and returns the first control of the soft-min weighted best sequence.
    Cost terms live in mppi/costs.py to keep structure clear.
    - Path inputs: list of waypoints (dict with 'qpos' or raw arrays) or callable s in [0,1]->qpos
    - Path progress is in waypoint units (0=start, len-1=end)
    """

    def __init__(self, model: mujoco.MjModel, config: Optional[MPPIConfig] = None, seed: int = 0):
        self.model = model
        self.cfg = config or MPPIConfig()
        self.dt = float(model.opt.timestep)
        self.nq = model.nq
        self.nu = model.nu
        self.rng = jax.random.PRNGKey(seed)

        if self.cfg.active_dofs is None:
            active_dofs = np.arange(self.nq, dtype=int)
        else:
            active_dofs = np.array(self.cfg.active_dofs, dtype=int)
        # Masks let us freeze parts of the robot (e.g., base-only experiments).
        self.active_qpos_mask = jnp.array(self._mask_from_indices(active_dofs, self.nq), dtype=jnp.float32)
        self.active_ctrl_mask = jnp.array(self._mask_from_indices(active_dofs, self.nu), dtype=jnp.float32)

        self.ee_body_id = self._lookup_body_id(self.cfg.ee_body_name)

        self.state_cost_weights = jnp.ones((self.nq,), dtype=jnp.float32).at[:3].set(0.5)

        self.progress_rate = self.cfg.waypoints_per_second
        self.path_length = 0.0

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

    def compute_control(self, current_state, path: PathInput, path_progress: float, goal_qpos: Optional[np.ndarray] = None):
        """
        Control update flow (path_progress measured in waypoint units):
        1) convert path into a dense array (discrete or sampled continuous)
        2) pick progress rate (waypoints/sec)
        3) generate nominal + noisy sequences
        4) roll out and soft-min the first control
        """
        # Convert path to array (supports discrete waypoints or callable continuous paths).
        path_array = self._prepare_path(path)
        if path_array is None or path_array.shape[0] == 0:
            return None

        self.path_length = float(max(0, path_array.shape[0] - 1))

        qpos0 = np.asarray(current_state["qpos"], dtype=float)
        goal = self._select_goal(goal_qpos, path_array)
        
        # Pick a waypoint advance rate based on goal distance (caps provided in config).
        self.progress_rate = self._speed_profile(qpos0, goal)

        # Nominal sequence aims along the path; samples add zero-mean noise around it.
        base_seq = self._nominal_sequence(qpos0, path_array, path_progress)

        self.rng, sub = jax.random.split(self.rng)
        noise = jax.random.normal(sub, (self.cfg.num_samples, self.cfg.horizon, self.nu)) * self.cfg.noise_sigma
        noise = noise * self.active_ctrl_mask
        u_samples = base_seq[None, :, :] + noise

        # Evaluate all samples in parallel on MJX, then soft-min for the first control.
        if self._use_mjx:
            costs = self._rollout_fn(
                jnp.asarray(qpos0, dtype=jnp.float32),
                u_samples,
                path_array,
                jnp.asarray(goal, dtype=jnp.float32),
                jnp.asarray(path_progress, dtype=jnp.float32),
                jnp.asarray(self.progress_rate, dtype=jnp.float32),
            )
            costs_np = np.asarray(costs)
            u_samples_np = np.asarray(u_samples)
        else:
            costs_np = self._rollout_fn_cpu(
                np.asarray(qpos0, dtype=float),
                np.asarray(u_samples),
                np.asarray(path_array),
                np.asarray(goal, dtype=float),
                float(path_progress),
                float(self.progress_rate),
            )
            u_samples_np = np.asarray(u_samples)

        best = float(np.min(costs_np))
        weights = np.exp(-(costs_np - best) / self.cfg.temperature)
        weights = weights / (np.sum(weights) + 1e-8)
        u_seq = np.tensordot(weights, u_samples_np, axes=1)
        u0 = u_seq[0] * np.asarray(self.active_ctrl_mask)
        return np.asarray(u0)

    def reset(self):
        self.path_length = 0.0
        self.progress_rate = self.cfg.waypoints_per_second

    # ---------- helpers ----------
    def _mask_from_indices(self, indices: np.ndarray, length: int) -> np.ndarray:
        mask = np.zeros((length,), dtype=np.float32)
        safe = indices[(indices >= 0) & (indices < length)]
        mask[safe] = 1.0
        return mask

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
        if arr.ndim == 1:
            arr = arr[None, :]
        return jnp.asarray(arr, dtype=jnp.float32)

    def _select_goal(self, goal_qpos: Optional[np.ndarray], path_array: jnp.ndarray) -> np.ndarray:
        """Use explicit goal if provided; otherwise return the last path waypoint."""
        if goal_qpos is not None:
            return np.asarray(goal_qpos, dtype=float)
        return np.asarray(path_array[-1], dtype=float)

    def _speed_profile(self, current_qpos: np.ndarray, goal_qpos: np.ndarray) -> float:
        """Pick an advance rate (waypoints/sec) from goal distance, clipped by config bounds."""
        diff = (goal_qpos - current_qpos) * np.asarray(self.active_qpos_mask)
        dist = float(np.linalg.norm(diff))
        desired_rate = dist / max(self.cfg.speed_time_horizon, self.dt)
        return float(np.clip(desired_rate, self.cfg.min_progress_rate, self.cfg.max_progress_rate))

    def _nominal_sequence(self, qpos0: np.ndarray, path_array: jnp.ndarray, path_progress: float) -> jnp.ndarray:
        """
        Constant-velocity guess that would land on a lookahead waypoint
        (path_progress + horizon*dt*progress_rate, with progress_rate from _speed_profile).
        The same velocity is repeated for the whole horizon; noise is sampled around this baseline.
        """
        target_progress = path_progress + self.cfg.horizon * self.dt * self.progress_rate
        desired = self._interp_path_np(path_array, target_progress)
        if desired is None:
            desired = qpos0
        vel = (desired - qpos0) / max(self.cfg.horizon * self.dt, 1e-6)
        seq = np.tile(vel, (self.cfg.horizon, 1))
        seq = seq * np.asarray(self.active_ctrl_mask)
        return jnp.asarray(seq, dtype=jnp.float32)

    def _interp_path_np(self, path_array: jnp.ndarray, progress: float) -> Optional[np.ndarray]:
        """
        Linear interpolation of path at fractional progress (waypoint index units).
        Clamps outside [0, len-1] to the endpoints.
        """
        if path_array.shape[0] == 0:
            return None
        max_idx = path_array.shape[0] - 1
        progress = float(np.clip(progress, 0.0, max_idx))
        i0 = int(np.floor(progress))
        i1 = min(int(np.ceil(progress)), max_idx)
        alpha = progress - i0
        q0 = np.asarray(path_array[i0])
        q1 = np.asarray(path_array[i1])
        return (1.0 - alpha) * q0 + alpha * q1
