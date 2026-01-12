import numpy as np
import jax
import jax.numpy as jnp
import mujoco
try:
    from mujoco import mjx  # type: ignore
except Exception:  # pragma: no cover - only triggers on old mujoco builds
    mjx = None
from typing import Optional, Sequence, Union
from .config import MPPIConfig, PathInput, BASE_DOFS
from .costs import build_rollout_fn, build_rollout_fn_cpu
from .debug import DebugFlags, create_debug

# Keep the soft-min reduction on-device to avoid GPU→CPU sync per step.
@jax.jit
def _softmin_control(costs: jnp.ndarray, u_samples: jnp.ndarray, ctrl_mask: jnp.ndarray, temperature: float):
    best = jnp.min(costs)
    weights = jnp.exp(-(costs - best) / temperature)
    weights = weights / (jnp.sum(weights) + 1e-8)
    u_seq = jnp.tensordot(weights, u_samples, axes=1)
    u_seq = u_seq * ctrl_mask
    return u_seq, weights


# ============== MPPI DEBUG CONFIGURATION ==============
# Edit these settings to control debug output and visualization.
# Set DEBUG_ENABLED = False to disable all debugging.

DEBUG_ENABLED = True
DEBUG_PRINT_EVERY = 10  # Print stats every N steps

DEBUG_FLAGS = DebugFlags(
    frequency=False,      # Print control loop Hz
    costs=False,          # Print cost stats (min/max/mean)
    controls=False,      # Print base_u vs final_u comparison
    rollouts=True,      # Heavy; leave off for performance unless needed
    verbose=False,       # Extra debug output (collision info, etc.)
)
# ======================================================


class MPPI:
    """
    MJX-backed Model Predictive Path Integral controller.

    Accepts discrete paths, rolls out many noisy control sequences,
    and returns the first control of the soft-min weighted best sequence.
    Cost terms live in mppi/costs.py to keep structure clear.
    - Path inputs: list of waypoints (dict with 'qpos' or raw arrays)
    - Path tracking is parameterized by distance along the path (s in path-units).

    Debug configuration: Edit DEBUG_ENABLED and DEBUG_FLAGS at top of this file.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        config: Optional[MPPIConfig] = None,
        seed: int = 0,
        control_every_n_steps: int = 1,
    ):
        self.model = model
        self.cfg = config or MPPIConfig()
        # Use effective control dt: if control is applied every N simulation steps,
        # the MPPI rollouts should use dt = N * simulation_timestep to match reality.
        self.dt = float(model.opt.timestep) * control_every_n_steps
        self.control_every_n_steps = control_every_n_steps
        self.nq = model.nq
        self.nu = model.nu
        self.rng = jax.random.PRNGKey(seed)

        # Override tucked pose from model custom numeric only if config didn't specify one.
        if self.cfg.tucked_arm_pose is None:
            tucked_from_model = self._load_tucked_pose_from_model()
            if tucked_from_model is not None and tucked_from_model.size > 0:
                self.cfg.tucked_arm_pose = tucked_from_model

        # Setup debug (configured at top of this file)
        if DEBUG_ENABLED:
            self.debug = create_debug(
                enabled=True,
                model=model,
                control_every_n_steps=control_every_n_steps,
                print_every=DEBUG_PRINT_EVERY,
            )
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
        ctrl_to_qvel = self._compute_ctrl_to_qvel()
        self.ctrl_to_qvel = jnp.asarray(ctrl_to_qvel, dtype=jnp.float32)
        self.qvel_to_ctrl = jnp.asarray(1.0 / ctrl_to_qvel, dtype=jnp.float32)
        self.noise_sigma = self._prepare_noise_sigma(self.cfg.noise_sigma, active_dofs)

        self.ee_body_id = self._lookup_body_id(self.cfg.ee_body_name)
        self.ee_upright_axis = self._prepare_upright_axis(self.cfg.ee_upright_axis)

        # Base tracking weights (for comparing base against reference trajectory)
        base_weight = np.asarray(self.cfg.base_tracking_weight, dtype=float)
        if base_weight.ndim == 0:  # scalar
            base_weight = np.full((BASE_DOFS,), float(base_weight))
        elif base_weight.size != BASE_DOFS:
            print(f"[MPPI] Warning: base_tracking_weight size {base_weight.size} != BASE_DOFS {BASE_DOFS}, broadcasting")
            base_weight = np.full((BASE_DOFS,), float(base_weight.flat[0]))
        self.base_cost_weights = jnp.asarray(base_weight, dtype=jnp.float32)

        # Tucked arm pose for arm DOFs (nq - BASE_DOFS)
        num_arm_dofs = self.nq - BASE_DOFS
        if self.cfg.tucked_arm_pose is not None:
            tucked = np.asarray(self.cfg.tucked_arm_pose, dtype=float)
            if tucked.size != num_arm_dofs:
                print(f"[MPPI] Warning: tucked_arm_pose size {tucked.size} != num_arm_dofs {num_arm_dofs}, padding/truncating")
                if tucked.size < num_arm_dofs:
                    tucked = np.pad(tucked, (0, num_arm_dofs - tucked.size))
                else:
                    tucked = tucked[:num_arm_dofs]
            self.tucked_arm_pose = jnp.asarray(tucked, dtype=jnp.float32)
        else:
            self.tucked_arm_pose = jnp.zeros((num_arm_dofs,), dtype=jnp.float32)
        self.arm_pose_weight = float(self.cfg.arm_pose_weight)

        if self.nq > BASE_DOFS and self.arm_pose_weight > 0.0:
            arm_ctrl_mask = np.asarray(self.active_ctrl_mask[BASE_DOFS:], dtype=float)
            if arm_ctrl_mask.size > 0 and np.all(arm_ctrl_mask == 0.0):
                print("[MPPI] Warning: arm_pose_weight > 0 but arm DOFs are inactive; arm pose cost will not affect controls.")

        self.desired_speed = float(self.cfg.desired_speed)
        self.path_length = 0.0  # total distance along the current path
        self.path_distances: Optional[jnp.ndarray] = None
        self._was_near_goal = False

        # Prefer MJX (GPU-capable); fall back to a slower CPU rollout if missing or unsupported.
        self._use_mjx = (mjx is not None) and hasattr(mjx, "put_model") and hasattr(mjx, "step")
        if self._use_mjx:
            try:
                self.mjx_model = mjx.put_model(model)
                gpu_available = any(d.platform == "gpu" for d in jax.devices())
                rollout_backend = "gpu" if gpu_available else None
                # Compile rollout/cost evaluation once; used every control step.
                self._rollout_fn = build_rollout_fn(
                    self.mjx_model,
                    self.cfg,
                    self.dt,
                    self.active_qpos_mask,
                    self.active_ctrl_mask,
                    self.ctrl_to_qvel,
                    self.base_cost_weights,
                    self.ee_body_id,
                    self.ee_upright_axis,
                    backend=rollout_backend,
                )
                self._rollout_fn_cpu = None
                if DEBUG_ENABLED:
                    print("[MPPI] Using MJX GPU backend for rollouts.")
            except NotImplementedError as e:
                if DEBUG_ENABLED:
                    print(f"[MPPI] MJX doesn't support this model ({e}); falling back to CPU rollout.")
                self._use_mjx = False
                self.mjx_model = None
                self._rollout_fn = None
                self._rollout_fn_cpu = build_rollout_fn_cpu(
                    self.model,
                    self.cfg,
                    self.dt,
                    self.active_qpos_mask,
                    self.active_ctrl_mask,
                    self.ctrl_to_qvel,
                    self.base_cost_weights,
                    self.ee_body_id,
                    self.ee_upright_axis,
                )
        else:
            if DEBUG_ENABLED:
                print("[MPPI] MJX backend not available; falling back to CPU rollout (install mujoco>=3.1 for MJX).")
            self.mjx_model = None
            self._rollout_fn = None
            self._rollout_fn_cpu = build_rollout_fn_cpu(
                self.model,
                self.cfg,
                self.dt,
                self.active_qpos_mask,
                self.active_ctrl_mask,
                self.ctrl_to_qvel,
                self.base_cost_weights,
                self.ee_body_id,
                self.ee_upright_axis,
            )

    def _load_tucked_pose_from_model(self) -> Optional[np.ndarray]:
        """Read tucked arm pose from a named numeric in the MJCF (if present)."""
        try:
            idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "tucked_arm_pose")
        except Exception:
            return None
        if idx < 0 or not hasattr(self.model, "numeric_adr"):
            return None
        try:
            adr = int(self.model.numeric_adr[idx])
            size = int(self.model.numeric_size[idx])
            data = np.array(self.model.numeric_data[adr : adr + size], dtype=float)
            return data
        except Exception:
            return None

    def compute_control(self, current_state, path: PathInput, path_distance: float, goal_qpos: Optional[np.ndarray] = None):
        """
        Control update flow (path_distance measured in distance units along the path):
        1) convert path into a dense base-only array from discrete waypoints
        2) generate nominal + noisy sequences around the distance-parameterized reference
        3) roll out and soft-min the first control

        The path is expected to be in base space only (x, y, yaw).
        Arm pose is controlled via a separate cost term towards the tucked pose.
        """
        # Convert path to base-only array from discrete waypoints.
        base_path_array = self._prepare_path(path)
        if base_path_array is None or base_path_array.shape[0] == 0:
            return None

        path_distances = self._cumulative_distances(base_path_array)
        self.path_distances = path_distances
        self.path_length = float(path_distances[-1]) if path_distances.size > 0 else 0.0

        qpos0 = np.asarray(current_state["qpos"], dtype=float)
        # Base goal is the last waypoint in the base path
        base_goal = self._select_base_goal(goal_qpos, base_path_array)

        # Near-goal heuristics: reduce noise and bias arm towards goal pose.
        remaining_dist = max(self.path_length - path_distance, 0.0)
        current_base = qpos0[:BASE_DOFS]
        base_goal_arr = np.asarray(base_goal, dtype=float)
        base_dist = np.linalg.norm(current_base[:2] - base_goal_arr[:2])
        near_goal = (remaining_dist <= self.cfg.near_goal_distance) or (base_dist <= self.cfg.near_goal_distance)
        if near_goal != self._was_near_goal and self.debug is not None:
            if near_goal:
                print(f"[MPPI] Entering near-goal mode (remaining {remaining_dist:.3f} m, base_dist {base_dist:.3f} m)")
            else:
                print("[MPPI] Exiting near-goal mode")
        self._was_near_goal = near_goal

        num_arm_dofs = self.nq - BASE_DOFS
        goal_arm = None
        if goal_qpos is not None:
            goal_arr = np.asarray(goal_qpos, dtype=float)
            if goal_arr.size > BASE_DOFS:
                goal_arm = goal_arr[BASE_DOFS:]
                if goal_arm.size != num_arm_dofs:
                    goal_arm = np.pad(goal_arm, (0, max(0, num_arm_dofs - goal_arm.size)))[:num_arm_dofs]

        arm_target_np = goal_arm if (near_goal and goal_arm is not None) else np.asarray(self.tucked_arm_pose)
        arm_weight = float(self.arm_pose_weight)
        if near_goal and self.cfg.near_goal_arm_weight is not None:
            arm_weight = float(self.cfg.near_goal_arm_weight)

        # Generate nominal control sequence - different strategies for path-following vs goal-seeking
        if near_goal:
            # Near goal: switch to direct goal-seeking mode
            # Use _goal_seek_sequence which drives directly toward the goal pose
            base_seq = self._goal_seek_sequence(qpos0, base_goal, arm_target_np)
            desired_speed_eff = self.cfg.near_goal_base_speed
            # Use path_length as effective distance so rollout cost tracks against goal position
            path_distance_eff = self.path_length
        else:
            # Normal mode: follow the path using distance-parameterized tracking
            path_distance_eff = path_distance
            desired_speed_eff = self.cfg.desired_speed
            base_seq = self._nominal_sequence(
                qpos0, base_path_array, path_distances, path_distance_eff, arm_target_np,
                desired_speed=desired_speed_eff
            )

        # Generate noise with separate scaling for base and arm when near_goal
        self.rng, sub = jax.random.split(self.rng)
        noise = jax.random.normal(sub, (self.cfg.num_samples, self.cfg.horizon, self.nu))
        if near_goal:
            # Near goal: lower base noise for precision, but higher arm noise to explore arm motions
            noise_scale = np.ones(self.nu, dtype=np.float32)
            noise_scale[:BASE_DOFS] = self.cfg.near_goal_noise_scale
            noise_scale[BASE_DOFS:] = self.cfg.near_goal_arm_noise_scale
            noise_sigma = self.noise_sigma * noise_scale
        else:
            noise_sigma = self.noise_sigma
        noise = noise * noise_sigma
        noise = noise * self.active_ctrl_mask
        u_samples = base_seq[None, :, :] + noise

        # Evaluate all samples in parallel on MJX, then soft-min for the first control.
        if self._use_mjx:
            costs = self._rollout_fn(
                jnp.asarray(qpos0, dtype=jnp.float32),
                u_samples,
                base_path_array,
                path_distances,
                jnp.asarray(base_goal, dtype=jnp.float32),
                jnp.asarray(path_distance_eff, dtype=jnp.float32),
                jnp.asarray(desired_speed_eff, dtype=jnp.float32),
                jnp.asarray(arm_target_np, dtype=jnp.float32),
                jnp.asarray(arm_weight, dtype=jnp.float32),
            )
            # Keep computation on-device; only copy small outputs back.
            u_seq_jax, weights_jax = _softmin_control(costs, u_samples, self.active_ctrl_mask, float(self.cfg.temperature))
            u0 = np.asarray(u_seq_jax[0])
            if self.debug is not None:
                costs_np = np.asarray(costs)
                u_samples_np = np.asarray(u_samples)
                weights_np = np.asarray(weights_jax)
                u_seq_np = np.asarray(u_seq_jax)
            else:
                costs_np = u_samples_np = weights_np = u_seq_np = None
        else:
            costs_np = self._rollout_fn_cpu(
                np.asarray(qpos0, dtype=float),
                np.asarray(u_samples),
                np.asarray(base_path_array),
                np.asarray(path_distances),
                np.asarray(base_goal, dtype=float),
                float(path_distance_eff),
                float(desired_speed_eff),
                np.asarray(arm_target_np, dtype=float),
                float(arm_weight),
            )
            u_samples_np = np.asarray(u_samples)
            best = float(np.min(costs_np))
            weights_np = np.exp(-(costs_np - best) / self.cfg.temperature)
            weights_np = weights_np / (np.sum(weights_np) + 1e-8)
            u_seq_np = np.tensordot(weights_np, u_samples_np, axes=1)
            u0 = u_seq_np[0] * np.asarray(self.active_ctrl_mask)

        # Record debug data if debug instance is attached
        if self.debug is not None:
            self.debug.record_step(
                qpos=qpos0,
                base_seq=np.asarray(base_seq),
                u_samples=u_samples_np,
                costs=costs_np,
                weights=weights_np,
                final_u_seq=u_seq_np,
                u0=u0,
                path_distance=path_distance,
                desired_speed=self.desired_speed,
                goal=base_goal,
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

    def _compute_ctrl_to_qvel(self) -> np.ndarray:
        gear = np.asarray(self.model.actuator_gear, dtype=float)
        if gear.ndim == 2:
            gear_mag = np.linalg.norm(gear, axis=1)
        elif gear.ndim == 1:
            if gear.size == self.nu * 6:
                gear_mag = np.linalg.norm(gear.reshape(self.nu, 6), axis=1)
            elif gear.size == self.nu:
                gear_mag = np.abs(gear)
            else:
                gear_mag = np.ones((self.nu,), dtype=float)
        else:
            gear_mag = np.ones((self.nu,), dtype=float)
        gear_mag = np.where(gear_mag > 1e-6, gear_mag, 1.0)
        return gear_mag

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
            # Be forgiving: pad or truncate to match actuator count using last value.
            target = self.nu
            if sigma.size < target:
                print(f"[MPPI] Warning: noise_sigma len {sigma.size} < nu {target}; padding with {sigma[-1]:.3f}")
                sigma = np.pad(sigma, (0, target - sigma.size), constant_values=float(sigma[-1]))
            else:
                print(f"[MPPI] Warning: noise_sigma len {sigma.size} > nu {target}; truncating extra entries")
                sigma = sigma[:target]
        sigma = sigma * np.asarray(self.qvel_to_ctrl, dtype=float)
        sigma = np.maximum(sigma, 0.0)
        sigma = sigma * np.asarray(self.active_ctrl_mask, dtype=float)
        return jnp.asarray(sigma, dtype=jnp.float32)

    def _prepare_upright_axis(
        self,
        axis: Optional[Sequence[float]],
    ) -> np.ndarray:
        """Normalize/validate the EE upright axis (body frame)."""
        if axis is None:
            axis_arr = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            axis_arr = np.asarray(axis, dtype=float).reshape(-1)
            if axis_arr.size != 3:
                print(f"[MPPI] Warning: ee_upright_axis size {axis_arr.size} != 3; defaulting to +Z.")
                axis_arr = np.array([0.0, 0.0, 1.0], dtype=float)
        norm = float(np.linalg.norm(axis_arr))
        if norm < 1e-6:
            print("[MPPI] Warning: ee_upright_axis is near-zero; defaulting to +Z.")
            axis_arr = np.array([0.0, 0.0, 1.0], dtype=float)
            norm = 1.0
        return axis_arr / norm

    def _lookup_body_id(self, body_name: Optional[str]) -> Optional[int]:
        if not body_name:
            return None
        try:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        except Exception:
            return None
        if body_id < 0:
            print(f"[MPPI] Warning: ee_body_name '{body_name}' not found; spill cost disabled.")
            return None
        return int(body_id)

    def _prepare_path(self, path: PathInput) -> Optional[jnp.ndarray]:
        """
        Convert a discrete waypoint path to a dense base-only array.
        Paths accept dicts with 'base' key or raw arrays/sequences.
        Returned array has shape (N, BASE_DOFS) for base-only path, or None if empty.
        """
        if path is None:
            return None
        points = []
        for p in path:
            if isinstance(p, dict):
                if "base" not in p:
                    raise ValueError("Path dict must have 'base' key")
                points.append(np.asarray(p["base"], dtype=float))
            else:
                waypoint = np.asarray(p, dtype=float)
                if waypoint.size > BASE_DOFS:
                    waypoint = waypoint[:BASE_DOFS]
                points.append(waypoint)
        arr = np.asarray(points, dtype=float)
        if arr.size == 0:
            return None
        if arr.ndim == 1:
            arr = arr[None, :]
        return jnp.asarray(arr, dtype=jnp.float32)

    def _select_base_goal(self, goal_qpos: Optional[np.ndarray], base_path_array: jnp.ndarray) -> np.ndarray:
        """
        Get base goal: extract base from explicit goal_qpos if provided;
        otherwise return the last waypoint in the base path.
        """
        if goal_qpos is not None:
            goal = np.asarray(goal_qpos, dtype=float)
            if goal.size > BASE_DOFS:
                return goal[:BASE_DOFS]
            return goal
        return np.asarray(base_path_array[-1], dtype=float)

    def _nominal_sequence(
        self,
        qpos0: np.ndarray,
        base_path_array: jnp.ndarray,
        path_distances: jnp.ndarray,
        path_distance: float,
        arm_target: Optional[np.ndarray],
        desired_speed: Optional[float] = None,
    ) -> jnp.ndarray:
        """
        Nominal controls follow the distance-parameterized base reference using finite differences.
        For base DOFs: q_ref_t = interpolate(s_t) with s_t = path_distance + desired_speed * t * dt.
        For arm DOFs: gentle drift towards a target pose (tucked by default).
        u_nom_t = (q_ref_{t+1} - q_ref_t) / dt.
        """
        speed = desired_speed if desired_speed is not None else self.desired_speed
        s_values = path_distance + speed * self.dt * np.arange(self.cfg.horizon + 1)

        # Build full qpos reference sequence
        refs = []
        current_arm = qpos0[BASE_DOFS:]  # Current arm position
        target_arm = np.asarray(arm_target) if arm_target is not None else np.asarray(self.tucked_arm_pose)
        num_arm = current_arm.shape[0]
        if target_arm.shape[0] != num_arm:
            target_arm = np.pad(target_arm, (0, max(0, num_arm - target_arm.shape[0])))[:num_arm]

        for i, s in enumerate(s_values):
            # Interpolate base reference from path
            base_ref = self._interp_base_by_distance_np(base_path_array, path_distances, s)
            if base_ref is None:
                base_ref = qpos0[:BASE_DOFS]

            # For arm: interpolate toward the target over the horizon so the nominal
            # sequence actually drives the arm to the tucked pose during navigation.
            arm_alpha = min(1.0, i / max(1, self.cfg.horizon))
            arm_ref = (1.0 - arm_alpha) * current_arm + arm_alpha * target_arm

            # Combine base and arm refs
            full_ref = np.concatenate([base_ref, arm_ref])
            refs.append(full_ref)

        refs_arr = np.asarray(refs, dtype=float)
        diffs = np.diff(refs_arr, axis=0)
        seq = diffs / max(self.dt, 1e-6)
        seq = seq * np.asarray(self.qvel_to_ctrl, dtype=float)
        seq = seq * np.asarray(self.active_ctrl_mask)
        return jnp.asarray(seq, dtype=jnp.float32)

    def _goal_seek_sequence(
        self,
        qpos0: np.ndarray,
        base_goal: np.ndarray,
        arm_target: np.ndarray,
    ) -> jnp.ndarray:
        """
        Generate a nominal control sequence that directly drives toward the goal pose.

        Unlike _nominal_sequence which follows a path, this creates velocities that
        point directly at the goal with smooth deceleration as the robot approaches.
        Used when near_goal=True to enable precise final positioning.

        Base: velocity towards goal, capped and tapering to zero as we approach.
        Arm: velocity towards target pose, controlled by near_goal_arm_speed_factor.
        """
        horizon = self.cfg.horizon
        seq = np.zeros((horizon, self.nu), dtype=float)

        current_base = qpos0[:BASE_DOFS]
        goal_base = np.asarray(base_goal, dtype=float)
        base_delta = goal_base - current_base
        base_delta[2] = self._wrap_angle(base_delta[2])

        current_arm = qpos0[BASE_DOFS:]
        target_arm = np.asarray(arm_target, dtype=float)
        if target_arm.shape[0] != current_arm.shape[0]:
            target_arm = np.pad(target_arm, (0, max(0, current_arm.shape[0] - target_arm.shape[0])))[: current_arm.shape[0]]
        arm_delta = target_arm - current_arm

        # Compute time-varying nominal trajectory that smoothly approaches the goal
        for t in range(horizon):
            # Progress through horizon (0 to 1)
            progress = t / max(horizon - 1, 1)

            # Base: compute remaining delta at this timestep assuming we've been moving
            # Use exponential approach for smooth deceleration
            remaining_factor = (1.0 - progress) ** 0.5  # Square root for gentler deceleration
            effective_base_delta = base_delta * remaining_factor

            # Base velocities with caps
            vx = np.clip(effective_base_delta[0] / max(self.dt, 1e-6),
                        -self.cfg.near_goal_base_speed, self.cfg.near_goal_base_speed)
            vy = np.clip(effective_base_delta[1] / max(self.dt, 1e-6),
                        -self.cfg.near_goal_base_speed, self.cfg.near_goal_base_speed)
            wz = np.clip(effective_base_delta[2] / max(self.dt, 1e-6),
                        -self.cfg.near_goal_yaw_speed, self.cfg.near_goal_yaw_speed)

            seq[t, :BASE_DOFS] = [vx, vy, wz]

            # Arm: proportional control towards target
            # near_goal_arm_speed_factor acts as a P-gain (units: 1/s)
            # With factor=2.0 and 1 rad error → 2 rad/s velocity (strong signal above noise)
            arm_u = arm_delta * self.cfg.near_goal_arm_speed_factor
            seq[t, BASE_DOFS : BASE_DOFS + arm_u.shape[0]] = arm_u

        seq = seq * np.asarray(self.qvel_to_ctrl, dtype=float)
        seq = seq * np.asarray(self.active_ctrl_mask)
        return jnp.asarray(seq, dtype=jnp.float32)

    def _interp_base_by_distance_np(
        self,
        base_path_array: jnp.ndarray,
        path_distances: jnp.ndarray,
        s: float,
    ) -> Optional[np.ndarray]:
        """Linear interpolation of base path at distance s along the path."""
        if base_path_array.shape[0] == 0:
            return None
        if base_path_array.shape[0] == 1:
            return np.asarray(base_path_array[0])

        distances = np.asarray(path_distances, dtype=float)
        total_length = distances[-1] if distances.size > 0 else 0.0
        s_clamped = float(np.clip(s, 0.0, total_length))
        idx = int(np.searchsorted(distances, s_clamped, side="right") - 1)
        idx = int(np.clip(idx, 0, base_path_array.shape[0] - 2))
        s0, s1 = distances[idx], distances[idx + 1]
        denom = max(s1 - s0, 1e-6)
        alpha = (s_clamped - s0) / denom
        base0 = np.asarray(base_path_array[idx])
        base1 = np.asarray(base_path_array[idx + 1])
        return (1.0 - alpha) * base0 + alpha * base1

    def _wrap_angle(self, angle: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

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
