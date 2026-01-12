"""
MPPI Debug Module - Toggleable visualization and logging for MPPI controller.

Usage:
    from planners.controllers.mppi.debug import MPPIDebug, DebugFlags

    # Create debug instance with desired flags
    debug = MPPIDebug(
        flags=DebugFlags(
            frequency=True,
            costs=True,
            rollouts=True,
            controls=True,
        ),
        mujoco_model=model,  # For in-sim visualization
        control_every_n_steps=1,  # Match rollout visualization to control dt
    )

    # In MPPI.compute_control(), call:
    debug.record_step(...)
    debug.visualize(data)  # Render to MuJoCo viewer
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List
from collections import deque
import time


@dataclass
class DebugFlags:
    """Toggle individual debug features on/off."""
    frequency: bool = False        # Print control loop frequency
    costs: bool = False            # Print cost statistics (min, max, mean, std)
    weights: bool = False          # Print soft-min weight distribution info
    controls: bool = False         # Print base_u vs final_u comparison
    rollouts: bool = False         # Enable rollout trajectory storage (for viz)
    path_progress: bool = False    # Print path distance info
    verbose: bool = False          # Extra detailed output

    def any_enabled(self) -> bool:
        return any([
            self.frequency, self.costs, self.weights,
            self.controls, self.rollouts, self.path_progress
        ])


@dataclass
class StepRecord:
    """Snapshot of MPPI state at one control step."""
    timestamp: float
    # Control inputs
    base_seq: np.ndarray           # (horizon, nu) - nominal sequence
    u_samples: np.ndarray          # (num_samples, horizon, nu) - all samples
    final_u_seq: np.ndarray        # (horizon, nu) - weighted average sequence
    u0: np.ndarray                 # (nu,) - final first control command
    # Cost info
    costs: np.ndarray              # (num_samples,) - cost per sample
    weights: np.ndarray            # (num_samples,) - soft-min weights
    # State info
    qpos: np.ndarray               # (nq,) - current joint positions
    path_distance: float           # Current distance along path
    desired_speed: float           # Desired speed along the path
    goal: np.ndarray               # (nq,) - terminal goal
    # Rollout positions (optional, expensive to store)
    rollout_qpos: Optional[np.ndarray] = None  # (num_samples, horizon, nq)


class MPPIDebug:
    """
    Debug helper for MPPI controller.

    Collects data each step, prints diagnostics, and optionally renders
    rollout trajectories in MuJoCo visualization.
    """

    def __init__(
        self,
        flags: Optional[DebugFlags] = None,
        mujoco_model=None,
        control_every_n_steps: int = 1,
        history_size: int = 100,
        print_every: int = 1,
    ):
        """
        Args:
            flags: Which debug features to enable
            mujoco_model: MuJoCo model for computing FK for visualization
            control_every_n_steps: Number of sim steps per control (for rollout viz timing)
            history_size: Number of steps to keep in history
            print_every: Print diagnostics every N steps (reduces spam)
        """
        self.flags = flags or DebugFlags()
        self.model = mujoco_model
        self.control_every_n_steps = max(1, int(control_every_n_steps))
        self.history_size = history_size
        self.print_every = print_every

        self.history: deque[StepRecord] = deque(maxlen=history_size)
        self.step_count = 0
        self._last_time: Optional[float] = None
        self._freq_filter: Optional[float] = None
        self._freq_alpha = 0.1  # EMA smoothing factor

        # Visualization state
        self._vis_rollout_indices: List[int] = []  # Which samples to visualize
        self._vis_num_rollouts: int = 10           # Default: show top 10
        self._vis_show_best: bool = True           # Show the best (min cost) rollout
        self._vis_show_weighted: bool = True       # Show weighted average trajectory
        self._vis_geom_ids: List[int] = []         # MuJoCo geom IDs for cleanup
        self._robot_body_cache: dict[int, set[int]] = {}

    # -------------------- Recording --------------------

    def record_step(
        self,
        qpos: np.ndarray,
        base_seq: np.ndarray,
        u_samples: np.ndarray,
        costs: np.ndarray,
        weights: np.ndarray,
        final_u_seq: np.ndarray,
        u0: np.ndarray,
        path_distance: float,
        desired_speed: float,
        goal: np.ndarray,
        rollout_qpos: Optional[np.ndarray] = None,
    ):
        """
        Record one MPPI step. Call this from MPPI.compute_control() after
        computing costs and weights but before returning.
        """
        now = time.time()

        record = StepRecord(
            timestamp=now,
            base_seq=np.asarray(base_seq).copy(),
            u_samples=np.asarray(u_samples).copy(),
            final_u_seq=np.asarray(final_u_seq).copy(),
            u0=np.asarray(u0).copy(),
            costs=np.asarray(costs).copy(),
            weights=np.asarray(weights).copy(),
            qpos=np.asarray(qpos).copy(),
            path_distance=float(path_distance),
            desired_speed=float(desired_speed),
            goal=np.asarray(goal).copy(),
            rollout_qpos=np.asarray(rollout_qpos).copy() if rollout_qpos is not None else None,
        )
        self.history.append(record)
        self.step_count += 1

        # Print diagnostics if enabled
        if self.step_count % self.print_every == 0:
            self._print_diagnostics(record, now)

        self._last_time = now

    def _print_diagnostics(self, record: StepRecord, now: float):
        """Print enabled debug info to console."""
        prefix = "[MPPI Debug]"

        # Frequency
        if self.flags.frequency and self._last_time is not None:
            dt = now - self._last_time
            freq = 1.0 / dt if dt > 0 else 0.0
            if self._freq_filter is None:
                self._freq_filter = freq
            else:
                self._freq_filter = (1 - self._freq_alpha) * self._freq_filter + self._freq_alpha * freq
            print(f"{prefix} Freq: {self._freq_filter:.1f} Hz (instant: {freq:.1f} Hz)")

        # Cost statistics
        if self.flags.costs:
            costs = record.costs
            print(f"{prefix} Costs: min={costs.min():.4f}, max={costs.max():.4f}, "
                  f"mean={costs.mean():.4f}, std={costs.std():.4f}")

        # Weight distribution
        if self.flags.weights:
            w = record.weights
            # Effective sample size: 1/sum(w^2) measures "peakedness"
            ess = 1.0 / (np.sum(w ** 2) + 1e-10)
            top_5_weight = np.sum(np.sort(w)[-5:])
            print(f"{prefix} Weights: max={w.max():.4f}, ESS={ess:.1f}/{len(w)}, top5_sum={top_5_weight:.3f}")

        # Control comparison
        if self.flags.controls:
            base_u0 = record.base_seq[0] if record.base_seq.shape[0] > 0 else np.zeros_like(record.u0)
            diff = record.u0 - base_u0
            print(f"{prefix} base_u[0]: [{_arr_str(base_u0)}]")
            print(f"{prefix} final_u0:  [{_arr_str(record.u0)}]")
            print(f"{prefix} delta:     [{_arr_str(diff)}] (norm={np.linalg.norm(diff):.4f})")

        # Path progress
        if self.flags.path_progress:
            print(f"{prefix} Distance: {record.path_distance:.3f}, speed: {record.desired_speed:.3f} units/s")

        # Verbose: dump more info
        if self.flags.verbose:
            best_idx = int(np.argmin(record.costs))
            worst_idx = int(np.argmax(record.costs))
            print(f"{prefix} Best sample idx: {best_idx}, cost: {record.costs[best_idx]:.4f}")
            print(f"{prefix} Worst sample idx: {worst_idx}, cost: {record.costs[worst_idx]:.4f}")
            print(f"{prefix} Current qpos: [{_arr_str(record.qpos)}]")
            print(f"{prefix} Goal qpos:    [{_arr_str(record.goal)}]")

    # -------------------- Visualization --------------------

    def configure_visualization(
        self,
        num_rollouts: int = 10,
        show_best: bool = True,
        show_weighted: bool = True,
        sample_indices: Optional[List[int]] = None,
    ):
        """
        Configure which rollouts to visualize.

        Args:
            num_rollouts: Show top N lowest-cost rollouts
            show_best: Highlight the single best (min cost) rollout
            show_weighted: Show the weighted average trajectory
            sample_indices: Explicitly specify which sample indices to show (overrides num_rollouts)
        """
        self._vis_num_rollouts = num_rollouts
        self._vis_show_best = show_best
        self._vis_show_weighted = show_weighted
        if sample_indices is not None:
            self._vis_rollout_indices = list(sample_indices)
        else:
            self._vis_rollout_indices = []

    def visualize(self, data, viewer=None, on_complete=None):
        """
        Render debug visualizations into MuJoCo viewer.

        Re-simulates a random subset of rollouts with full MuJoCo physics,
        detecting actual collisions during simulation.

        Args:
            data: MuJoCo data object
            viewer: MuJoCo viewer (mujoco.viewer or passive viewer handle)
            on_complete: Optional callback invoked after visualization completes.
                         Useful for refreshing other overlays that share user geoms.
        """
        if not self.flags.rollouts or self.model is None:
            if on_complete:
                on_complete()
            return
        if not self.history:
            if on_complete:
                on_complete()
            return

        # Get scene and reset geom count for this frame
        scn = self._get_scene(viewer)
        if scn is None:
            if self.flags.verbose:
                print("[MPPI Debug] No scene available for visualization")
            if on_complete:
                on_complete()
            return

        # Reset user geoms each frame
        scn.ngeom = 0

        record = self.history[-1]
        z_height = 0.13  # Vertical offset for visibility

        # Find base body for position extraction
        base_id = self._find_base_body_id()

        # Current position marker
        current_pos = np.array([data.xpos[base_id, 0], data.xpos[base_id, 1], z_height])
        self._add_sphere(scn, current_pos, 0.03, np.array([1.0, 0.0, 0.0, 1.0]))

        # Random subset of rollouts
        num_samples = record.u_samples.shape[0]
        rng = np.random.default_rng()
        indices = rng.choice(num_samples, size=min(self._vis_num_rollouts, num_samples), replace=False).tolist()

        # Track collision objects across all rollouts (for logging)
        all_collision_bodies = set()

        # Re-simulate each selected rollout
        for rank, idx in enumerate(indices):
            # Get actual trajectory and collision info by re-simulating
            positions, collision_bodies = self._simulate_rollout_with_collision(
                data, record.u_samples[idx], base_id, z_height
            )
            has_collision = len(collision_bodies) > 0
            all_collision_bodies.update(collision_bodies)

            # Color scheme: red=collision, blue=no collision
            if has_collision:
                color = np.array([1.0, 0.2, 0.1, 0.8])  # Red
                radius = 0.005
            else:
                alpha = 0.5 + 0.4 * (1.0 - rank / max(len(indices), 1))
                color = np.array([0.3, 0.5, 1.0, alpha])  # Blue gradient
                radius = 0.003

            # Draw trajectory
            for t in range(len(positions) - 1):
                self._add_connector(scn, positions[t], positions[t + 1], radius, color)

        # Weighted average trajectory (yellow) - what MPPI actually executes
        weighted_positions, weighted_collisions = self._simulate_rollout_with_collision(
            data, record.final_u_seq, base_id, z_height
        )
        all_collision_bodies.update(weighted_collisions)

        for t in range(len(weighted_positions) - 1):
            self._add_connector(
                scn, weighted_positions[t], weighted_positions[t + 1],
                0.008, np.array([1.0, 0.8, 0.0, 1.0])  # Yellow
            )

        # Log collision info
        if self.flags.verbose:
            if all_collision_bodies:
                print(f"[MPPI Debug] Collisions with: {', '.join(sorted(all_collision_bodies))}")

        # Invoke callback after all visualization is complete
        if on_complete:
            on_complete()

    def _find_base_body_id(self) -> int:
        """Find the base body ID for position extraction."""
        import mujoco
        for name in ["base_link", "link_base", "base", "torso", "body"]:
            try:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if bid >= 0:
                    return bid
            except Exception:
                continue
        return 1  # Fallback to first non-world body

    # Bodies to ignore for collision detection (ground, floor, robot base)
    IGNORED_COLLISION_BODIES = {
        "world", "floor", "ground", "base_platform", "ground_plane",
        "base", "base_link", "link_base",  # Robot base on ground is expected
    }
    # Geoms to ignore (ground planes, decorative assets)
    IGNORED_COLLISION_GEOMS = {
        "floor", "ground", "groundplane", "ground_plane",
    }

    def _get_robot_body_ids(self, base_id: int) -> set[int]:
        """
        Return all body IDs that belong to the robot (descendants of the base).
        Cached per base_id so we can filter robot self-contacts out of collision logs.
        """
        if base_id in self._robot_body_cache:
            return self._robot_body_cache[base_id]

        parent = np.asarray(self.model.body_parentid, dtype=int)
        robot_ids: set[int] = set()
        stack = [base_id]
        while stack:
            current = stack.pop()
            if current in robot_ids:
                continue
            robot_ids.add(current)
            children = np.nonzero(parent == current)[0].tolist()
            stack.extend(children)

        self._robot_body_cache[base_id] = robot_ids
        return robot_ids

    def _simulate_rollout_with_collision(
        self, data, u_seq: np.ndarray, base_id: int, z_height: float
    ) -> tuple:
        """
        Re-simulate a control sequence with full MuJoCo physics.
        Returns (positions, collision_body_names) where positions is list of
        (x, y, z_height) and collision_body_names is set of obstacle names hit.
        Filters out ground/floor contacts.
        """
        import mujoco

        # Save current simulation state
        saved_qpos = data.qpos.copy()
        saved_qvel = data.qvel.copy()
        saved_ctrl = data.ctrl.copy()
        saved_time = data.time

        positions = []
        collision_bodies = set()
        horizon = u_seq.shape[0]
        nu = min(u_seq.shape[1], self.model.nu)
        robot_body_ids = self._get_robot_body_ids(base_id)
        ctrl_low = self.model.actuator_ctrlrange[:nu, 0]
        ctrl_high = self.model.actuator_ctrlrange[:nu, 1]

        for t in range(horizon):
            # Apply control from this rollout
            ctrl = np.clip(u_seq[t, :nu], ctrl_low, ctrl_high)
            data.ctrl[:nu] = ctrl

            # Step physics: hold control for N sim steps to match control dt.
            for _ in range(self.control_every_n_steps):
                mujoco.mj_step(self.model, data)

                # Check for collisions (ignoring ground/floor contacts)
                if data.ncon > 0:
                    for i in range(data.ncon):
                        contact = data.contact[i]
                        geom1, geom2 = contact.geom1, contact.geom2
                        body1 = self.model.geom_bodyid[geom1]
                        body2 = self.model.geom_bodyid[geom2]

                        # Get geom and body names (geom names are more informative for obstacles)
                        try:
                            geom1_name = self.model.geom(geom1).name or ""
                            geom2_name = self.model.geom(geom2).name or ""
                        except Exception:
                            geom1_name = ""
                            geom2_name = ""

                        try:
                            name1 = self.model.body(body1).name or ""
                            name2 = self.model.body(body2).name or ""
                        except Exception:
                            continue

                        name1_lower = name1.lower()
                        name2_lower = name2.lower()
                        geom1_lower = geom1_name.lower()
                        geom2_lower = geom2_name.lower()

                        # Ignore robot self-contacts; still report world-body contacts using geom names.
                        name1_ignored = (
                            geom1_lower in self.IGNORED_COLLISION_GEOMS
                            or body1 in robot_body_ids
                            or (not geom1_name and (name1_lower in self.IGNORED_COLLISION_BODIES or not name1))
                        )
                        name2_ignored = (
                            geom2_lower in self.IGNORED_COLLISION_GEOMS
                            or body2 in robot_body_ids
                            or (not geom2_name and (name2_lower in self.IGNORED_COLLISION_BODIES or not name2))
                        )

                        if name1_ignored and name2_ignored:
                            continue  # Only robot/ground were involved

                        # Record non-ignored geoms/bodies (prefer geom names for obstacles)
                        if not name1_ignored:
                            collision_bodies.add(geom1_name or name1)
                        if not name2_ignored:
                            collision_bodies.add(geom2_name or name2)

            # Record base position after the control hold
            pos = np.array([data.xpos[base_id, 0], data.xpos[base_id, 1], z_height])
            positions.append(pos)

        # Restore original state
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        data.ctrl[:] = saved_ctrl
        data.time = saved_time
        mujoco.mj_forward(self.model, data)

        return positions, collision_bodies

    def _compute_rollout_ee_positions(
        self,
        qpos0: np.ndarray,
        u_samples: np.ndarray,
        indices: List[int],
        dt: float,
        data,
    ) -> dict:
        """
        Compute EE positions for selected rollout samples using kinematic integration.

        Returns dict mapping sample index -> list of EE positions (one per timestep).
        """
        import mujoco

        ee_positions = {}
        horizon = u_samples.shape[1]

        # Cache EE body ID
        try:
            ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link_gripper")
        except Exception:
            ee_id = -1

        if ee_id < 0:
            return ee_positions

        # Save current state
        saved_qpos = data.qpos.copy()

        for idx in indices:
            positions = []
            qpos = qpos0.copy()

            for t in range(horizon):
                # Simple kinematic integration: qpos += ctrl * dt
                ctrl = u_samples[idx, t]
                qpos = qpos + ctrl * dt

                # Compute FK to get EE position
                data.qpos[:self.model.nq] = qpos[:self.model.nq]
                mujoco.mj_fwdPosition(self.model, data)
                positions.append(data.xpos[ee_id].copy())

            ee_positions[idx] = positions

        # Restore original state
        data.qpos[:] = saved_qpos
        mujoco.mj_fwdPosition(self.model, data)

        return ee_positions

    def _compute_single_trajectory_ee(
        self,
        qpos0: np.ndarray,
        u_seq: np.ndarray,
        dt: float,
        data,
    ) -> List[np.ndarray]:
        """Compute EE positions for a single control sequence."""
        import mujoco

        try:
            ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link_gripper")
        except Exception:
            return []

        if ee_id < 0:
            return []

        saved_qpos = data.qpos.copy()
        positions = []
        qpos = qpos0.copy()

        for t in range(u_seq.shape[0]):
            ctrl = u_seq[t]
            qpos = qpos + ctrl * dt
            data.qpos[:self.model.nq] = qpos[:self.model.nq]
            mujoco.mj_fwdPosition(self.model, data)
            positions.append(data.xpos[ee_id].copy())

        data.qpos[:] = saved_qpos
        mujoco.mj_fwdPosition(self.model, data)

        return positions

    def _render_trajectories(
        self,
        scn,
        ee_positions: dict,
        indices: List[int],
        costs: np.ndarray,  # noqa: ARG002 - kept for potential future use
        best_idx: int,
    ):
        """Render multiple rollout trajectories."""
        if scn is None:
            return

        for rank, idx in enumerate(indices):
            if idx not in ee_positions:
                continue

            positions = ee_positions[idx]
            is_best = (idx == best_idx) and self._vis_show_best

            # Color based on rank: best=green, others=blue gradient
            alpha = 0.6 + 0.4 * (1.0 - rank / max(len(indices), 1))
            if is_best:
                color = np.array([0.2, 1.0, 0.2, 1.0])  # Green, full alpha
                size = 0.04  # Much larger
            else:
                color = np.array([0.3, 0.5, 1.0, alpha])  # Blue
                size = 0.025  # Larger

            # Draw connectors between consecutive positions
            for t in range(len(positions) - 1):
                self._add_connector(scn, positions[t], positions[t + 1], size, color)

    def _render_single_trajectory(
        self,
        scn,
        ee_positions: List[np.ndarray],
        color: np.ndarray,
        size: float,
    ):
        """Render a single trajectory (e.g., weighted average)."""
        if scn is None or not ee_positions:
            return

        for t in range(len(ee_positions) - 1):
            self._add_connector(scn, ee_positions[t], ee_positions[t + 1], size, color)

    def _get_scene(self, viewer):
        """Get the MuJoCo scene from various viewer types."""
        if viewer is None:
            return None

        # Try different viewer APIs
        if hasattr(viewer, 'user_scn') and viewer.user_scn is not None:
            return viewer.user_scn
        if hasattr(viewer, 'scn') and viewer.scn is not None:
            return viewer.scn
        if hasattr(viewer, '_user_scn') and viewer._user_scn is not None:
            return viewer._user_scn

        # Debug: print what the viewer has
        if self.flags.verbose:
            attrs = [a for a in dir(viewer) if not a.startswith('_')]
            print(f"[MPPI Debug] Viewer attrs: {attrs[:20]}...")  # First 20

        return None

    def _add_sphere(self, scn, pos: np.ndarray, radius: float, rgba: np.ndarray):
        """Add a sphere at the given position."""
        import mujoco

        if scn is None or scn.ngeom >= scn.maxgeom:
            return

        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0, 0], dtype=np.float64),
            pos.astype(np.float64),
            np.eye(3).flatten().astype(np.float64),
            rgba.astype(np.float32),
        )
        scn.ngeom += 1

    def _add_connector(self, scn, pos1: np.ndarray, pos2: np.ndarray, width: float, rgba: np.ndarray):
        """Add a line/capsule connector between two points."""
        import mujoco

        if scn is None or scn.ngeom >= scn.maxgeom:
            return

        # mjv_connector expects from_ and to as (3,) arrays
        from_pos = np.asarray(pos1, dtype=np.float64).reshape(3)
        to_pos = np.asarray(pos2, dtype=np.float64).reshape(3)

        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3).flatten().astype(np.float64),
            rgba.astype(np.float32),
        )
        mujoco.mjv_connector(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            width,
            from_pos,
            to_pos,
        )
        scn.ngeom += 1

    # -------------------- Analysis Helpers --------------------

    def get_cost_breakdown(self, record: Optional[StepRecord] = None) -> dict:
        """
        Get detailed cost information from the last step.
        Returns dict with cost statistics.
        """
        if record is None:
            if not self.history:
                return {}
            record = self.history[-1]

        costs = record.costs
        weights = record.weights

        return {
            "min": float(costs.min()),
            "max": float(costs.max()),
            "mean": float(costs.mean()),
            "std": float(costs.std()),
            "best_idx": int(np.argmin(costs)),
            "worst_idx": int(np.argmax(costs)),
            "effective_sample_size": float(1.0 / (np.sum(weights ** 2) + 1e-10)),
            "num_samples": len(costs),
        }

    def get_control_stats(self, record: Optional[StepRecord] = None) -> dict:
        """Get control input statistics."""
        if record is None:
            if not self.history:
                return {}
            record = self.history[-1]

        base_u0 = record.base_seq[0] if record.base_seq.shape[0] > 0 else np.zeros_like(record.u0)

        return {
            "base_u0": base_u0.tolist(),
            "final_u0": record.u0.tolist(),
            "delta_norm": float(np.linalg.norm(record.u0 - base_u0)),
            "final_u0_norm": float(np.linalg.norm(record.u0)),
            "base_u0_norm": float(np.linalg.norm(base_u0)),
        }

    def get_frequency(self) -> Optional[float]:
        """Return current smoothed control frequency, or None if not tracking."""
        return self._freq_filter

    def clear_history(self):
        """Clear recorded history."""
        self.history.clear()
        self.step_count = 0
        self._last_time = None
        self._freq_filter = None


# -------------------- Utilities --------------------

def _arr_str(arr: np.ndarray, precision: int = 3, max_items: int = 8) -> str:
    """Format numpy array as compact string for printing."""
    if arr is None:
        return "None"
    flat = np.asarray(arr).flatten()
    if len(flat) <= max_items:
        return ", ".join(f"{v:.{precision}f}" for v in flat)
    else:
        front = ", ".join(f"{v:.{precision}f}" for v in flat[:max_items // 2])
        back = ", ".join(f"{v:.{precision}f}" for v in flat[-max_items // 2:])
        return f"{front}, ..., {back}"


# -------------------- Convenience factory --------------------

def create_debug(
    enabled: bool = True,
    model=None,
    control_every_n_steps: int = 1,
    frequency: bool = True,
    costs: bool = True,
    weights: bool = False,
    controls: bool = True,
    rollouts: bool = False,
    path_progress: bool = False,
    verbose: bool = False,
    print_every: int = 10,
) -> Optional[MPPIDebug]:
    """
    Factory function to create an MPPIDebug instance with common settings.

    Args:
        enabled: If False, returns None (no-op debug)
        model: MuJoCo model for visualization
        control_every_n_steps: Number of sim steps per control (for rollout viz timing)
        frequency: Print control loop frequency
        costs: Print cost statistics
        weights: Print weight distribution
        controls: Print base_u vs final_u
        rollouts: Enable rollout storage for visualization
        path_progress: Print path distance info
        verbose: Extra detailed output
        print_every: Print diagnostics every N steps

    Returns:
        MPPIDebug instance or None if disabled
    """
    if not enabled:
        return None

    flags = DebugFlags(
        frequency=frequency,
        costs=costs,
        weights=weights,
        controls=controls,
        rollouts=rollouts,
        path_progress=path_progress,
        verbose=verbose,
    )

    return MPPIDebug(
        flags=flags,
        mujoco_model=model,
        control_every_n_steps=control_every_n_steps,
        print_every=print_every,
    )
