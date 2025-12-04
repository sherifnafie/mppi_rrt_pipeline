import time
from typing import Optional
import numpy as np
from planners.controllers import MPPI

class LocalPlanner:
    """
    Local motion planner that uses an MPPI-style controller to follow the
    global path while accounting for collisions and waypoint timing.
    """

    def __init__(self, model, data, control_rate_hz: Optional[float] = None, control_decimation: int = 1):
        """
        Initialize the local planner.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            control_rate_hz: If set, compute MPPI at this wall-clock rate and hold previous controls in between.
            control_decimation: If >1, compute MPPI every Nth simulation step (zero-order hold otherwise).
        """
        self.model = model
        self.data = data
        self.path = []
        self.path_distance = 0.0  # distance along the path
        self.path_length = 0.0
        self.path_distances = np.zeros((0,), dtype=float)
        self.path_index = 0
        self.dt = model.opt.timestep
        self.control_rate_hz = control_rate_hz
        self.control_period = 1.0 / control_rate_hz if control_rate_hz and control_rate_hz > 0 else None
        self.control_decimation = max(1, int(control_decimation))
        self._last_control_time: Optional[float] = None
        self._last_control = None
        self._step_counter = 0
        self.mppi = MPPI(model)

    def set_path(self, path):
        """Set or replace the active path."""
        self.path = path or []
        self.path_distance = 0.0
        self.path_distances = self._compute_path_distances(self.path)
        self.path_length = float(self.path_distances[-1]) if self.path_distances.size else 0.0
        self.path_index = 0
        self._last_control_time = None
        self._last_control = None
        self._step_counter = 0
        self.mppi.reset()

    def compute_control(self, current_state, path):
        """
        Compute control commands to follow the path.

        Args:
            current_state: dict with 'qpos' key
            path: List of waypoints from global planner

        Returns:
            Control command (joint velocities or torques)
        """
        if path is not self.path:
            self.set_path(path)

        if not self.path:
            print("[LocalPlanner] No active path")
            return None

        # Cache current reference distance for this cycle.
        current_distance = self.path_distance

        self._step_counter += 1
        now = time.perf_counter()
        decimation_due = (self._step_counter % self.control_decimation) == 0
        time_due = (
            self.control_period is None
            or self._last_control_time is None
            or (now - self._last_control_time) >= self.control_period
        )
        should_update = (self._last_control is None) or (decimation_due and time_due)

        goal_qpos = self._goal_from_path(self.path)
        control = None
        if should_update:
            control = self.mppi.compute_control(current_state, self.path, current_distance, goal_qpos)
            if control is not None:
                self._last_control = control
                self._last_control_time = now
        else:
            control = self._last_control

        if control is None:
            return None

        # Update local path metrics from the controller (may differ for callable paths).
        if getattr(self.mppi, "path_distances", None) is not None:
            self.path_distances = np.asarray(self.mppi.path_distances)
            self.path_length = float(self.path_distances[-1]) if self.path_distances.size else 0.0

        # Advance reference distance using simulation timestep so the reference stays smooth even if we hold control.
        step_distance = self.dt * getattr(self.mppi, "desired_speed", 0.0)
        path_limit = self.path_length
        self.path_distance = min(path_limit, current_distance + step_distance)
        self.path_index = self._distance_to_index(self.path_distance)

        if self._reached_goal(current_state):
            print("[LocalPlanner] Path completed")
            return None

        return control

    def _reached_goal(self, current_state, threshold=0.05):
        """Check if current configuration is close enough to the final goal."""
        current_qpos = np.array(current_state['qpos'])
        target_qpos = self._goal_from_path(self.path)
        if target_qpos is None:
            return False
        distance = np.linalg.norm(target_qpos - current_qpos)
        return distance < threshold

    def _goal_from_path(self, path):
        if callable(path) or not path:
            return None
        last = path[-1]
        if isinstance(last, dict) and "qpos" in last:
            return np.array(last["qpos"])
        return np.array(last)

    def _compute_path_distances(self, path):
        """Compute cumulative distances for the provided path waypoints."""
        if path is None:
            return np.zeros((0,), dtype=float)
        if callable(path):
            path_array = self.mppi._prepare_path(path)
            arr = np.asarray(path_array) if path_array is not None else np.zeros((0, self.model.nq))
        else:
            if not path:
                return np.zeros((0,), dtype=float)
            arr = np.asarray([p.get("qpos") if isinstance(p, dict) else p for p in path], dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.size == 0:
            return np.zeros((0,), dtype=float)
        diffs = np.diff(arr, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        return np.concatenate(([0.0], np.cumsum(seg_lengths)))

    def _distance_to_index(self, distance: float) -> int:
        """Map a path distance to the nearest waypoint index for visualization."""
        if self.path_distances.size == 0:
            return 0
        clipped = float(np.clip(distance, 0.0, self.path_distances[-1]))
        idx = int(np.searchsorted(self.path_distances, clipped, side="right") - 1)
        return int(np.clip(idx, 0, len(self.path_distances) - 1))

    def reset(self):
        """Reset the local planner state."""
        self.set_path([])
