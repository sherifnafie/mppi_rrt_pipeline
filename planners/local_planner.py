import numpy as np
from planners.controllers import MPPI

# Number of base DOFs (x, y, yaw) - must match global_planner and mppi config
BASE_DOFS = 3


class LocalPlanner:
    """
    Local motion planner that uses an MPPI-style controller to follow the
    global path while accounting for collisions and waypoint timing.
    """

    def __init__(self, model, data):
        """
        Initialize the local planner.

        Args:
            model: MuJoCo model
            data: MuJoCo data
        """
        self.model = model
        self.data = data
        self.path = []
        self.path_distance = 0.0  # distance along the path
        self.path_length = 0.0
        self.path_distances = np.zeros((0,), dtype=float)
        self.path_index = 0
        self.dt = model.opt.timestep
        self.mppi = MPPI(model)

    def set_path(self, path):
        """Set or replace the active path."""
        self.path = path or []
        self.path_distance = 0.0
        self.path_distances = self._compute_path_distances(self.path)
        self.path_length = float(self.path_distances[-1]) if self.path_distances.size else 0.0
        self.path_index = 0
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

        # Find nearest waypoint by Euclidean distance in base space (x, y)
        current_qpos = np.array(current_state['qpos'])
        current_base_xy = current_qpos[:2]  # Only x, y for distance (yaw has different units)
        self.path_index, self.path_distance = self._find_nearest_waypoint(current_base_xy)

        goal_qpos = self._goal_from_path(self.path)
        control = self.mppi.compute_control(current_state, self.path, self.path_distance, goal_qpos)

        if control is None:
            return None

        # Update local path metrics from the controller (may differ for callable paths).
        if getattr(self.mppi, "path_distances", None) is not None:
            self.path_distances = np.asarray(self.mppi.path_distances)
            self.path_length = float(self.path_distances[-1]) if self.path_distances.size else 0.0

        if self._reached_goal(current_state):
            print("[LocalPlanner] Path completed")
            return None

        return control

    def _reached_goal(self, current_state, threshold=0.01):
        """Check if base position is close enough to the final base goal."""
        current_qpos = np.array(current_state['qpos'])
        current_base = current_qpos[:BASE_DOFS]
        target_base = self._goal_from_path(self.path)
        if target_base is None:
            return False
        distance = np.linalg.norm(target_base - current_base)
        return distance < threshold

    def _goal_from_path(self, path):
        """Extract the base goal (x, y, yaw) from the path's last waypoint."""
        if callable(path) or not path:
            return None
        last = path[-1]
        if isinstance(last, dict):
            if "base" in last:
                return np.array(last["base"])
            elif "qpos" in last:
                # Extract base from full qpos for backwards compatibility
                return np.array(last["qpos"][:BASE_DOFS])
        # Raw array - extract base
        arr = np.array(last)
        if arr.size > BASE_DOFS:
            return arr[:BASE_DOFS]
        return arr

    def _compute_path_distances(self, path):
        """Compute cumulative distances for the provided base-only path waypoints."""
        if path is None:
            return np.zeros((0,), dtype=float)
        if callable(path):
            path_array = self.mppi._prepare_path(path)
            arr = np.asarray(path_array) if path_array is not None else np.zeros((0, BASE_DOFS))
        else:
            if not path:
                return np.zeros((0,), dtype=float)
            # Extract base from each waypoint
            points = []
            for p in path:
                if isinstance(p, dict):
                    if "base" in p:
                        points.append(np.asarray(p["base"], dtype=float))
                    elif "qpos" in p:
                        points.append(np.asarray(p["qpos"][:BASE_DOFS], dtype=float))
                else:
                    waypoint = np.asarray(p, dtype=float)
                    if waypoint.size > BASE_DOFS:
                        waypoint = waypoint[:BASE_DOFS]
                    points.append(waypoint)
            arr = np.asarray(points, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.size == 0:
            return np.zeros((0,), dtype=float)
        diffs = np.diff(arr, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        return np.concatenate(([0.0], np.cumsum(seg_lengths)))

    def _find_nearest_waypoint(self, current_xy: np.ndarray) -> tuple:
        """
        Find the nearest waypoint by Euclidean distance in base XY space.

        Args:
            current_xy: ndarray of shape (2,) - current (x, y) position

        Returns:
            tuple (index, path_distance) of the nearest waypoint
        """
        if not self.path or callable(self.path):
            return 0, 0.0

        # Build array of waypoint XY positions
        waypoint_xys = []
        for p in self.path:
            if isinstance(p, dict):
                if "base" in p:
                    waypoint_xys.append(np.asarray(p["base"][:2], dtype=float))
                elif "qpos" in p:
                    waypoint_xys.append(np.asarray(p["qpos"][:2], dtype=float))
            else:
                waypoint_xys.append(np.asarray(p[:2], dtype=float))

        if not waypoint_xys:
            return 0, 0.0

        waypoint_xys = np.array(waypoint_xys)

        # Compute Euclidean distances to all waypoints
        distances = np.linalg.norm(waypoint_xys - current_xy, axis=1)

        # Find nearest waypoint
        nearest_idx = int(np.argmin(distances))

        # Get path distance at this waypoint
        if self.path_distances.size > nearest_idx:
            path_dist = float(self.path_distances[nearest_idx])
        else:
            path_dist = 0.0

        return nearest_idx, path_dist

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
