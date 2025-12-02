import numpy as np
from planners.controllers import MPPI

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
        self.path_progress = 0.0  # in waypoint index units
        self.dt = model.opt.timestep
        self.mppi = MPPI(model)

    def set_path(self, path):
        """Set or replace the active path."""
        self.path = path or []
        self.path_progress = 0.0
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

        goal_qpos = self._goal_from_path(self.path)
        control = self.mppi.compute_control(current_state, self.path, self.path_progress, goal_qpos)

        # Advance along the path at the configured waypoint rate.
        advance_rate = getattr(self.mppi, "progress_rate", 1.0)
        path_limit = getattr(self.mppi, "path_length", len(self.path) - 1)
        self.path_progress = min(path_limit, self.path_progress + self.dt * advance_rate)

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

    def reset(self):
        """Reset the local planner state."""
        self.set_path([])
