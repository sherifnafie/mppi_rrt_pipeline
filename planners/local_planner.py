import numpy as np
from planners.controllers import MPPIController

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
        self.mppi = MPPIController(model)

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

        control = self.mppi.compute_control(current_state, self.path, self.path_progress)

        # Advance along the path at the configured waypoint rate.
        self.path_progress = min(len(self.path) - 1, self.path_progress + self.dt * self.mppi.waypoints_per_second)

        if self._reached_goal(current_state):
            print("[LocalPlanner] Path completed")
            return None

        return control

    def _reached_goal(self, current_state, threshold=0.05):
        """Check if current configuration is close enough to the final goal."""
        current_qpos = np.array(current_state['qpos'])
        target_qpos = np.array(self.path[-1]['qpos'])
        distance = np.linalg.norm(target_qpos - current_qpos)
        return distance < threshold

    def reset(self):
        """Reset the local planner state."""
        self.set_path([])
