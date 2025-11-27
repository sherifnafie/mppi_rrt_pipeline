import numpy as np

class LocalPlanner:
    """
    Placeholder for local motion planner (MPPI will be implemented here).
    Responsible for generating control commands to follow the global path.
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
        self.current_waypoint_idx = 0

    def compute_control(self, current_pose, path):
        """
        Compute control commands to follow the path.

        Args:
            current_pose: dict with 'position' and 'orientation' keys
            path: List of waypoints from global planner

        Returns:
            Control command (joint velocities or torques)
        """
        if self.current_waypoint_idx >= len(path):
            print("[LocalPlanner] Path completed")
            return None

        target_waypoint = path[self.current_waypoint_idx]
        control = self._placeholder_mppi(current_pose, target_waypoint)

        if self._reached_waypoint(current_pose, target_waypoint):
            self.current_waypoint_idx += 1
            print(f"[LocalPlanner] Reached waypoint {self.current_waypoint_idx}/{len(path)}")

        return control

    def _placeholder_mppi(self, current_pose, target_waypoint):
        """
        Placeholder for MPPI algorithm.
        Currently returns a simple proportional control.
        """
        current_pos = np.array(current_pose['position'])
        target_pos = np.array(target_waypoint['position'])

        position_error = target_pos - current_pos
        control = position_error * 0.1

        return control

    def _reached_waypoint(self, current_pose, target_waypoint, threshold=0.05):
        """Check if current pose is close enough to target waypoint."""
        current_pos = np.array(current_pose['position'])
        target_pos = np.array(target_waypoint['position'])
        distance = np.linalg.norm(target_pos - current_pos)
        return distance < threshold

    def reset(self):
        """Reset the local planner state."""
        self.current_waypoint_idx = 0
