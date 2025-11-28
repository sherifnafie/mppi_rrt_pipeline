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

    def compute_control(self, current_state, path):
        """
        Compute control commands to follow the path.

        Args:
            current_state: dict with 'qpos' key
            path: List of waypoints from global planner

        Returns:
            Control command (joint velocities or torques)
        """
        if self.current_waypoint_idx >= len(path):
            print("[LocalPlanner] Path completed")
            return None

        target_waypoint = path[self.current_waypoint_idx]
        control = self._placeholder_mppi(current_state, target_waypoint)

        if self._reached_waypoint(current_state, target_waypoint):
            self.current_waypoint_idx += 1
            print(f"[LocalPlanner] Reached waypoint {self.current_waypoint_idx}/{len(path)}")

        return control

    def _placeholder_mppi(self, current_state, target_waypoint):
        """
        Placeholder for MPPI algorithm.
        Currently returns a simple proportional control.
        """
        current_qpos = np.array(current_state['qpos'])
        target_qpos = np.array(target_waypoint['qpos'])

        position_error = target_qpos - current_qpos
        control = position_error * 0.1

        return control

    def _reached_waypoint(self, current_state, target_waypoint, threshold=0.05):
        """Check if current configuration is close enough to target waypoint."""
        current_qpos = np.array(current_state['qpos'])
        target_qpos = np.array(target_waypoint['qpos'])
        distance = np.linalg.norm(target_qpos - current_qpos)
        return distance < threshold

    def reset(self):
        """Reset the local planner state."""
        self.current_waypoint_idx = 0
