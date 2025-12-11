import numpy as np


class DummyRRTStar:
    """
    Temporary placeholder for RRT*.

    Generates a straight-line interpolation between start and goal in base space.
    Base space consists of the first 3 DOFs: (x, y, yaw).
    """

    def __init__(self, num_waypoints: int = 5000):
        self.num_waypoints = num_waypoints

    def plan(self, start_base: np.ndarray, goal_base: np.ndarray):
        """
        Return a list of waypoint dicts with 'base' entries.

        Args:
            start_base: ndarray of shape (3,) - base pose (x, y, yaw)
            goal_base: ndarray of shape (3,) - base pose (x, y, yaw)

        Returns:
            List of dicts with 'base' key containing (x, y, yaw) positions
        """
        path = []
        for i in range(self.num_waypoints):
            alpha = i / (self.num_waypoints - 1)
            base = (1 - alpha) * start_base + alpha * goal_base
            path.append({"base": base})
        return path
