import numpy as np


class DummyRRTStar:
    """
    Temporary placeholder for RRT*.

    Generates a straight-line interpolation between start and goal in qpos space.
    """

    def __init__(self, num_waypoints: int = 5000):
        self.num_waypoints = num_waypoints

    def plan(self, start_qpos: np.ndarray, goal_qpos: np.ndarray):
        """Return a list of waypoint dicts with 'qpos' entries."""
        path = []
        for i in range(self.num_waypoints):
            alpha = i / (self.num_waypoints - 1)
            qpos = (1 - alpha) * start_qpos + alpha * goal_qpos
            path.append({"qpos": qpos})
        return path
