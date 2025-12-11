import numpy as np
from planners.controllers.rrt import DummyRRTStar

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


class GlobalPlanner:
    """
    Placeholder for global motion planner (RRT* will be implemented here).
    Responsible for finding a collision-free path from start to goal.

    The global planner operates only in base space (x, y, yaw) - the first 3 DOFs.
    Arm configuration is handled by the local planner.
    """

    def __init__(self, model, data):
        """
        Initialize the global planner.

        Args:
            model: MuJoCo model
            data: MuJoCo data
        """
        self.model = model
        self.data = data
        self.rrt = DummyRRTStar()

    def plan(self, start_qpos, goal_qpos):
        """
        Plan a global path from start to goal in base space.

        Args:
            start_qpos: ndarray of shape (nq,) - full configuration
            goal_qpos: ndarray of shape (nq,) - full configuration

        Returns:
            List of waypoints with 'base' key containing (x, y, yaw) positions
        """
        start_base = np.asarray(start_qpos[:BASE_DOFS], dtype=float)
        goal_base = np.asarray(goal_qpos[:BASE_DOFS], dtype=float)

        print(f"[GlobalPlanner] Planning path in base space (x, y, yaw)")

        path = self.rrt.plan(start_base, goal_base)

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path
