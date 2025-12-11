import numpy as np
from planners.controllers.rrt import InformedRRTStar

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


class GlobalPlanner:
    """
    Global motion planner that finds a collision-free base path using Informed RRT*.
    Operates only in base space (x, y, yaw); arm configuration is handled by the local planner.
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
        self.rrt = InformedRRTStar(model)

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

        path = self.rrt.plan(start_base, goal_base, start_qpos=start_qpos, goal_qpos=goal_qpos)

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path
