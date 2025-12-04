from planners.controllers.rrt import DummyRRTStar

class GlobalPlanner:
    """
    Placeholder for global motion planner (RRT* will be implemented here).
    Responsible for finding a collision-free path from start to goal.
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
        Plan a global path from start to goal.

        Args:
            start_qpos: ndarray of shape (nq,)
            goal_qpos: ndarray of shape (nq,)

        Returns:
            List of waypoints forming the path
        """
        print(f"[GlobalPlanner] Planning path in qpos space")

        path = self.rrt.plan(start_qpos, goal_qpos)

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path
