import numpy as np
import mujoco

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

        path = self._placeholder_rrt_star(start_qpos, goal_qpos)

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path

    def _placeholder_rrt_star(self, start_qpos, goal_qpos):
        """
        Placeholder for RRT* algorithm.
        Currently returns a simple linear interpolation in configuration space.
        """
        num_waypoints = 5
        path = []
        for i in range(num_waypoints):
            alpha = i / (num_waypoints - 1)
            qpos = (1 - alpha) * start_qpos + alpha * goal_qpos
            path.append({
                "qpos": qpos,
            })

        return path
