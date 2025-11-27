import numpy as np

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

    def plan(self, start_pose, goal_pose):
        """
        Plan a global path from start to goal.

        Args:
            start_pose: dict with 'position' and 'orientation' keys
            goal_pose: dict with 'position' and 'orientation' keys

        Returns:
            List of waypoints forming the path
        """
        print(f"[GlobalPlanner] Planning path from {start_pose['position']} to {goal_pose['position']}")

        path = self._placeholder_rrt_star(start_pose, goal_pose)

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path

    def _placeholder_rrt_star(self, start_pose, goal_pose):
        """
        Placeholder for RRT* algorithm.
        Currently returns a simple linear interpolation.
        """
        start_pos = np.array(start_pose['position'])
        goal_pos = np.array(goal_pose['position'])

        num_waypoints = 5
        path = []
        for i in range(num_waypoints):
            alpha = i / (num_waypoints - 1)
            position = (1 - alpha) * start_pos + alpha * goal_pos
            path.append({
                'position': position.tolist(),
                'orientation': start_pose['orientation']
            })

        return path
