import numpy as np
from typing import Optional, Callable
from planners.controllers.rrt import InformedRRTStar  # <- your newly merged RRT

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


class GlobalPlanner:
    """
    Global motion planner that finds a collision-free base path using Informed RRT*.
    Operates only in base space (x, y, yaw); arm configuration is handled by the local planner.
    """

    def __init__(self, model, data, rrt_callback: Optional[Callable] = None):
        """
        Initialize the global planner.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            rrt_callback: Optional callback for RRT visualization (called each iteration)
        """
        self.model = model
        self.data = data
        self.rrt_callback = rrt_callback
        self.rrt = InformedRRTStar(model, callback=rrt_callback)  # uses updated RRT

    def set_rrt_callback(self, callback: Optional[Callable]):
        """Set the RRT visualization callback."""
        self.rrt_callback = callback
        self.rrt.callback = callback

    def plan(self, start_qpos, goal_qpos, callback: Optional[Callable] = None):
        """
        Plan a global path from start to goal in base space.

        Args:
            start_qpos: ndarray of shape (nq,) - full configuration
            goal_qpos: ndarray of shape (nq,) - full configuration
            callback: Optional callback for RRT visualization (overrides instance callback)

        Returns:
            List of waypoints with 'base' key containing (x, y, yaw) positions
        """
        start_base = np.asarray(start_qpos[:BASE_DOFS], dtype=float)
        goal_base = np.asarray(goal_qpos[:BASE_DOFS], dtype=float)

        print(f"[GlobalPlanner] Planning path in base space (x, y, yaw)")

        # Use provided callback or fall back to instance callback
        viz_callback = callback if callback is not None else self.rrt_callback

        # call the updated InformedRRTStar
        path = self.rrt.plan(
            start_base,
            goal_base,
            start_qpos=start_qpos,
            goal_qpos=goal_qpos,
            callback=viz_callback
        )

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path
