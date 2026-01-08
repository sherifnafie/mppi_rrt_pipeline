"""
Global planner wrapper for Informed RRT* with MuJoCo collision detection
Pure Python/NumPy CPU implementation
"""
import numpy as np
import mujoco
from informed_rrt_starV2 import InformedRRTStar


def plan_path(model_path, start, goal, max_nodes=6000, step_size=0.3, iterations=2000,
              goal_tolerance=0.1, goal_bias=0.15, callback=None, return_planner=False):
    """
    Plan a path from start to goal using Informed RRT*

    Args:
        model_path: path to MuJoCo scene XML
        start: np.array([x, y, theta]) - start configuration
        goal: np.array([x, y, theta]) - goal configuration
        max_nodes: maximum tree nodes
        step_size: maximum extension distance (default 0.3m for faster initial search)
        iterations: number of planning iterations
        goal_tolerance: distance to goal for success
        goal_bias: probability of sampling goal directly (0.15 = 15% goal bias)
        callback: optional function(planner) called after each iteration for visualization
        return_planner: if True, returns (path, planner) tuple for visualization

    Returns:
        np.array of waypoints (N, 3) or None if no path found
        If return_planner=True: tuple of (path, planner)
    """
    # Load MuJoCo model
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    # Find robot base joints
    try:
        base_x_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_x")
        base_y_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_y")
        base_theta_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_theta")

        base_x_addr = model.jnt_qposadr[base_x_id]
        base_y_addr = model.jnt_qposadr[base_y_id]
        base_theta_addr = model.jnt_qposadr[base_theta_id]
    except Exception as e:
        raise RuntimeError(f"Could not find robot base joints: {e}")

    # Get default qpos (arm in safe configuration)
    mujoco.mj_resetData(model, data)
    arm_default_qpos = data.qpos.copy()

    # Create collision checking function
    def collision_fn(config):
        """Check if configuration [x, y, theta] is in collision"""
        # Build full qpos
        qpos = arm_default_qpos.copy()
        qpos[base_x_addr] = config[0]
        qpos[base_y_addr] = config[1]
        qpos[base_theta_addr] = config[2]

        # Check collision with MuJoCo
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)

        return data.ncon > 0

    # Create planner and run
    planner = InformedRRTStar(
        start=start,
        goal=goal,
        collision_fn=collision_fn,
        max_nodes=max_nodes,
        step_size=step_size,
        goal_tolerance=goal_tolerance,
        goal_bias=goal_bias,
        callback=callback
    )

    path = planner.plan(iterations)

    if return_planner:
        return path, planner
    return path


def plan_and_visualize(model_path, start, goal, max_nodes=6000, step_size=0.3,
                       iterations=2000, goal_tolerance=0.1, goal_bias=0.15,
                       show_tree=True, save_path=None):
    """
    Plan path and show visualization with cubic trajectory.

    Args:
        model_path: path to MuJoCo scene XML
        start: np.array([x, y, theta]) - start configuration
        goal: np.array([x, y, theta]) - goal configuration
        max_nodes: maximum tree nodes
        step_size: maximum extension distance
        iterations: number of planning iterations
        goal_tolerance: distance to goal for success
        goal_bias: probability of sampling goal directly
        show_tree: whether to show RRT* tree in visualization
        save_path: if provided, save figure to this path

    Returns:
        tuple: (path, trajectory, fig)
            - path: np.array of waypoints (N, 3)
            - trajectory: dict with positions, velocities, accelerations, times
            - fig: matplotlib figure
    """
    import matplotlib.pyplot as plt

    # Plan path
    path, planner = plan_path(
        model_path=model_path,
        start=start,
        goal=goal,
        max_nodes=max_nodes,
        step_size=step_size,
        iterations=iterations,
        goal_tolerance=goal_tolerance,
        goal_bias=goal_bias,
        return_planner=True
    )

    # Generate trajectory
    trajectory = planner.generate_cubic_trajectory(path) if path is not None else None

    # Visualize
    fig, axes = planner.visualize(show_tree=show_tree, save_path=save_path)
    plt.show()

    return path, trajectory, fig