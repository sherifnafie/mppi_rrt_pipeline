import mujoco
import mujoco.viewer
import numpy as np
import threading
import time
from scipy.interpolate import CubicSpline
from RRT_debug_global_planner import plan_path

# -------------------------------
# Load scene
# -------------------------------
from pathlib import Path

# Get the parent directory (PDM) where simple_scene.xml is located
script_dir = Path(__file__).parent
pdm_dir = script_dir.parent.parent.parent/"scenes"
model_path = str(pdm_dir / "simple_scene.xml")

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# -------------------------------
# Get robot's current position from simulation
# -------------------------------
# Find the robot base joints
base_x_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_x")
base_y_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_y")
base_theta_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_theta")

base_x_addr = model.jnt_qposadr[base_x_id]
base_y_addr = model.jnt_qposadr[base_y_id]
base_theta_addr = model.jnt_qposadr[base_theta_id]

# Reset simulation to get initial state
mujoco.mj_resetData(model, data)

# Get robot's current position from qpos
start_x = float(data.qpos[base_x_addr])
start_y = float(data.qpos[base_y_addr])
start_theta = float(data.qpos[base_theta_addr])

# Define start and goal positions for robot base
start = np.array([start_x, start_y, start_theta])   # robot's current position
goal  = np.array([5.5, -3.0, np.pi/3])               # goal position MUCH FURTHER (x, y, yaw)

print(f"Robot starting position: [{start_x:.2f}, {start_y:.2f}, {start_theta:.2f}]")
print(f"Goal position: [{goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.2f}]")

# -------------------------------
# Configuration
# -------------------------------
ANIMATE_ROBOT = True           # Set to True to animate robot along trajectory
ANIMATION_SPEED = 0.5          # Speed multiplier for animation (slower to appreciate path)
TRAJECTORY_SAMPLES = 300       # More samples for smoother trajectory curve
SHOW_VELOCITY_VECTORS = False  # Disable velocity vectors for cleaner view

# -------------------------------
# Shared state for visualization
# -------------------------------
class VisualizationState:
    def __init__(self):
        self.nodes = []
        self.parents = []
        self.goal_nodes = []
        self.best_path = None
        self.best_cost = np.inf
        self.planning_done = False
        self.lock = threading.Lock()

        # Cubic trajectory data
        self.trajectory_positions = None   # (N, 3) sampled positions along cubic spline
        self.trajectory_velocities = None  # (N, 3) velocities at each sample
        self.trajectory_times = None       # (N,) time values
        self.total_time = 0.0

        # Animation state
        self.animation_start_time = None
        self.is_animating = False

viz_state = VisualizationState()


# -------------------------------
# Cubic trajectory generation
# -------------------------------
def generate_cubic_trajectory(waypoints, num_samples=100, total_time=None):
    """
    Generate a smooth cubic spline trajectory through waypoints.

    Args:
        waypoints: list or array of (x, y, theta) waypoints
        num_samples: number of points to sample along the trajectory
        total_time: total duration (if None, uses path length)

    Returns:
        dict with positions, velocities, times, total_time
    """
    if waypoints is None or len(waypoints) < 2:
        return None

    waypoints = np.array(waypoints)
    n_waypoints = len(waypoints)
    n_dims = waypoints.shape[1]

    # Compute cumulative distance for time parameterization
    segment_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    total_length = np.sum(segment_lengths)
    cumulative_dist = np.concatenate([[0], np.cumsum(segment_lengths)])

    # Set total time (default: 1 second per meter, minimum 2 seconds)
    if total_time is None:
        total_time = max(2.0, total_length * 1.5)

    # Normalize to time
    if total_length > 0:
        waypoint_times = cumulative_dist / total_length * total_time
    else:
        waypoint_times = np.linspace(0, total_time, n_waypoints)

    # Build cubic splines for each dimension
    splines = []
    for d in range(n_dims):
        cs = CubicSpline(waypoint_times, waypoints[:, d], bc_type='natural')
        splines.append(cs)

    # Sample trajectory
    times = np.linspace(0, total_time, num_samples)
    positions = np.column_stack([cs(times) for cs in splines])
    velocities = np.column_stack([cs(times, 1) for cs in splines])

    return {
        'positions': positions,
        'velocities': velocities,
        'times': times,
        'total_time': total_time,
        'waypoints': waypoints
    }

# -------------------------------
# Visualization callback
# -------------------------------
viz_update_counter = [0]  # Use list to allow modification in closure
last_traj_update = [0]    # Track when we last updated trajectory

def planning_callback(planner):
    """Called by planner after each iteration to update visualization state"""
    viz_update_counter[0] += 1

    # Only update visualization every 10 iterations for performance
    if viz_update_counter[0] % 10 != 0:
        return

    with viz_state.lock:
        viz_state.nodes = [node.copy() for node in planner.nodes]
        viz_state.parents = planner.parents.copy()
        viz_state.goal_nodes = planner.goal_nodes.copy()

        # Extract current best path if goal found
        if planner.goal_nodes:
            best_idx = min(planner.goal_nodes, key=lambda idx: planner.costs[idx])
            new_cost = planner.costs[best_idx]

            # Only update path if cost improved significantly
            if new_cost < viz_state.best_cost - 0.01:
                viz_state.best_cost = new_cost
                path = []
                idx = best_idx
                while idx >= 0:
                    path.append(planner.nodes[idx].copy())
                    idx = planner.parents[idx]
                path.reverse()
                viz_state.best_path = path

                # Only regenerate trajectory every 100 iterations (expensive operation)
                # This fixes the slowdown issue
                if viz_update_counter[0] - last_traj_update[0] >= 100:
                    last_traj_update[0] = viz_update_counter[0]
                    traj = generate_cubic_trajectory(path, num_samples=TRAJECTORY_SAMPLES)
                    if traj is not None:
                        viz_state.trajectory_positions = traj['positions']
                        viz_state.trajectory_velocities = traj['velocities']
                        viz_state.trajectory_times = traj['times']
                        viz_state.total_time = traj['total_time']

# -------------------------------
# Planning thread
# -------------------------------
def run_planning():
    """Run path planning in separate thread"""
    print("Planning path...")
    waypoints = plan_path(
        model_path=model_path,
        start=start,
        goal=goal,
        max_nodes=8000,
        step_size=0.25,         # Larger steps for faster exploration
        iterations=10000,       # More iterations for longer path
        goal_tolerance=0.3,
        goal_bias=0.20,         # Higher goal bias (20%) for faster initial path
        callback=planning_callback
    )

    with viz_state.lock:
        if waypoints is not None:
            viz_state.best_path = waypoints
            # Generate final cubic trajectory with HIGH sample count for ultra-smooth visualization
            final_samples = TRAJECTORY_SAMPLES * 3  # Even more samples for final display
            traj = generate_cubic_trajectory(waypoints, num_samples=final_samples)
            if traj is not None:
                viz_state.trajectory_positions = traj['positions']
                viz_state.trajectory_velocities = traj['velocities']
                viz_state.trajectory_times = traj['times']
                viz_state.total_time = traj['total_time']
                print(f"Cubic trajectory: {len(waypoints)} waypoints -> {len(traj['positions'])} smooth samples")
                print(f"Trajectory duration: {traj['total_time']:.2f}s")
        else:
            viz_state.best_path = np.array([start, goal])

        viz_state.planning_done = True

        # Start animation if enabled
        if ANIMATE_ROBOT and viz_state.trajectory_positions is not None:
            viz_state.animation_start_time = time.time()
            viz_state.is_animating = True
            print("Starting trajectory animation... (robot follows smooth cubic spline)")

    print("Planning complete!")

# Start planning in background thread
planning_thread = threading.Thread(target=run_planning, daemon=True)
planning_thread.start()

# -------------------------------
# Helper function to create rotation matrix for capsule alignment
# -------------------------------
def get_capsule_rotation(direction):
    """Get rotation matrix to align capsule (z-axis) with direction vector."""
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return np.eye(3), 0

    direction_norm = direction / length
    z_axis = np.array([0, 0, 1])
    v = np.cross(z_axis, direction_norm)
    s = np.linalg.norm(v)
    c = np.dot(z_axis, direction_norm)

    if s > 1e-6:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rotation_matrix = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
    else:
        rotation_matrix = np.eye(3) if c > 0 else np.diag([1, -1, -1])

    return rotation_matrix, length


def draw_line_segment(viewer, from_pos, to_pos, radius, rgba):
    """Draw a line segment as a capsule."""
    if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
        return False

    direction = to_pos - from_pos
    rotation_matrix, length = get_capsule_rotation(direction)

    if length < 1e-6:
        return False

    midpoint = (from_pos + to_pos) / 2

    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[viewer.user_scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[radius, 0, length / 2],
        pos=midpoint,
        mat=rotation_matrix.flatten(),
        rgba=rgba,
    )
    viewer.user_scn.ngeom += 1
    return True


def draw_sphere(viewer, pos, radius, rgba):
    """Draw a sphere marker."""
    if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
        return False

    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[viewer.user_scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        pos=pos,
        mat=np.eye(3).flatten(),
        rgba=rgba,
    )
    viewer.user_scn.ngeom += 1
    return True


def draw_arrow(viewer, from_pos, direction, length, radius, rgba):
    """Draw an arrow (line + cone tip) to show direction."""
    if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom - 1:
        return False

    # Normalize and scale direction
    dir_norm = np.linalg.norm(direction)
    if dir_norm < 1e-6:
        return False
    direction = direction / dir_norm * length

    to_pos = from_pos + direction

    # Draw shaft
    draw_line_segment(viewer, from_pos, to_pos, radius, rgba)

    return True


# -------------------------------
# Launch viewer and visualize in real-time
# -------------------------------
print("Launching viewer...")
print("Controls:")
print("  - Watch RRT* tree grow in real-time (gray)")
print("  - Waypoints shown as red spheres")
print("  - Cubic trajectory shown as smooth blue curve")
if ANIMATE_ROBOT:
    print("  - Robot will animate along trajectory after planning")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # Acquire lock and get current visualization state
        with viz_state.lock:
            nodes = viz_state.nodes.copy() if viz_state.nodes else []
            parents = viz_state.parents.copy() if viz_state.parents else []
            goal_nodes = viz_state.goal_nodes.copy() if viz_state.goal_nodes else []
            best_path = viz_state.best_path.copy() if viz_state.best_path is not None else None
            if isinstance(best_path, list):
                best_path = [wp.copy() for wp in best_path]
            planning_done = viz_state.planning_done
            best_cost = viz_state.best_cost

            # Get trajectory data
            traj_positions = viz_state.trajectory_positions.copy() if viz_state.trajectory_positions is not None else None
            traj_velocities = viz_state.trajectory_velocities.copy() if viz_state.trajectory_velocities is not None else None
            traj_times = viz_state.trajectory_times.copy() if viz_state.trajectory_times is not None else None
            total_time = viz_state.total_time
            is_animating = viz_state.is_animating
            animation_start_time = viz_state.animation_start_time

        # Handle robot animation along trajectory
        if is_animating and traj_positions is not None and animation_start_time is not None:
            elapsed = (time.time() - animation_start_time) * ANIMATION_SPEED
            if elapsed < total_time:
                # Interpolate position along trajectory
                t_normalized = elapsed / total_time
                idx = int(t_normalized * (len(traj_positions) - 1))
                idx = min(idx, len(traj_positions) - 1)

                # Set robot position
                pos = traj_positions[idx]
                data.qpos[base_x_addr] = pos[0]
                data.qpos[base_y_addr] = pos[1]
                if len(pos) > 2:
                    data.qpos[base_theta_addr] = pos[2]
            else:
                # Animation complete - stop at goal
                with viz_state.lock:
                    viz_state.is_animating = False
                print("Animation complete!")

        mujoco.mj_step(model, data)

        # Clear previous markers
        viewer.user_scn.ngeom = 0

        # Draw tree edges (thin gray lines) - sample for performance
        edge_sample_step = max(1, len(parents) // 500)
        for i in range(0, len(parents), edge_sample_step):
            parent_idx = parents[i]
            if parent_idx >= 0 and i < len(nodes) and parent_idx < len(nodes):
                node = nodes[i]
                parent = nodes[parent_idx]
                from_pos = np.array([parent[0], parent[1], 0.05])
                to_pos = np.array([node[0], node[1], 0.05])
                draw_line_segment(viewer, from_pos, to_pos, 0.005, [0.5, 0.5, 0.5, 0.3])

        # Draw tree nodes (small spheres) - sample for performance
        node_sample_step = max(1, len(nodes) // 300)
        for i in range(0, len(nodes), node_sample_step):
            node = nodes[i]
            pos_3d = np.array([node[0], node[1], 0.05])
            rgba = [0, 1, 0, 0.6] if i in goal_nodes else [0.3, 0.3, 1, 0.4]
            draw_sphere(viewer, pos_3d, 0.02, rgba)

        # Draw cubic trajectory (smooth continuous spline curve)
        if traj_positions is not None and len(traj_positions) > 1:
            # Draw trajectory as many small connected segments for smooth appearance
            # Use high resolution for truly continuous look
            num_segments = min(150, len(traj_positions) - 1)  # Many segments for smoothness
            traj_sample_step = max(1, (len(traj_positions) - 1) // num_segments)

            for i in range(0, len(traj_positions) - 1, traj_sample_step):
                j = min(i + traj_sample_step, len(traj_positions) - 1)
                from_pos = np.array([traj_positions[i][0], traj_positions[i][1], 0.12])
                to_pos = np.array([traj_positions[j][0], traj_positions[j][1], 0.12])

                # Beautiful gradient: cyan -> blue -> purple along path
                t = i / max(1, len(traj_positions) - 1)
                # Smooth color transition
                r = 0.2 * t
                g = 0.9 - 0.5 * t
                b = 1.0
                rgba = [r, g, b, 0.95]

                # Thin line for smooth continuous appearance
                draw_line_segment(viewer, from_pos, to_pos, 0.012, rgba)

            # Draw small spheres at regular intervals to show the spline curve points
            marker_step = max(1, len(traj_positions) // 20)
            for i in range(0, len(traj_positions), marker_step):
                pos = traj_positions[i]
                pos_3d = np.array([pos[0], pos[1], 0.13])
                t = i / max(1, len(traj_positions) - 1)
                rgba = [0.2 * t, 0.9 - 0.5 * t, 1.0, 0.8]
                draw_sphere(viewer, pos_3d, 0.018, rgba)

            # Draw velocity vectors along trajectory (if enabled)
            if SHOW_VELOCITY_VECTORS and traj_velocities is not None:
                vel_sample_step = max(1, len(traj_positions) // 15)
                for i in range(0, len(traj_positions), vel_sample_step):
                    pos = traj_positions[i]
                    vel = traj_velocities[i]
                    from_pos = np.array([pos[0], pos[1], 0.15])
                    vel_2d = np.array([vel[0], vel[1], 0])
                    vel_mag = np.linalg.norm(vel_2d)
                    if vel_mag > 0.1:
                        arrow_length = min(0.15, vel_mag * 0.1)
                        draw_arrow(viewer, from_pos, vel_2d, arrow_length, 0.008, [1, 1, 0, 0.8])

        # Draw waypoints (small orange spheres) - subtle so spline is prominent
        if best_path is not None and len(best_path) > 1:
            best_path_arr = np.array(best_path)
            for i, wp in enumerate(best_path_arr):
                pos_3d = np.array([wp[0], wp[1], 0.14])
                # Small markers for intermediate waypoints
                if i == 0 or i == len(best_path_arr) - 1:
                    continue  # Skip start/goal, they have their own markers
                draw_sphere(viewer, pos_3d, 0.025, [1.0, 0.6, 0.2, 0.7])

        # Draw start marker (green)
        draw_sphere(viewer, np.array([start[0], start[1], 0.2]), 0.1, [0, 1, 0, 1])

        # Draw goal marker (red star-like - multiple spheres)
        goal_pos = np.array([goal[0], goal[1], 0.2])
        draw_sphere(viewer, goal_pos, 0.1, [1, 0, 0, 1])
        # Add smaller spheres around for star effect
        for angle in np.linspace(0, 2*np.pi, 5, endpoint=False):
            offset = np.array([0.08 * np.cos(angle), 0.08 * np.sin(angle), 0])
            draw_sphere(viewer, goal_pos + offset, 0.04, [1, 0.5, 0, 1])

        # Draw current robot position marker during animation
        if is_animating:
            robot_pos = np.array([data.qpos[base_x_addr], data.qpos[base_y_addr], 0.25])
            draw_sphere(viewer, robot_pos, 0.08, [1, 1, 0, 0.9])  # Yellow for current position

        viewer.sync()

print("Viewer closed")