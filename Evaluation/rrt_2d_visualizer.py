"""
RRT 2D Tree Visualization with Obstacles
=========================================
Standalone script that generates 2D visualizations of RRT trees with:
- Scene obstacles extracted from MuJoCo model
- Bidirectional RRT trees (start tree in blue, goal tree in orange)
- Sampling ellipsoid visualization
- Final path highlighted in red
- Robot footprint visualization

Runs MuJoCo headless (no rendering window) - only produces matplotlib plots.

Usage:
    python rrt_2d_visualizer.py
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless operation
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Circle
import matplotlib.transforms as mtransforms
from typing import Optional, List, Tuple
import yaml

# Add project root to path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import mujoco

# Import the RRT planner from evaluation module
from Evaluation.rrt_evaluation import TimeBudgetedRRT


# ==============================================================================
# Obstacle Extraction
# ==============================================================================

def extract_obstacles_from_model(model) -> List[dict]:
    """
    Extract obstacle geometries from MuJoCo model for 2D visualization.

    Returns list of obstacle dicts with:
        - 'type': 'box', 'cylinder', or 'mesh'
        - 'pos': (x, y) position in world frame
        - 'size': depends on type (half-extents for box, radius for cylinder)
        - 'name': geom name
        - 'angle': rotation angle in radians (for boxes)
    """
    # Bodies/geoms to ignore (robot parts, floor, etc.)
    IGNORED_BODIES = {"world", "floor", "ground", "base_platform", "ground_plane",
                      "base", "base_link", "link_base", "chassis"}
    IGNORED_GEOMS = {"floor", "ground", "groundplane", "ground_plane"}

    # Find robot body IDs to exclude
    robot_body_ids = set()
    for name in ["base_link", "base", "chassis", "base_platform"]:
        try:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id >= 0:
                # Collect all descendant bodies
                for i in range(model.nbody):
                    parent = i
                    while parent >= 0:
                        if parent == body_id:
                            robot_body_ids.add(i)
                            break
                        parent = model.body_parentid[parent]
        except:
            continue

    obstacles = []

    # Create temporary data for forward kinematics
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    for i in range(model.ngeom):
        geom_name = model.geom(i).name or ""
        geom_name_lower = geom_name.lower()

        # Skip ignored geoms
        if geom_name_lower in IGNORED_GEOMS:
            continue

        # Skip robot geoms
        body_id = model.geom_bodyid[i]
        if body_id in robot_body_ids:
            continue

        body_name = (model.body(body_id).name or "").lower()
        if body_name in IGNORED_BODIES:
            continue

        # Skip stools (they don't block the robot at base level)
        if "stool" in body_name or "stool" in geom_name_lower:
            continue

        geom_type = model.geom_type[i]
        geom_size = model.geom_size[i]

        # Get world position from forward kinematics
        geom_xpos = data.geom_xpos[i]
        geom_xmat = data.geom_xmat[i].reshape(3, 3)

        # Extract 2D angle from rotation matrix (yaw)
        angle = np.arctan2(geom_xmat[1, 0], geom_xmat[0, 0])

        obs = {
            'name': geom_name,
            'body_name': body_name,
            'pos': (geom_xpos[0], geom_xpos[1]),
            'z': geom_xpos[2],
            'angle': angle,
        }

        # Box (type 6)
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            obs['type'] = 'box'
            obs['size'] = (geom_size[0], geom_size[1])  # half-extents in x, y
            obstacles.append(obs)

        # Cylinder (type 5)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            obs['type'] = 'cylinder'
            obs['size'] = geom_size[0]  # radius
            obstacles.append(obs)

        # Mesh (type 7) - approximate with bounding shapes
        elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[i]
            if mesh_id >= 0:
                # Use rough approximations for common meshes
                if "barrel" in geom_name_lower or "keg" in body_name:
                    obs['type'] = 'cylinder'
                    obs['size'] = 0.25
                elif "box" in geom_name_lower or "box" in body_name:
                    obs['type'] = 'box'
                    obs['size'] = (0.2, 0.15)
                elif "sign" in geom_name_lower or "sign" in body_name:
                    obs['type'] = 'box'
                    obs['size'] = (0.3, 0.1)
                else:
                    obs['type'] = 'cylinder'
                    obs['size'] = 0.2
                obstacles.append(obs)

    return obstacles


# ==============================================================================
# 2D Plotting Functions
# ==============================================================================

def plot_obstacles(ax, obstacles: List[dict]):
    """Plot obstacles on the axes."""
    for obs in obstacles:
        x, y = obs['pos']
        angle = obs['angle']

        if obs['type'] == 'box':
            w, h = obs['size']
            rect = Rectangle(
                (-w, -h),
                2*w, 2*h,
                fill=True,
                facecolor='#8B4513',
                edgecolor='#4a2800',
                linewidth=1.5,
                alpha=0.7,
                zorder=1
            )
            t = mtransforms.Affine2D().rotate(angle).translate(x, y) + ax.transData
            rect.set_transform(t)
            ax.add_patch(rect)

        elif obs['type'] == 'cylinder':
            r = obs['size']
            circle = Circle(
                (x, y), r,
                fill=True,
                facecolor='#CD853F',
                edgecolor='#8B4513',
                linewidth=1.5,
                alpha=0.7,
                zorder=1
            )
            ax.add_patch(circle)


def plot_ellipsoid(ax, start: np.ndarray, goal: np.ndarray, c_best: float):
    """Plot the informed sampling ellipsoid."""
    c_min = np.linalg.norm(goal[:2] - start[:2])
    center = (start[:2] + goal[:2]) / 2.0

    if c_best <= c_min:
        c_best = c_min * 1.01

    angle = np.arctan2(goal[1] - start[1], goal[0] - start[0])
    angle_deg = np.degrees(angle)

    a = c_best / 2.0
    c = c_min / 2.0
    b_sq = a * a - c * c
    b = np.sqrt(max(b_sq, 1e-6))

    ellipse = Ellipse(
        xy=center,
        width=2 * a,
        height=2 * b,
        angle=angle_deg,
        fill=True,
        facecolor='purple',
        alpha=0.08,
        edgecolor='purple',
        linewidth=2,
        linestyle='--',
        label=f'Sampling Ellipsoid',
        zorder=0
    )
    ax.add_patch(ellipse)


def plot_rrt_2d(
    planner,
    model,
    path: Optional[List[dict]] = None,
    title: str = "RRT 2D Visualization",
    save_path: str = "/tmp/rrt_2d.png",
    figsize: tuple = (12, 10),
    robot_radius: float = 0.35,
):
    """
    Generate 2D visualization of RRT tree with obstacles and path.

    Args:
        planner: TimeBudgetedRRT planner instance with tree data
        model: MuJoCo model for obstacle extraction
        path: Optional path (list of waypoint dicts with 'base' key)
        title: Plot title
        save_path: Where to save the figure
        figsize: Figure size
        robot_radius: Robot footprint radius

    Returns:
        fig, ax tuple
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Extract and plot obstacles
    obstacles = extract_obstacles_from_model(model)
    plot_obstacles(ax, obstacles)

    # Get tree data
    nodes_a = planner.nodes[:planner.node_count]
    parents_a = planner.parents[:planner.node_count]

    # Plot tree A edges (from start) - Blue
    for i in range(1, len(nodes_a)):
        parent_idx = parents_a[i]
        if parent_idx >= 0:
            ax.plot(
                [nodes_a[parent_idx, 0], nodes_a[i, 0]],
                [nodes_a[parent_idx, 1], nodes_a[i, 1]],
                color='#4169E1',
                alpha=0.3,
                linewidth=0.5,
                zorder=2
            )

    # Plot tree B edges (from goal) - Orange
    if hasattr(planner, '_nodes_b') and planner._node_count_b > 0:
        nodes_b = planner._nodes_b[:planner._node_count_b]
        parents_b = planner._parents_b[:planner._node_count_b]

        for i in range(1, len(nodes_b)):
            parent_idx = parents_b[i]
            if parent_idx >= 0:
                ax.plot(
                    [nodes_b[parent_idx, 0], nodes_b[i, 0]],
                    [nodes_b[parent_idx, 1], nodes_b[i, 1]],
                    color='#FF8C00',
                    alpha=0.3,
                    linewidth=0.5,
                    zorder=2
                )

    # Plot tree nodes (subsampled for performance)
    if len(nodes_a) > 0:
        step = max(1, len(nodes_a) // 500)
        ax.scatter(
            nodes_a[::step, 0], nodes_a[::step, 1],
            c='#4169E1', s=3, alpha=0.5, zorder=3,
            label=f'Start Tree ({planner.node_count} nodes)'
        )

    if hasattr(planner, '_nodes_b') and planner._node_count_b > 0:
        step = max(1, planner._node_count_b // 500)
        ax.scatter(
            nodes_b[::step, 0], nodes_b[::step, 1],
            c='#FF8C00', s=3, alpha=0.5, zorder=3,
            label=f'Goal Tree ({planner._node_count_b} nodes)'
        )

    # Plot sampling ellipsoid
    start_pos = nodes_a[0] if len(nodes_a) > 0 else None
    goal_pos = planner._nodes_b[0] if hasattr(planner, '_nodes_b') and planner._node_count_b > 0 else None

    if path and start_pos is not None and goal_pos is not None:
        states = [wp["base"] for wp in path]
        c_best = sum(np.linalg.norm(np.array(states[i+1][:2]) - np.array(states[i][:2]))
                    for i in range(len(states)-1))
        plot_ellipsoid(ax, start_pos, goal_pos, c_best)

    # Plot final path - RED
    if path:
        states = [wp["base"] for wp in path]
        x = [s[0] for s in states]
        y = [s[1] for s in states]
        yaw = [s[2] for s in states]

        ax.plot(x, y, 'r-', linewidth=3, label='Solution Path', zorder=10)

        # Robot footprints along path
        n_robots = min(12, len(x))
        step = max(1, len(x) // n_robots)
        for i in range(0, len(x), step):
            robot = Circle(
                (x[i], y[i]), robot_radius,
                fill=False, edgecolor='red',
                linewidth=1, alpha=0.4, linestyle='--', zorder=9
            )
            ax.add_patch(robot)

            # Yaw arrow
            dx = 0.2 * np.cos(yaw[i])
            dy = 0.2 * np.sin(yaw[i])
            ax.arrow(x[i], y[i], dx, dy,
                    head_width=0.06, head_length=0.03,
                    fc='darkred', ec='darkred', zorder=11)

    # Plot start and goal markers
    if start_pos is not None:
        ax.plot(start_pos[0], start_pos[1], 'go', markersize=16,
                markeredgecolor='black', markeredgewidth=2, label='Start', zorder=20)
        start_circle = Circle((start_pos[0], start_pos[1]), robot_radius,
                              fill=False, edgecolor='green', linewidth=2, zorder=19)
        ax.add_patch(start_circle)

    if goal_pos is not None:
        ax.plot(goal_pos[0], goal_pos[1], 'r^', markersize=16,
                markeredgecolor='black', markeredgewidth=2, label='Goal', zorder=20)
        goal_circle = Circle((goal_pos[0], goal_pos[1]), robot_radius,
                            fill=False, edgecolor='red', linewidth=2, zorder=19)
        ax.add_patch(goal_circle)

    # Styling
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f8f8')

    # Set axis limits with margin
    all_x = list(nodes_a[:, 0]) if len(nodes_a) > 0 else [0]
    all_y = list(nodes_a[:, 1]) if len(nodes_a) > 0 else [0]
    if path:
        all_x.extend([wp["base"][0] for wp in path])
        all_y.extend([wp["base"][1] for wp in path])
    for obs in obstacles:
        all_x.append(obs['pos'][0])
        all_y.append(obs['pos'][1])

    margin = 0.8
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    return save_path


# ==============================================================================
# Main Script
# ==============================================================================

def load_goals(config_path: str, scene_name: str) -> dict:
    """Load goal configurations from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    normalized_name = os.path.basename(scene_name)
    if normalized_name not in config["goals"]:
        raise ValueError(f"Scene '{normalized_name}' not found in goal configuration")

    return config["goals"][normalized_name]


def main():
    """Generate 2D RRT visualizations for all path combinations."""
    print("=" * 70)
    print("RRT 2D TREE VISUALIZER")
    print("=" * 70)

    # Configuration
    scene_name = "bartender_scene_v2.xml"
    model_path = os.path.join(_project_root, "scenes", scene_name)
    goal_config_path = os.path.join(_project_root, "config", "goals.yaml")
    output_dir = os.path.join(_project_root, "Evaluation", "rrt_2d_plots")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model (headless - no rendering)
    print(f"\nLoading MuJoCo model: {scene_name}")
    model = mujoco.MjModel.from_xml_path(model_path)

    # Load goal positions
    goals = load_goals(goal_config_path, scene_name)

    # Define path combinations to visualize
    path_configs = [
        ("serving_position1", "serving_position2", "Path 1: Position 1 to 2"),
        ("serving_position2", "serving_position3", "Path 2: Position 2 to 3"),
        ("serving_position1", "serving_position3", "Path 3: Position 1 to 3"),
    ]

    print(f"\nGenerating visualizations for {len(path_configs)} paths...")
    print("-" * 70)

    generated_files = []

    for start_name, goal_name, description in path_configs:
        print(f"\n{description}")
        print(f"  Start: {start_name}")
        print(f"  Goal:  {goal_name}")

        start_qpos = np.array(goals[start_name]["qpos"], dtype=float)
        goal_qpos = np.array(goals[goal_name]["qpos"], dtype=float)

        print(f"  Start pos: ({start_qpos[0]:.2f}, {start_qpos[1]:.2f})")
        print(f"  Goal pos:  ({goal_qpos[0]:.2f}, {goal_qpos[1]:.2f})")

        # Create planner and run
        planner = TimeBudgetedRRT(model, seed=42)
        path, cost, iters = planner.plan_with_time_budget(
            start_qpos[:3],
            goal_qpos[:3],
            time_budget=2.0,  # Give it enough time to find a good path
            start_qpos=start_qpos
        )

        if path is not None:
            print(f"  Result: SUCCESS - cost={cost:.3f}, iters={iters}")
            print(f"  Nodes: start_tree={planner.node_count}, goal_tree={planner._node_count_b}")
        else:
            print(f"  Result: FAILED after {iters} iterations")

        # Generate visualization
        safe_name = f"{start_name}_to_{goal_name}"
        save_path = os.path.join(output_dir, f"rrt_2d_{safe_name}.png")

        title = f"{description}\n"
        if path is not None:
            title += f"Cost: {cost:.3f}m | Nodes: {planner.node_count + planner._node_count_b}"
        else:
            title += "No path found"

        plot_rrt_2d(
            planner,
            model,
            path=path,
            title=title,
            save_path=save_path,
        )

        generated_files.append(save_path)
        print(f"  Saved: {save_path}")

    # Summary
    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)
    print(f"\nGenerated {len(generated_files)} visualization files:")
    for f in generated_files:
        print(f"  - {f}")
    print()


if __name__ == "__main__":
    main()
