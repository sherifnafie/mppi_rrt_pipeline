"""
RRT 2D Tree Visualization with Obstacles
=========================================
Standalone script that generates 2D visualizations of RRT trees with:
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
from matplotlib.patches import Ellipse, Circle
from typing import Optional, List
import yaml

# Add project root to path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import mujoco

# Import the RRT planner
from planners.controllers.rrt.informed_rrt_star import InformedRRTStar


# ==============================================================================
# 2D Plotting Functions
# ==============================================================================


def plot_ellipsoid(ax, center: np.ndarray, c_min: float, c_best: float, angle_rad: float,
                   color: str = 'purple', alpha: float = 0.08, label: str = 'Sampling Ellipsoid'):
    """Plot the informed sampling ellipsoid from planner parameters."""
    if not np.isfinite(c_best) or c_best <= c_min:
        return

    angle_deg = np.degrees(angle_rad)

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
        facecolor=color,
        alpha=alpha,
        edgecolor=color,
        linewidth=2,
        linestyle='--',
        label=label,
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
    show_informed_only: bool = False,
):
    """
    Generate 2D visualization of RRT tree with path.

    Args:
        planner: InformedRRTStar planner instance with tree data
        model: MuJoCo model (unused in plotting; kept for API compatibility)
        path: Optional path (list of waypoint dicts with 'base' key)
        title: Plot title
        save_path: Where to save the figure
        figsize: Figure size
        robot_radius: Robot footprint radius
        show_informed_only: If True, plot only nodes added after informed phase starts

    Returns:
        fig, ax tuple
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Get tree data
    nodes_a = planner.nodes[:planner.node_count]
    parents_a = planner.parents[:planner.node_count]
    informed_start_idx = getattr(planner, "_informed_start_idx", None)
    use_informed_only = (
        show_informed_only and
        informed_start_idx is not None and
        np.isfinite(getattr(planner, "ellipsoid_c_best", np.inf))
    )

    # Plot tree A edges (from start) - Blue
    edge_start = informed_start_idx if use_informed_only else 1
    for i in range(edge_start, len(nodes_a)):
        parent_idx = parents_a[i]
        if parent_idx >= 0 and (not use_informed_only or parent_idx >= informed_start_idx):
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
    nodes_a_plot = nodes_a[informed_start_idx:] if use_informed_only else nodes_a
    if len(nodes_a_plot) > 0:
        step = max(1, len(nodes_a_plot) // 500)
        ax.scatter(
            nodes_a_plot[::step, 0], nodes_a_plot[::step, 1],
            c='#4169E1', s=3, alpha=0.5, zorder=3,
            label=f'Start Tree ({len(nodes_a_plot)} nodes)'
        )

    if hasattr(planner, '_nodes_b') and planner._node_count_b > 0:
        step = max(1, planner._node_count_b // 500)
        ax.scatter(
            nodes_b[::step, 0], nodes_b[::step, 1],
            c='#FF8C00', s=3, alpha=0.5, zorder=3,
            label=f'Goal Tree ({planner._node_count_b} nodes)'
        )

    # Plot sampling ellipsoid using planner parameters
    start_pos = nodes_a[0] if len(nodes_a) > 0 else None
    goal_pos = planner._nodes_b[0] if hasattr(planner, '_nodes_b') and planner._node_count_b > 0 else None

    c_min_xy = getattr(planner, "ellipsoid_c_min_xy", np.inf)
    c_best_initial_xy = getattr(planner, "ellipsoid_c_best_initial_xy", np.inf)
    c_best_final = getattr(planner, "ellipsoid_c_best", np.inf)

    if planner.ellipsoid_center is not None and np.isfinite(c_min_xy):
        if np.isfinite(c_best_initial_xy):
            plot_ellipsoid(
                ax,
                planner.ellipsoid_center,
                c_min_xy,
                c_best_initial_xy,
                planner.ellipsoid_angle,
                color='purple',
                alpha=0.08,
                label='Initial Informed Ellipsoid'
            )
        if np.isfinite(c_best_final):
            plot_ellipsoid(
                ax,
                planner.ellipsoid_center,
                c_min_xy,
                c_best_final,
                planner.ellipsoid_angle,
                color='indigo',
                alpha=0.06,
                label='Final Informed Ellipsoid'
            )

    # Plot final path - RED
    if path:
        states = [wp["base"] for wp in path]
        x = [s[0] for s in states]
        y = [s[1] for s in states]
        yaw = [s[2] for s in states]

        ax.plot(x, y, 'r-', linewidth=3, label='Solution Path', zorder=10)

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
    nodes_a_limits = nodes_a_plot if len(nodes_a_plot) > 0 else nodes_a
    all_x = list(nodes_a_limits[:, 0]) if len(nodes_a_limits) > 0 else [0]
    all_y = list(nodes_a_limits[:, 1]) if len(nodes_a_limits) > 0 else [0]
    if path:
        all_x.extend([wp["base"][0] for wp in path])
        all_y.extend([wp["base"][1] for wp in path])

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
        planner = InformedRRTStar(model, seed=42)
        path = planner.plan(
            start_qpos[:3],
            goal_qpos[:3],
            start_qpos=start_qpos,
            goal_qpos=goal_qpos,
        )

        cost = planner._get_best_cost()
        success = np.isfinite(cost)
        if success:
            print(f"  Result: SUCCESS - cost={cost:.3f}")
            print(f"  Nodes: start_tree={planner.node_count}, goal_tree={planner._node_count_b}")
        else:
            print("  Result: FAILED")

        # Generate visualization
        safe_name = f"{start_name}_to_{goal_name}"
        save_path = os.path.join(output_dir, f"rrt_2d_{safe_name}.png")

        title = f"{description}\n"
        if success:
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
