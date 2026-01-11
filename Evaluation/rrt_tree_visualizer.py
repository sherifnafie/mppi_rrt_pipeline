"""
RRT Tree Visualization Module
Plots the bidirectional RRT trees and informed sampling ellipsoid.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from typing import Optional, List


def plot_rrt_trees(
    planner,
    path: Optional[List[dict]] = None,
    title: str = "RRT Tree Visualization",
    save_path: str = "/tmp/rrt_trees.png",
    show: bool = True
):
    """
    Plot the RRT trees with path and ellipsoid.

    Args:
        planner: InformedRRTStar planner instance with tree data
        path: Optional path (list of waypoint dicts with 'base' key)
        title: Plot title
        save_path: Where to save the figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Extract tree A (from start) - BLUE
    nodes_a = planner.nodes[:planner.node_count]
    parents_a = planner.parents[:planner.node_count]

    # Extract tree B (from goal) - RED
    nodes_b = planner._nodes_b[:planner._node_count_b]
    parents_b = planner._parents_b[:planner._node_count_b]

    # Plot tree A edges (start tree) in blue
    for i in range(1, len(nodes_a)):  # Skip root (no parent)
        parent_idx = parents_a[i]
        if parent_idx >= 0:
            ax.plot(
                [nodes_a[parent_idx, 0], nodes_a[i, 0]],
                [nodes_a[parent_idx, 1], nodes_a[i, 1]],
                'b-', alpha=0.3, linewidth=0.5
            )

    # Plot tree B edges (goal tree) in red
    for i in range(1, len(nodes_b)):  # Skip root (no parent)
        parent_idx = parents_b[i]
        if parent_idx >= 0:
            ax.plot(
                [nodes_b[parent_idx, 0], nodes_b[i, 0]],
                [nodes_b[parent_idx, 1], nodes_b[i, 1]],
                'r-', alpha=0.3, linewidth=0.5
            )

    # Plot tree nodes
    if len(nodes_a) > 0:
        ax.scatter(nodes_a[:, 0], nodes_a[:, 1], c='blue', s=3, alpha=0.5, label=f'Start Tree ({len(nodes_a)} nodes)')
    if len(nodes_b) > 0:
        ax.scatter(nodes_b[:, 0], nodes_b[:, 1], c='red', s=3, alpha=0.5, label=f'Goal Tree ({len(nodes_b)} nodes)')

    # Plot ellipsoid based on actual path cost
    if planner.ellipsoid_center is not None and planner.ellipsoid_c_min > 0:
        _plot_ellipsoid(ax, planner, path=path)

    # Plot final path if available
    if path:
        states = [wp["base"] for wp in path]
        x = [s[0] for s in states]
        y = [s[1] for s in states]
        yaw = [s[2] for s in states]
        ax.plot(x, y, 'g-', linewidth=2.5, label=f'Path ({len(path)} pts)', zorder=10)

        # Draw yaw arrows on path
        '''for i in range(0, len(x), max(1, len(x) // 15)):
            dx = 0.15 * np.cos(yaw[i])
            dy = 0.15 * np.sin(yaw[i])
            ax.arrow(x[i], y[i], dx, dy, head_width=0.04, head_length=0.02,
                    fc='orange', ec='orange', zorder=11)'''

    # Plot start and goal markers
    if len(nodes_a) > 0:
        ax.plot(nodes_a[0, 0], nodes_a[0, 1], 'go', markersize=15,
                markeredgecolor='black', markeredgewidth=2, label='Start', zorder=15)
    if len(nodes_b) > 0:
        ax.plot(nodes_b[0, 0], nodes_b[0, 1], 'r^', markersize=15,
                markeredgecolor='black', markeredgewidth=2, label='Goal', zorder=15)

    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)

    print(f"\n{'='*60}")
    print(f"RRT TREE VISUALIZATION")
    print(f"{'='*60}")
    print(f"Saved to: {save_path}")
    print(f"Start tree (blue): {planner.node_count} nodes")
    print(f"Goal tree (red): {planner._node_count_b} nodes")
    if planner.ellipsoid_c_min > 0:
        print(f"Ellipsoid c_min (straight-line dist): {planner.ellipsoid_c_min:.3f}")
    if planner.ellipsoid_c_best < np.inf:
        print(f"Ellipsoid c_best (final path cost): {planner.ellipsoid_c_best:.3f}")
    print(f"{'='*60}\n")

    if show:
        plt.show(block=True)

    return fig, ax


def _plot_ellipsoid(ax, planner, path: Optional[List[dict]] = None):
    """
    Plot the informed sampling ellipsoid based on the actual path cost.

    The ellipse semi-axes are:
      a = c_best / 2 (semi-major)
      b = sqrt(a^2 - (c_min/2)^2) (semi-minor)

    Args:
        ax: Matplotlib axes
        planner: RRT planner with ellipsoid parameters
        path: Optional path to compute actual c_best from
    """
    center = planner.ellipsoid_center
    c_min = planner.ellipsoid_c_min
    angle_deg = np.degrees(planner.ellipsoid_angle)

    # Compute c_best from actual path if provided
    if path:
        states = [wp["base"] for wp in path]
        c_best = sum(np.linalg.norm(np.array(states[i+1][:2]) - np.array(states[i][:2]))
                    for i in range(len(states)-1))
    elif planner.ellipsoid_c_best < np.inf:
        c_best = planner.ellipsoid_c_best
    else:
        # Fallback: use 1.5 * c_min as representative
        c_best = 1.5 * c_min if c_min > 0 else 2.0

    # Ensure c_best > c_min for valid ellipsoid
    if c_best <= c_min:
        c_best = c_min * 1.01  # Minimal margin

    # Compute ellipse dimensions
    a = c_best / 2.0  # Semi-major axis
    c = c_min / 2.0   # Half the straight-line distance
    b_sq = a * a - c * c
    b = np.sqrt(max(b_sq, 1e-6))  # Semi-minor axis

    # Create ellipse patch
    ellipse = Ellipse(
        xy=center,
        width=2 * a,  # Full major axis
        height=2 * b,  # Full minor axis
        angle=angle_deg,
        fill=False,
        edgecolor='purple',
        linewidth=2,
        linestyle='--',
        alpha=0.8,
        label=f'Ellipsoid (path={c_best:.2f}, direct={c_min:.2f})'
    )
    ax.add_patch(ellipse)


def plot_rrt_full_analysis(
    planner,
    path: Optional[List[dict]] = None,
    title: str = "RRT Analysis",
    save_path: str = "/tmp/rrt_full_analysis.png",
    show: bool = True
):
    """
    Full 4-panel analysis: trees, XY path, yaw profile, and rotation comparison.

    Args:
        planner: InformedRRTStar planner instance
        path: Path (list of waypoint dicts)
        title: Overall title
        save_path: Where to save
        show: Whether to display
    """
    fig = plt.figure(figsize=(16, 12))

    # Panel 1: Tree visualization (top-left, larger)
    ax1 = fig.add_subplot(2, 2, 1)
    _plot_trees_on_axis(ax1, planner, path)
    ax1.set_title("RRT Trees (Blue=Start, Red=Goal)")

    # Panel 2: XY path detail (top-right)
    ax2 = fig.add_subplot(2, 2, 2)
    if path:
        _plot_path_detail(ax2, path)
    ax2.set_title("Path Detail with Yaw Arrows")

    # Panel 3: Yaw profile (bottom-left)
    ax3 = fig.add_subplot(2, 2, 3)
    if path:
        _plot_yaw_profile(ax3, path)
    ax3.set_title("Yaw Profile Along Path")

    # Panel 4: Statistics (bottom-right)
    ax4 = fig.add_subplot(2, 2, 4)
    _plot_statistics(ax4, planner, path)
    ax4.set_title("Planning Statistics")

    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)

    print(f"Full RRT analysis saved to: {save_path}")

    if show:
        plt.show(block=True)

    return fig


def _plot_trees_on_axis(ax, planner, path):
    """Helper to plot trees on a given axis."""
    nodes_a = planner.nodes[:planner.node_count]
    parents_a = planner.parents[:planner.node_count]
    nodes_b = planner._nodes_b[:planner._node_count_b]
    parents_b = planner._parents_b[:planner._node_count_b]

    # Tree A edges
    for i in range(1, len(nodes_a)):
        parent_idx = parents_a[i]
        if parent_idx >= 0:
            ax.plot([nodes_a[parent_idx, 0], nodes_a[i, 0]],
                   [nodes_a[parent_idx, 1], nodes_a[i, 1]],
                   'b-', alpha=0.3, linewidth=0.5)

    # Tree B edges
    for i in range(1, len(nodes_b)):
        parent_idx = parents_b[i]
        if parent_idx >= 0:
            ax.plot([nodes_b[parent_idx, 0], nodes_b[i, 0]],
                   [nodes_b[parent_idx, 1], nodes_b[i, 1]],
                   'r-', alpha=0.3, linewidth=0.5)

    # Nodes
    if len(nodes_a) > 0:
        ax.scatter(nodes_a[:, 0], nodes_a[:, 1], c='blue', s=2, alpha=0.5)
    if len(nodes_b) > 0:
        ax.scatter(nodes_b[:, 0], nodes_b[:, 1], c='red', s=2, alpha=0.5)

    # Ellipsoid based on actual path cost
    if planner.ellipsoid_center is not None and planner.ellipsoid_c_min > 0:
        _plot_ellipsoid(ax, planner, path=path)

    # Path
    if path:
        states = [wp["base"] for wp in path]
        x = [s[0] for s in states]
        y = [s[1] for s in states]
        ax.plot(x, y, 'g-', linewidth=2, zorder=10)

    # Start/Goal
    if len(nodes_a) > 0:
        ax.plot(nodes_a[0, 0], nodes_a[0, 1], 'go', markersize=12,
                markeredgecolor='black', zorder=15)
    if len(nodes_b) > 0:
        ax.plot(nodes_b[0, 0], nodes_b[0, 1], 'r^', markersize=12,
                markeredgecolor='black', zorder=15)

    ax.axis('equal')
    ax.grid(True, alpha=0.3)


def _plot_path_detail(ax, path):
    """Plot path with yaw arrows."""
    states = [wp["base"] for wp in path]
    x = [s[0] for s in states]
    y = [s[1] for s in states]
    yaw = [s[2] for s in states]

    ax.plot(x, y, 'b.-', markersize=4, linewidth=1)
    ax.plot(x[0], y[0], 'go', markersize=12, label='Start')
    ax.plot(x[-1], y[-1], 'ro', markersize=12, label='Goal')

    for i in range(0, len(x), max(1, len(x) // 20)):
        dx = 0.15 * np.cos(yaw[i])
        dy = 0.15 * np.sin(yaw[i])
        ax.arrow(x[i], y[i], dx, dy, head_width=0.04, head_length=0.02,
                fc='orange', ec='orange')

    ax.legend()
    ax.axis('equal')
    ax.grid(True, alpha=0.3)


def _plot_yaw_profile(ax, path):
    """Plot yaw profile over waypoints."""
    states = [wp["base"] for wp in path]
    yaw_deg = [np.degrees(s[2]) for s in states]
    yaw_wrapped = [np.degrees(np.arctan2(np.sin(s[2]), np.cos(s[2]))) for s in states]

    ax.plot(range(len(yaw_deg)), yaw_deg, 'g-', linewidth=2, label='Unwrapped')
    ax.plot(range(len(yaw_wrapped)), yaw_wrapped, 'b--', linewidth=1, alpha=0.7, label='Wrapped')
    ax.axhline(y=180, color='r', linestyle=':', alpha=0.5)
    ax.axhline(y=-180, color='r', linestyle=':', alpha=0.5)
    ax.set_xlabel('Waypoint Index')
    ax.set_ylabel('Yaw (degrees)')
    ax.legend()
    ax.grid(True, alpha=0.3)


def _plot_statistics(ax, planner, path):
    """Plot statistics as text."""
    ax.axis('off')

    stats = []
    #stats.append(f"Start Tree Nodes: {planner.node_count}")
    stats.append(f"Start Tree Nodes: serving position 1")
    #stats.append(f"Goal Tree Nodes: {planner._node_count_b}")
    stats.append(f"Goal Tree Nodes: serving position 2")
    stats.append(f"Total Nodes: {planner.node_count + planner._node_count_b}")
    stats.append("")
    stats.append(f"Connected: {'Yes' if planner._connected else 'No'}")
    if planner._connected:
        stats.append(f"Connection A idx: {planner._connection_idx_a}")
        stats.append(f"Connection B idx: {planner._connection_idx_b}")
    stats.append("")
    stats.append(f"c_min (straight-line): {planner.ellipsoid_c_min:.3f}")
    if planner.ellipsoid_c_best < np.inf:
        stats.append(f"c_best (path cost): {planner.ellipsoid_c_best:.3f}")
        stats.append(f"Path efficiency: {planner.ellipsoid_c_min/planner.ellipsoid_c_best*100:.1f}%")

    if path:
        stats.append("")
        stats.append(f"Path waypoints: {len(path)}")
        states = [wp["base"] for wp in path]
        total_dist = sum(np.linalg.norm(np.array(states[i+1][:2]) - np.array(states[i][:2]))
                        for i in range(len(states)-1))
        stats.append(f"Path length: {total_dist:.3f} m")

    text = "\n".join(stats)
    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
