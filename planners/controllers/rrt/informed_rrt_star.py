"""
Bidirectional Informed RRT* - Fast path finding with path optimization

Algorithm:
1. Phase 1 (Bidirectional RRT): Grow two trees until connected
   - Both trees use RRT* (best-parent selection + rewiring)
   - No best-parent selection, no near-set computation
   - Fast exploration to find initial connection

2. Phase 2 (Informed RRT* Optimization): After connection, optimize path
   - Continue best-parent selection and rewiring (tree A) with informed sampling
   - Use uniform sampling to improve path cost
   - Early termination when improvement stalls

This two-phase approach ensures:
- Fast initial path finding (plain RRT is cheaper per node)
- Meaningful optimization (RRT* operates on complete path cost)

Performance features:
- KD-tree for O(log n) nearest neighbor queries
- Children lookup table for O(1) subtree updates
- Early termination when path improvement stalls
- Path smoothing via shortcutting
"""
import math
import mujoco
import numpy as np
import logging
from typing import Optional, Callable, List
from scipy.spatial import KDTree

# ============== RRT DEBUG CONFIGURATION ==============
# Set to True to enable path debug plots (saves to /tmp/rrt_path_debug.png)
DEBUG_PLOT_ENABLED = False
# =====================================================

# Import tree visualization from Evaluation module
import os
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import sys
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
from Evaluation.rrt_tree_visualizer import plot_rrt_trees, plot_rrt_full_analysis


def plot_rrt_path(path: List[dict], title: str = "RRT Path"):
    """
    Plot the RRT path in matplotlib (x, y positions and yaw angles).
    Call this to debug path planning issues.
    """
    import matplotlib.pyplot as plt

    if not path:
        print("Empty path, nothing to plot")
        return

    # Extract base states
    states = [wp["base"] for wp in path]
    x = [s[0] for s in states]
    y = [s[1] for s in states]
    yaw = [s[2] for s in states]  # May be unwrapped (continuous)
    yaw_deg = [np.degrees(s[2]) for s in states]
    yaw_wrapped = [np.degrees(np.arctan2(np.sin(s[2]), np.cos(s[2]))) for s in states]

    _, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot XY path
    ax1 = axes[0]
    ax1.plot(x, y, 'b.-', markersize=4, linewidth=1)
    ax1.plot(x[0], y[0], 'go', markersize=15, label='Start')
    ax1.plot(x[-1], y[-1], 'ro', markersize=15, label='Goal')
    # Draw yaw arrows (every 10th point to avoid clutter)
    for i in range(0, len(x), max(1, len(x) // 20)):
        dx = 0.15 * np.cos(yaw[i])
        dy = 0.15 * np.sin(yaw[i])
        ax1.arrow(x[i], y[i], dx, dy, head_width=0.04, head_length=0.02, fc='orange', ec='orange')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_title(f'{title} - XY Path ({len(path)} pts)')
    ax1.legend()
    ax1.axis('equal')
    ax1.grid(True)

    # Plot yaw over waypoints - both unwrapped and wrapped
    ax2 = axes[1]
    ax2.plot(range(len(yaw_deg)), yaw_deg, 'g-', linewidth=2, label='Unwrapped (continuous)')
    ax2.plot(range(len(yaw_wrapped)), yaw_wrapped, 'b--', linewidth=1, alpha=0.7, label='Wrapped [-180,180]')
    ax2.axhline(y=180, color='r', linestyle=':', alpha=0.5)
    ax2.axhline(y=-180, color='r', linestyle=':', alpha=0.5)
    ax2.set_xlabel('Waypoint Index')
    ax2.set_ylabel('Yaw (degrees)')
    ax2.set_title(f'{title} - Yaw Profile')
    ax2.legend()
    ax2.grid(True)

    # Plot total rotation
    ax3 = axes[2]
    total_rotation = yaw_deg[-1] - yaw_deg[0]
    shortest_rotation = np.degrees(np.arctan2(np.sin(yaw[-1] - yaw[0]), np.cos(yaw[-1] - yaw[0])))
    ax3.bar(['Planned\nRotation', 'Shortest\nPossible'], [total_rotation, shortest_rotation],
            color=['green' if abs(total_rotation - shortest_rotation) < 10 else 'red', 'blue'])
    ax3.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax3.set_ylabel('Rotation (degrees)')
    ax3.set_title(f'Total Rotation: {total_rotation:.1f}° (shortest: {shortest_rotation:.1f}°)')
    ax3.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig('/tmp/rrt_path_debug.png', dpi=150)
    print(f"\n{'='*60}")
    print(f"RRT PATH DEBUG: {title}")
    print(f"{'='*60}")
    print(f"Path saved to: /tmp/rrt_path_debug.png")
    print(f"Waypoints: {len(path)}")
    print(f"\nStart: x={x[0]:.3f}, y={y[0]:.3f}, yaw={yaw_deg[0]:.1f}° (wrapped: {yaw_wrapped[0]:.1f}°)")
    print(f"Goal:  x={x[-1]:.3f}, y={y[-1]:.3f}, yaw={yaw_deg[-1]:.1f}° (wrapped: {yaw_wrapped[-1]:.1f}°)")
    print(f"\nTotal rotation: {total_rotation:.1f}°")
    print(f"Shortest possible: {shortest_rotation:.1f}°")
    is_optimal = abs(total_rotation - shortest_rotation) < 10
    print(f"Status: {'✓ OPTIMAL' if is_optimal else '✗ SUBOPTIMAL - check yaw interpolation!'}")
    print(f"{'='*60}\n")
    plt.show(block=True)

logger = logging.getLogger("BiRRT")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(h)

IGNORED_COLLISION_BODIES = {"world", "floor", "ground", "base_platform", "ground_plane", "base", "base_link", "link_base"}
IGNORED_COLLISION_GEOMS = {"floor", "ground", "groundplane", "ground_plane"}


class InformedRRTStar:
    """
    Bidirectional Informed RRT* planner for mobile base navigation.
    Uses MuJoCo for collision detection and KD-tree for efficient nearest neighbor queries.
    """

    def __init__(
        self,
        model,
        step_size: float = 0.20,
        max_iterations: int = 1000,
        goal_tolerance: float = 0.2,
        max_nodes: int = 35000,
        seed: Optional[int] = None,
        callback: Optional[Callable] = None,
    ):
        """
        Initialize the Bidirectional RRT* planner with uniform sampling.

        Args:
            model: MuJoCo model
            step_size: Maximum extension distance per iteration
            max_iterations: Maximum planning iterations
            goal_tolerance: Distance threshold to consider connection between trees
            max_nodes: Maximum number of tree nodes (per tree)
            seed: Random seed for reproducibility
            callback: Optional visualization callback(planner) called each iteration
        """
        self.model = model
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_tolerance = goal_tolerance
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)
        self.callback = callback

        # RRT* parameters
        self.gamma_rrt_star = 15.0
        self.min_rrt_star_nodes = 5000
        self._yaw_weight = 0.3

        # Early termination parameters
        self._stall_threshold = 10000  # terminate if no min_improvement in these many iterations
        self._min_improvement = 0.005  # 0.5% improvement threshold

        # MuJoCo collision detection setup
        self._base_body_id = self._find_base_body_id()
        self._robot_body_ids = self._collect_robot_body_ids(self._base_body_id)
        self._collision_data = mujoco.MjData(self.model)
        self._qpos_template = np.zeros(self.model.nq)
        self.tucked_arm_pose = self._load_tucked_pose_from_model()

        # Primary tree storage (from start)
        self.nodes = np.zeros((self.max_nodes, 3))
        self.costs = np.full(self.max_nodes, np.inf)
        self.parents = np.full(self.max_nodes, -1, dtype=int)
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 0
        self.goal_nodes = []

        # Secondary tree storage (from goal) - for bidirectional
        self._nodes_b = np.zeros((self.max_nodes, 3))
        self._costs_b = np.full(self.max_nodes, np.inf)
        self._parents_b = np.full(self.max_nodes, -1, dtype=int)
        self._children_b = [[] for _ in range(self.max_nodes)]
        self._node_count_b = 0

        # Connection tracking
        self._connected = False
        self._connection_idx_a = -1  # Index in tree A
        self._connection_idx_b = -1  # Index in tree B
        self._best_path_cost = np.inf
        self._connection_edge_cost = np.inf  # Cost of edge between connection nodes
        self._informed_start_idx = None

        # Ellipsoid parameters for visualization (updated during planning)
        self.ellipsoid_center = None
        self.ellipsoid_c_best = np.inf
        self.ellipsoid_c_best_initial = np.inf
        self.ellipsoid_c_min = 0.0
        self.ellipsoid_c_min_xy = np.inf
        self.ellipsoid_c_best_initial_xy = np.inf
        self.ellipsoid_angle = 0.0  # Rotation angle in XY plane

        # KD-trees
        self._kdtree_a = None
        self._kdtree_b = None
        self._kdtree_size_a = 0
        self._kdtree_size_b = 0
        self._kdtree_rebuild_interval = 50

    def plan(self, start_base, goal_base, start_qpos=None, goal_qpos=None, callback=None):
        """
        Plan a path from start to goal using bidirectional RRT then informed optimization.
        """
        if callback:
            self.callback = callback

        start = self._sanitize_state(start_base)
        goal = self._sanitize_state(goal_base)
        self._set_qpos_template(start_qpos)

        logger.info(f"Starting Bidirectional Informed RRT* planning...")
        logger.info(f"  Start: {start}")
        logger.info(f"  Goal: {goal}")
        logger.info(f"  Max iterations: {self.max_iterations}, Max nodes: {self.max_nodes}")

        # Check for direct path first - skip RRT if straight line is collision-free
        if self._collision_free(start, goal):
            logger.info("Direct path is collision-free - using densified straight line path")
            # Densify with proper yaw interpolation (shortest path)
            dense = self._densify_two_points(start, goal, spacing=0.005)
            result = [{"base": s} for s in dense]
            if DEBUG_PLOT_ENABLED:
                plot_rrt_path(result, title="DIRECT: from start to goal")
            return result
        else:
            # Debug: find where collision occurs
            dist = np.linalg.norm(start[:2] - goal[:2])
            steps = max(2, int(dist / 0.05))
            for i in range(steps + 1):
                t = i / steps
                state = start + t * (goal - start)
                state[2] = self._wrap(start[2] + t * self._wrap(goal[2] - start[2]))
                if not self._state_ok(state, debug=True):
                    logger.info(f"Direct path blocked at t={t:.2f}, state={state}")
                    break

        # Reset both trees
        self._reset_trees(start, goal)

        c_min = self._distance(start, goal)
        prev_best_cost = np.inf
        stall_iterations = 0

        # Initialize ellipsoid parameters for visualization
        self.ellipsoid_center = (start[:2] + goal[:2]) / 2.0
        self.ellipsoid_c_min = c_min
        self.ellipsoid_c_min_xy = np.linalg.norm(goal[:2] - start[:2])
        self.ellipsoid_c_best = np.inf
        self.ellipsoid_c_best_initial = np.inf
        self.ellipsoid_c_best_initial_xy = np.inf
        dir_xy = goal[:2] - start[:2]
        self.ellipsoid_angle = np.arctan2(dir_xy[1], dir_xy[0]) if np.linalg.norm(dir_xy) > 1e-6 else 0.0

        for i in range(self.max_iterations):
            total_nodes = self.node_count + self._node_count_b
            if total_nodes >= self.max_nodes * 2 - 100:
                logger.info(f"Reached max nodes ({total_nodes})")
                break

            # Phase 1: Bidirectional growth until connected
            # Phase 2: After connection, informed optimization on primary tree
            if not self._connected:
                # Adaptive bidirectional - help struggling tree
                tree_b_struggling = self.node_count > self._node_count_b * 3

                if tree_b_struggling and i % 3 != 0:
                    # Tree B is stuck - give it more attempts with varied sampling
                    self._grow_tree_b(start, goal)
                elif i % 2 == 0:
                    self._grow_tree_a(start, goal)
                else:
                    self._grow_tree_b(start, goal)

                # Try to connect trees more aggressively
                if self.node_count > 0 and self._node_count_b > 0:
                    self._try_connect_trees()
                    # Extra connection attempts when trees have enough nodes
                    if self.node_count > 50 and self._node_count_b > 3:
                        self._try_connect_trees()

                if self._connected:
                    self._best_path_cost = self._compute_connected_path_cost()
                    logger.info(f"Iteration {i+1}: Trees connected! Initial path cost={self._best_path_cost:.3f}")
            else:
                # Informed phase - optimize using ellipsoid sampling
                c_best = self._get_best_cost()

                # Update ellipsoid for visualization (full cost, includes yaw)
                self.ellipsoid_c_best = c_best
                if np.isfinite(c_best) and not np.isfinite(self.ellipsoid_c_best_initial):
                    self.ellipsoid_c_best_initial = c_best
                if np.isfinite(c_best) and not np.isfinite(self.ellipsoid_c_best_initial_xy):
                    self.ellipsoid_c_best_initial_xy = self._get_best_cost_xy()

                # Track convergence
                if np.isfinite(c_best):
                    if prev_best_cost - c_best > self._min_improvement * prev_best_cost:
                        stall_iterations = 0
                        prev_best_cost = c_best
                    else:
                        stall_iterations += 1

                    if stall_iterations >= self._stall_threshold:
                        gap = (c_best - c_min) / c_min * 100 if c_min > 0 else 0
                        logger.info(f"Early termination: No improvement for {self._stall_threshold} iterations. "
                                   f"Cost={c_best:.3f}, Gap={gap:.1f}%")
                        break

                # Informed sampling in ellipsoid
                self._grow_tree_informed(start, goal, c_best, c_min)

            # Progress logging
            if (i + 1) % 500 == 0:
                c_best = self._get_best_cost()
                status = "CONNECTED" if self._connected else "searching"
                gap_str = f", gap={((c_best - c_min) / c_min * 100):.1f}%" if np.isfinite(c_best) and c_min > 0 else ""
                logger.info(f"Iteration {i+1}/{self.max_iterations}: {self.node_count}+{self._node_count_b} nodes, "
                           f"status={status}, cost={c_best:.3f}{gap_str}")

            # Visualization callback (more frequent during informed phase to see ellipsoid shrink)
            callback_interval = 10 if self._connected else 25
            if self.callback is not None and i % callback_interval == 0:
                self.callback(self)

        logger.info(f"Planning complete: {self.node_count}+{self._node_count_b} nodes, connected={self._connected}")

        # Extract and smooth path
        path = self._extract_best_path(goal)
        smoothed = self._smooth_path(path)

        logger.info(f"Path: {len(path)} waypoints -> {len(smoothed)} after smoothing")

        # Densify path using linear interpolation between waypoints
        dense = self._densify_path_linear(smoothed, spacing=0.005)

        logger.info(f"Path: {len(smoothed)} waypoints -> {len(dense)} after linear densification")

        result = [{"base": s} for s in dense]

        # Debug: plot the RRT path
        if DEBUG_PLOT_ENABLED:
            plot_rrt_path(result, title="RRT: from start to goal")

        # Plot tree visualization with ellipsoid (blue=start tree, red=goal tree)
        if DEBUG_PLOT_ENABLED:
            plot_rrt_trees(self, path=result,
                          title="RRT Trees: from start to goal",
                          save_path="/tmp/rrt_trees.png")

        return result

    def _reset_trees(self, start, goal):
        """Reset both trees to initial state."""
        # Tree A (from start)
        self.nodes[0] = start
        self.costs[0] = 0.0
        self.parents[0] = -1
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 1
        self.goal_nodes = []

        # Tree B (from goal)
        self._nodes_b[0] = goal
        self._costs_b[0] = 0.0
        self._parents_b[0] = -1
        self._children_b = [[] for _ in range(self.max_nodes)]
        self._node_count_b = 1

        # Reset connection state
        self._connected = False
        self._connection_idx_a = -1
        self._connection_idx_b = -1
        self._best_path_cost = np.inf
        self._connection_edge_cost = np.inf
        self._informed_start_idx = None
        self.ellipsoid_c_best_initial = np.inf
        self.ellipsoid_c_min_xy = np.inf
        self.ellipsoid_c_best_initial_xy = np.inf

        # Reset KD-trees
        self._kdtree_a = None
        self._kdtree_b = None
        self._kdtree_size_a = 0
        self._kdtree_size_b = 0

    def _grow_tree_a(self, start, goal):
        """Grow tree A (from start) using uniform random sampling."""
        if self.node_count >= self.max_nodes:
            return

        # 100% uniform random sampling
        margin = 9.0
        low = np.minimum(start, goal) - margin
        high = np.maximum(start, goal) + margin
        low[2], high[2] = -np.pi, np.pi
        x_rand = self.rng.uniform(low, high)

        self._extend_tree_a(x_rand, use_rrt_star=True)

    def _grow_tree_b(self, start, goal):
        """Grow tree B (from goal) using uniform random sampling."""
        if self._node_count_b >= self.max_nodes:
            return

        # 100% uniform random sampling
        margin = 9.0
        low = np.minimum(start, goal) - margin
        high = np.maximum(start, goal) + margin
        low[2], high[2] = -np.pi, np.pi
        x_rand = self.rng.uniform(low, high)

        self._extend_tree_b(x_rand, use_rrt_star=True)

    def _extend_tree_a(self, x_rand, use_rrt_star=False):
        """
        Extend tree A towards x_rand.

        Args:
            x_rand: Random sample to extend towards
            use_rrt_star: If True, use best-parent selection and rewiring (RRT*).
                          If False, just use nearest neighbor (plain RRT).
        """
        nearest_idx = self._nearest_a(x_rand)
        x_nearest = self.nodes[nearest_idx]
        x_new = self._steer(x_nearest, x_rand)

        if self._collision_free(x_nearest, x_new):
            new_idx = self.node_count
            self.nodes[new_idx] = x_new
            self.children[new_idx] = []

            if use_rrt_star:
                # RRT* mode: best-parent selection and rewiring
                near_indices = self._near_a(x_new, new_idx)
                parent_idx, new_cost = self._choose_parent_a(x_new, nearest_idx, near_indices)
            else:
                # Plain RRT mode: just use nearest neighbor as parent
                parent_idx = nearest_idx
                new_cost = self.costs[nearest_idx] + self._distance(x_nearest, x_new)

            self.parents[new_idx] = parent_idx
            self.costs[new_idx] = new_cost
            self.children[parent_idx].append(new_idx)
            self.node_count += 1

            if use_rrt_star:
                self._rewire_a(new_idx, near_indices)

    def _extend_tree_b(self, x_rand, use_rrt_star: bool = False):
        """
        Extend tree B towards x_rand (from goal side).

        Args:
            x_rand: Random sample to extend towards.
            use_rrt_star: If True, use best-parent selection and rewiring (RRT*).
                          If False, just use nearest neighbor (plain RRT).

        Note:
            This keeps the adaptive step-size fallback that helps escape tight spaces.
        """
        nearest_idx = self._nearest_b(x_rand)
        x_nearest = self._nodes_b[nearest_idx]
        x_new = self._steer(x_nearest, x_rand)

        # Try full step first
        if self._collision_free(x_nearest, x_new):
            self._add_node_to_tree_b(x_new, nearest_idx, use_rrt_star=use_rrt_star)
            return True

        # If blocked, try smaller steps (helps escape tight spots)
        for scale in [0.5, 0.25, 0.1]:
            diff = x_new - x_nearest
            x_try = x_nearest + diff * scale
            x_try[2] = self._wrap(x_try[2])
            if self._collision_free(x_nearest, x_try):
                self._add_node_to_tree_b(x_try, nearest_idx, use_rrt_star=use_rrt_star)
                return True

        return False

    def _add_node_to_tree_b(self, x_new, nearest_idx, use_rrt_star: bool = False):
        """
        Helper to add a node to tree B.

        Args:
            x_new: New state to insert.
            nearest_idx: Nearest node index (fallback parent).
            use_rrt_star: If True, do best-parent selection + rewiring (RRT*).
        """
        new_idx = self._node_count_b
        self._nodes_b[new_idx] = x_new
        self._children_b[new_idx] = []

        if use_rrt_star:
            near_indices = self._near_b(x_new, new_idx)
            parent_idx, new_cost = self._choose_parent_b(x_new, nearest_idx, near_indices)
        else:
            parent_idx = nearest_idx
            new_cost = self._costs_b[nearest_idx] + self._distance(self._nodes_b[nearest_idx], x_new)

        self._parents_b[new_idx] = parent_idx
        self._costs_b[new_idx] = new_cost
        self._children_b[parent_idx].append(new_idx)
        self._node_count_b += 1

        if use_rrt_star:
            self._rewire_b(new_idx, near_indices)

    def _try_connect_trees(self):
        """Try to connect the two trees by finding close node pairs."""
        if self.node_count == 0 or self._node_count_b == 0:
            return

        # Check newest nodes in each tree for potential connections
        # Check last few nodes added to tree A
        for i in range(max(0, self.node_count - 5), self.node_count):
            node_a = self.nodes[i]

            # Find nearest in tree B
            nearest_b = self._nearest_b(node_a)
            node_b = self._nodes_b[nearest_b]

            dist = np.linalg.norm(node_a[:2] - node_b[:2])
            if dist < self.goal_tolerance:
                if self._collision_free(node_a, node_b):
                    # Compute total path cost
                    cost = self.costs[i] + self._costs_b[nearest_b] + self._distance(node_a, node_b)
                    if cost < self._best_path_cost:
                        self._connected = True
                        self._connection_idx_a = i
                        self._connection_idx_b = nearest_b
                        self._connection_edge_cost = self._distance(node_a, node_b)
                        self._best_path_cost = cost

                        # Add goal nodes from the connection
                        self._merge_trees_at_connection()
                        return

    def _merge_trees_at_connection(self):
        """Merge tree B into tree A at the connection point."""
        if not self._connected:
            return

        # Extract path from tree B (from connection back to goal)
        path_b = []
        idx = self._connection_idx_b
        while idx >= 0:
            path_b.append(self._nodes_b[idx].copy())
            idx = self._parents_b[idx]

        # path_b is now [connection_node, ..., goal]
        # Add these nodes to tree A, connecting to connection_idx_a
        parent_in_a = self._connection_idx_a
        for i, node in enumerate(path_b):
            if i == 0:
                # Only skip if the node is effectively identical to the connection node in tree A
                if np.linalg.norm(node[:2] - self.nodes[parent_in_a][:2]) < 1e-6:
                    continue
                if not self._collision_free(self.nodes[parent_in_a], node):
                    logger.warning("Connection edge became invalid during merge; aborting merge")
                    return

            new_idx = self.node_count
            if new_idx >= self.max_nodes:
                break

            self.nodes[new_idx] = node
            self.children[new_idx] = []
            self.parents[new_idx] = parent_in_a
            self.costs[new_idx] = self.costs[parent_in_a] + self._distance(self.nodes[parent_in_a], node)
            self.children[parent_in_a].append(new_idx)
            self.node_count += 1
            parent_in_a = new_idx

        # Mark the final node as reaching goal
        if self.node_count > 0:
            self.goal_nodes.append(self.node_count - 1)
        self._informed_start_idx = self.node_count

    def _grow_tree_informed(self, start, goal, _c_best, _c_min):
        """
        Grow tree A using informed sampling after the trees have been connected.
        Uses RRT* mode: best-parent selection and rewiring enabled.
        """
        if self.node_count >= self.max_nodes:
            return

        # Informed sampling: once we have a finite best cost, sample inside the prolate ellipsoid;
        # otherwise fall back to uniform sampling to find/seed better solutions.
        if np.isfinite(_c_best):
            x_rand = self._sample_ellipsoid(start, goal, _c_best, _c_min)
        else:
            margin = 9.0
            low = np.minimum(start, goal) - margin
            high = np.maximum(start, goal) + margin
            low[2], high[2] = -np.pi, np.pi
            x_rand = self.rng.uniform(low, high)


        # After connection: use RRT* mode for path optimization
        self._extend_tree_a(x_rand, use_rrt_star=True)

        # Check if new node can reach goal better
        new_idx = self.node_count - 1
        if new_idx >= 0:
            x_new = self.nodes[new_idx]
            if np.linalg.norm(x_new[:2] - goal[:2]) <= self.goal_tolerance:
                if self._collision_free(x_new, goal):
                    goal_cost = self.costs[new_idx] + self._distance(x_new, goal)
                    if goal_cost < self._get_best_cost():
                        g_idx = self.node_count
                        if g_idx < self.max_nodes:
                            self.nodes[g_idx] = goal
                            self.costs[g_idx] = goal_cost
                            self.parents[g_idx] = new_idx
                            self.children[g_idx] = []
                            self.children[new_idx].append(g_idx)
                            self.node_count += 1
                            self.goal_nodes.append(g_idx)

    def _compute_connected_path_cost(self):
        """Compute cost of path through connection point."""
        if not self._connected:
            return np.inf
        return self.costs[self._connection_idx_a] + self._connection_edge_cost + self._costs_b[self._connection_idx_b]

    def _get_best_cost(self):
        """Get cost of best solution found so far."""
        if not self.goal_nodes:
            return self._best_path_cost if self._connected else np.inf
        return min(self.costs[idx] for idx in self.goal_nodes)

    def _get_best_cost_xy(self):
        """Get best XY-only path cost for visualization."""
        if not self.goal_nodes:
            return np.inf

        best = np.inf
        for idx in self.goal_nodes:
            c = self._path_cost_xy(idx)
            if c < best:
                best = c
        return best

    def _path_cost_xy(self, idx):
        """Compute XY-only cost from root to idx via parents."""
        total = 0.0
        curr = idx
        while curr >= 0:
            parent = self.parents[curr]
            if parent < 0:
                break
            total += np.linalg.norm(self.nodes[curr][:2] - self.nodes[parent][:2])
            curr = parent
        return total


    def _sample_ellipsoid(self, start, goal, c_best, c_min):
        """
        Sample from ellipsoid defined by start, goal, and c_best.
        Uses 2D ellipsoid for (x,y) and uniform sampling for theta.
        """
        if c_best < c_min * 1.01:
            c_best = c_min * 1.01

        # 2D ellipsoid for position (x, y)
        center_xy = (start[:2] + goal[:2]) / 2.0
        a = c_best / 2.0
        c = c_min / 2.0
        b = np.sqrt(max(a**2 - c**2, 1e-6))

        # Sample 2D unit disk
        r = np.sqrt(self.rng.uniform(0, 1))
        angle = self.rng.uniform(0, 2 * np.pi)
        x_unit = np.array([r * np.cos(angle), r * np.sin(angle)])

        # Scale by ellipse axes
        x_ellipse = np.array([a * x_unit[0], b * x_unit[1]])

        # Rotate to align with start-goal direction
        dir_xy = goal[:2] - start[:2]
        if np.linalg.norm(dir_xy) > 1e-6:
            dir_xy = dir_xy / np.linalg.norm(dir_xy)
            rot_angle = np.arctan2(dir_xy[1], dir_xy[0])
            cos_a, sin_a = np.cos(rot_angle), np.sin(rot_angle)
            x_rotated = np.array([
                cos_a * x_ellipse[0] - sin_a * x_ellipse[1],
                sin_a * x_ellipse[0] + cos_a * x_ellipse[1]
            ])
        else:
            x_rotated = x_ellipse

        # Final position
        xy = center_xy + x_rotated

        # Theta: uniform sampling to preserve coverage in orientation space
        theta = self.rng.uniform(-np.pi, np.pi)

        return np.array([xy[0], xy[1], theta])

    def _rotation_to_world_frame(self, a1):
        """Create deterministic rotation matrix with a1 as first column."""
        a1 = a1 / np.linalg.norm(a1)
        if abs(a1[0]) < 0.9:
            v = np.array([1.0, 0.0, 0.0])
        else:
            v = np.array([0.0, 1.0, 0.0])
        a2 = v - np.dot(v, a1) * a1
        a2 = a2 / np.linalg.norm(a2)
        a3 = np.cross(a1, a2)
        a3 = a3 / np.linalg.norm(a3)
        return np.column_stack([a1, a2, a3])

    # ==================== Tree A operations ====================

    def _nearest_a(self, x):
        """Find nearest node in tree A."""
        n = self.node_count
        if n < 30:
            dists = [self._distance(self.nodes[j], x) for j in range(n)]
            return int(np.argmin(dists))

        if self._kdtree_a is None or n - self._kdtree_size_a >= self._kdtree_rebuild_interval:
            self._kdtree_a = KDTree(self._metric_points(self.nodes[:n]))
            self._kdtree_size_a = n

        _, idx = self._kdtree_a.query(self._metric_point(x))
        return int(idx)

    def _near_a(self, x, exclude_idx):
        """Find nodes near x in tree A."""
        n = self.node_count
        if n < self.min_rrt_star_nodes:
            return [j for j in range(n) if j != exclude_idx]

        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / 3.0)

        if self._kdtree_a is not None and self._kdtree_size_a > 0:
            near_indices = self._kdtree_a.query_ball_point(self._metric_point(x), radius)
            near_indices = [i for i in near_indices if i < n and i != exclude_idx]
        else:
            near_indices = [j for j in range(n) if j != exclude_idx and self._distance(self.nodes[j], x) <= radius]

        if len(near_indices) > 30:
            dists = [self._distance(self.nodes[i], x) for i in near_indices]
            near_indices = [near_indices[i] for i in np.argsort(dists)[:30]]

        return near_indices

    def _choose_parent_a(self, new_state, nearest_idx, near_indices):
        """Choose best parent in tree A."""
        best_parent = nearest_idx
        min_cost = self.costs[nearest_idx] + self._distance(self.nodes[nearest_idx], new_state)

        for idx in near_indices:
            c = self.costs[idx] + self._distance(self.nodes[idx], new_state)
            if c < min_cost and self._collision_free(self.nodes[idx], new_state):
                best_parent, min_cost = idx, c

        return best_parent, min_cost

    def _rewire_a(self, new_idx, near_indices):
        """Rewire tree A through new node."""
        new_state = self.nodes[new_idx]
        new_cost = self.costs[new_idx]

        for idx in near_indices:
            if idx == self.parents[new_idx]:
                continue
            potential_cost = new_cost + self._distance(new_state, self.nodes[idx])
            if potential_cost < self.costs[idx] and self._collision_free(new_state, self.nodes[idx]):
                old_parent = self.parents[idx]
                if old_parent >= 0 and idx in self.children[old_parent]:
                    self.children[old_parent].remove(idx)
                self.parents[idx] = new_idx
                self.children[new_idx].append(idx)
                self._propagate_costs_a(idx)

    def _propagate_costs_a(self, idx):
        """Propagate cost changes in tree A."""
        stack = [idx]
        while stack:
            curr = stack.pop()
            parent = self.parents[curr]
            if parent >= 0:
                self.costs[curr] = self.costs[parent] + self._distance(self.nodes[parent], self.nodes[curr])
            stack.extend(self.children[curr])

    # ==================== Tree B operations ====================

    def _nearest_b(self, x):
        """Find nearest node in tree B."""
        n = self._node_count_b
        if n < 30:
            dists = [self._distance(self._nodes_b[j], x) for j in range(n)]
            return int(np.argmin(dists))

        if self._kdtree_b is None or n - self._kdtree_size_b >= self._kdtree_rebuild_interval:
            self._kdtree_b = KDTree(self._metric_points(self._nodes_b[:n]))
            self._kdtree_size_b = n

        _, idx = self._kdtree_b.query(self._metric_point(x))
        return int(idx)

    def _near_b(self, x, exclude_idx):
        """Find nodes near x in tree B."""
        n = self._node_count_b
        if n < self.min_rrt_star_nodes:
            return [j for j in range(n) if j != exclude_idx]

        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / 3.0)

        if self._kdtree_b is not None and self._kdtree_size_b > 0:
            near_indices = self._kdtree_b.query_ball_point(self._metric_point(x), radius)
            near_indices = [i for i in near_indices if i < n and i != exclude_idx]
        else:
            near_indices = [j for j in range(n) if j != exclude_idx and self._distance(self._nodes_b[j], x) <= radius]

        if len(near_indices) > 30:
            dists = [self._distance(self._nodes_b[i], x) for i in near_indices]
            near_indices = [near_indices[i] for i in np.argsort(dists)[:30]]

        return near_indices

    def _choose_parent_b(self, new_state, nearest_idx, near_indices):
        """Choose best parent in tree B."""
        best_parent = nearest_idx
        min_cost = self._costs_b[nearest_idx] + self._distance(self._nodes_b[nearest_idx], new_state)

        for idx in near_indices:
            c = self._costs_b[idx] + self._distance(self._nodes_b[idx], new_state)
            if c < min_cost and self._collision_free(self._nodes_b[idx], new_state):
                best_parent, min_cost = idx, c

        return best_parent, min_cost

    def _rewire_b(self, new_idx, near_indices):
        """Rewire tree B through new node."""
        new_state = self._nodes_b[new_idx]
        new_cost = self._costs_b[new_idx]

        for idx in near_indices:
            if idx == self._parents_b[new_idx]:
                continue
            potential_cost = new_cost + self._distance(new_state, self._nodes_b[idx])
            if potential_cost < self._costs_b[idx] and self._collision_free(new_state, self._nodes_b[idx]):
                old_parent = self._parents_b[idx]
                if old_parent >= 0 and idx in self._children_b[old_parent]:
                    self._children_b[old_parent].remove(idx)
                self._parents_b[idx] = new_idx
                self._children_b[new_idx].append(idx)
                self._propagate_costs_b(idx)

    def _propagate_costs_b(self, idx):
        """Propagate cost changes in tree B."""
        stack = [idx]
        while stack:
            curr = stack.pop()
            parent = self._parents_b[curr]
            if parent >= 0:
                self._costs_b[curr] = self._costs_b[parent] + self._distance(self._nodes_b[parent], self._nodes_b[curr])
            stack.extend(self._children_b[curr])

    # ==================== Common utilities ====================

    def _steer(self, x_from, x_to):
        """Steer from x_from towards x_to."""
        diff = x_to - x_from
        diff[2] = self._wrap(diff[2])
        dist = np.linalg.norm(diff[:2])
        if dist > self.step_size:
            diff[:2] = (diff[:2] / dist) * self.step_size
        result = x_from + diff
        result[2] = self._wrap(result[2])
        return result

    def _distance(self, a, b):
        """Compute distance between configurations."""
        pos_dist = np.linalg.norm(a[:2] - b[:2])
        yaw_diff = self._wrap(b[2] - a[2])
        yaw_metric = 2.0 * abs(math.sin(0.5 * yaw_diff))
        return math.hypot(pos_dist, self._yaw_weight * yaw_metric)

    def _collision_free(self, a, b):
        """Check if path from a to b is collision-free."""
        dist = np.linalg.norm(a[:2] - b[:2])
        yaw_diff = abs(self._wrap(b[2] - a[2]))
        steps = max(2, int(max(dist / 0.05, yaw_diff / 0.2)))

        for i in range(steps + 1):
            t = i / steps
            state = a + t * (b - a)
            state[2] = self._wrap(a[2] + t * self._wrap(b[2] - a[2]))
            if not self._state_ok(state):
                return False
        return True

    def _state_ok(self, state, debug=False):
        """Check if a state is collision-free using MuJoCo."""
        self._collision_data.qpos[:] = self._qpos_template
        self._collision_data.qpos[:3] = state
        mujoco.mj_forward(self.model, self._collision_data)

        for i in range(self._collision_data.ncon):
            con = self._collision_data.contact[i]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]

            if {b1, b2} <= self._robot_body_ids:
                continue

            g1 = (self.model.geom(con.geom1).name or "").lower()
            g2 = (self.model.geom(con.geom2).name or "").lower()
            if {g1, g2} & IGNORED_COLLISION_GEOMS:
                continue

            if debug:
                b1_name = self.model.body(b1).name
                b2_name = self.model.body(b2).name
                logger.info(f"  Collision: {g1}({b1_name}) <-> {g2}({b2_name})")
            return False
        return True

    def _extract_best_path(self, goal):
        """Extract best path from tree."""
        if not self.goal_nodes:
            logger.warning("No path to goal found, returning path to nearest")
            nearest = self._nearest_a(goal)
            idx = nearest
        else:
            best_idx = min(self.goal_nodes, key=lambda idx: self.costs[idx])
            idx = best_idx

        path = []
        while idx >= 0:
            path.append(self.nodes[idx].copy())
            idx = self.parents[idx]

        path.reverse()
        return np.array(path)

    def _smooth_path(self, path, max_iterations=50):
        """Smooth path using shortcutting, then smooth yaw."""
        if len(path) <= 2:
            return self._smooth_yaw(path)

        smoothed = path.copy()

        for _ in range(max_iterations):
            improved = False
            i = 0
            while i < len(smoothed) - 2:
                # Try to shortcut from node i to the furthest reachable node
                j = len(smoothed) - 1
                while j > i + 1:
                    if self._collision_free(smoothed[i], smoothed[j]):
                        smoothed = np.vstack([smoothed[:i+1], smoothed[j:]])
                        improved = True
                        break
                    j -= 1
                i += 1

            if not improved:
                break

        # Final check: can we go directly from start to goal?
        if len(smoothed) > 2 and self._collision_free(smoothed[0], smoothed[-1]):
            smoothed = np.vstack([smoothed[0:1], smoothed[-1:]])

        # Smooth yaw to interpolate linearly from start to goal
        return self._smooth_yaw(smoothed)

    def _smooth_yaw(self, path):
        """
        Attempt to smooth yaw values with linear interpolation from start to goal.
        IMPORTANT: Only applies smoothing if it doesn't introduce collisions.
        The RRT-planned yaw values are collision-free, so we validate before applying.
        """
        if len(path) <= 1:
            return path

        smoothed = path.copy()
        n = len(smoothed)
        start_yaw = smoothed[0][2]
        goal_yaw = smoothed[-1][2]

        # Compute shortest angular path (always pick direction with |diff| <= pi)
        yaw_diff = self._wrap(goal_yaw - start_yaw)

        # Apply linear interpolation to intermediate waypoints
        for i in range(1, n - 1):
            t = i / (n - 1)
            smoothed[i][2] = self._wrap(start_yaw + t * yaw_diff)

        # Validate that smoothed path is still collision-free
        # Check each segment with new yaw values
        for i in range(len(smoothed) - 1):
            if not self._collision_free(smoothed[i], smoothed[i + 1]):
                # Yaw smoothing introduced collision - revert to original yaw values
                logger.info("Yaw smoothing would introduce collision - keeping RRT-planned yaw values")
                return path

        return smoothed

    def _densify_path_linear(self, path, spacing=0.05):
        """
        Densify a sparse path using linear interpolation between consecutive waypoints.

        This creates a piecewise-linear trajectory that:
        1. Passes EXACTLY through all RRT waypoints
        2. Uses straight-line interpolation between consecutive waypoints
        3. Does NOT deviate from the RRT-sampled path (no curves)

        Args:
            path: numpy array of shape (n, 3) with [x, y, yaw] waypoints
            spacing: desired distance between output waypoints (meters)

        Returns:
            Dense path as numpy array of shape (m, 3) with CONTINUOUS (unwrapped) yaw
        """
        if len(path) <= 1:
            return path

        path = np.array(path)
        n = len(path)

        # For 2 waypoints, use the existing linear densification
        if n == 2:
            return self._densify_two_points(path[0], path[1], spacing)

        # Unwrap yaw angles to make them continuous (avoid jumps at ±π)
        path_continuous = path.copy()
        path_continuous[:, 2] = self._unwrap_angles(path[:, 2])

        # Build dense path segment by segment using linear interpolation
        dense_points = []

        for i in range(n - 1):
            p0 = path_continuous[i]
            p1 = path_continuous[i + 1]

            # Compute segment length for determining number of samples
            segment_length = np.linalg.norm(p1[:2] - p0[:2])
            num_segment_points = max(2, int(segment_length / spacing) + 1)

            # Don't include endpoint (will be start of next segment) except for last segment
            if i < n - 2:
                t_values = np.linspace(0, 1, num_segment_points)[:-1]
            else:
                t_values = np.linspace(0, 1, num_segment_points)

            for t in t_values:
                # Linear interpolation
                point = p0 + t * (p1 - p0)
                dense_points.append(point)

        dense_path = np.array(dense_points)

        # Ensure exact start and end points
        dense_path[0] = path_continuous[0]
        dense_path[-1] = path_continuous[-1]

        return dense_path

    def _densify_two_points(self, start, goal, spacing):
        """
        Densify a path between two points with proper yaw interpolation.
        Uses linear interpolation for position and CONTINUOUS (unwrapped) yaw.

        Yaw is NOT wrapped to avoid discontinuities at ±π. The output yaw
        smoothly transitions from start to goal via the shortest angular path.
        """
        start = np.array(start)
        goal = np.array(goal)

        dist = np.linalg.norm(goal[:2] - start[:2])
        num_points = max(2, int(dist / spacing) + 1)

        # Compute shortest yaw difference (this tells us which direction to rotate)
        yaw_diff = self._wrap(goal[2] - start[2])

        dense = []
        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0
            x = start[0] + t * (goal[0] - start[0])
            y = start[1] + t * (goal[1] - start[1])
            # Keep yaw UNWRAPPED - continuous interpolation, no wrapping!
            yaw = start[2] + t * yaw_diff
            dense.append([x, y, yaw])

        return np.array(dense)

    def _unwrap_angles(self, angles):
        """
        Unwrap angles to make them continuous (no jumps at ±π).
        This ensures cubic spline interpolation takes the shortest path.
        """
        unwrapped = np.zeros_like(angles)
        unwrapped[0] = angles[0]

        for i in range(1, len(angles)):
            diff = self._wrap(angles[i] - unwrapped[i-1])
            unwrapped[i] = unwrapped[i-1] + diff

        return unwrapped

    def _wrap(self, a):
        """Wrap angle to [-pi, pi]."""
        return math.atan2(math.sin(a), math.cos(a))

    def _metric_point(self, state):
        """Embed SE(2) state into a metric space that respects angle wrap."""
        return np.array([state[0], state[1],
                         self._yaw_weight * math.sin(state[2]),
                         self._yaw_weight * math.cos(state[2])])

    def _metric_points(self, states):
        """Vectorized metric embedding for KD-tree construction."""
        return np.column_stack([
            states[:, 0],
            states[:, 1],
            self._yaw_weight * np.sin(states[:, 2]),
            self._yaw_weight * np.cos(states[:, 2]),
        ])

    def _sanitize_state(self, s):
        """Sanitize state to [x, y, theta]."""
        s = np.array(s).flatten()[:3]
        s[2] = self._wrap(s[2])
        return s

    def _set_qpos_template(self, start_qpos):
        """Set qpos template for collision checking."""
        self._qpos_template.fill(0)
        if self.tucked_arm_pose is not None:
            n = min(len(self.tucked_arm_pose), self.model.nq - 3)
            self._qpos_template[3:3+n] = self.tucked_arm_pose[:n]
        elif start_qpos is not None:
            self._qpos_template[:] = start_qpos

    def _find_base_body_id(self):
        """Find base body ID from common names."""
        for name in ["base_link", "base", "chassis", "base_platform"]:
            try:
                return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            except:
                continue
        return 1

    def _collect_robot_body_ids(self, base_id):
        """Collect all body IDs belonging to robot."""
        ids = {base_id}
        for i in range(self.model.nbody):
            if self.model.body_parentid[i] in ids:
                ids.add(i)
        return ids

    def _load_tucked_pose_from_model(self):
        """Load tucked arm pose from model if available."""
        try:
            idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "tucked_arm_pose")
            adr = self.model.numeric_adr[idx]
            return self.model.numeric_data[adr:adr + self.model.numeric_size[idx]]
        except:
            return None
