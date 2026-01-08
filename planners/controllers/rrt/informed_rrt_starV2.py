"""
Informed RRT* - Optimized Pure Python/NumPy CPU implementation
Based on Algorithm 1 from the paper with performance improvements:
- Children lookup table for O(1) child access (fixes O(n²) cost propagation)
- Cached numpy arrays for vectorized distance computation
- KD-tree for O(log n) nearest neighbor queries
- Early termination when path improvement stalls
- Adaptive sampling based on convergence state
- Cubic trajectory visualization
"""
import numpy as np
import logging
from scipy.spatial import KDTree
from scipy.interpolate import CubicSpline

logger = logging.getLogger("InformedRRT_V2")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(h)


class InformedRRTStar:
    def __init__(self, start, goal, collision_fn, max_nodes=2000, step_size=0.2, goal_tolerance=0.1, goal_bias=0.1, callback=None):
        """
        Args:
            start: np.array([x, y, theta]) - start configuration
            goal: np.array([x, y, theta]) - goal configuration
            collision_fn: function(config) -> bool - returns True if collision
            max_nodes: maximum number of nodes in tree
            step_size: maximum distance to extend tree
            goal_tolerance: distance threshold to consider reaching goal
            goal_bias: probability of sampling goal directly (0.0-1.0)
            callback: optional function(planner) called after each iteration for visualization
        """
        self.start = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        self.collision_fn = collision_fn
        self.max_nodes = max_nodes
        self.step_size = step_size
        self.goal_tolerance = goal_tolerance
        self.goal_bias = goal_bias
        self.callback = callback
        self.dof = len(start)

        # RRT* parameters
        self.gamma_rrt_star = 5.0
        self.min_rrt_star_nodes = 50

        # Tree storage - use numpy arrays for efficiency
        self.nodes = [self.start.copy()]  # V ← {x_start}
        self.parents = [-1]  # parent indices
        self.costs = [0.0]  # cost from start
        self.goal_nodes = []  # X_soln ← ∅

        # Performance optimization: children lookup table
        # children[i] = list of indices whose parent is i
        self.children = [[]]  # children of node 0 (start)

        # Cache for vectorized operations
        self._nodes_array = None
        self._nodes_array_valid = False

        # KD-tree for nearest neighbor queries
        self._kdtree = None
        self._kdtree_size = 0
        self._kdtree_rebuild_interval = 100  # Rebuild every N nodes

        # Convergence tracking for early termination
        self._best_cost_history = []
        self._stall_iterations = 0
        self._stall_threshold = 500  # Stop if no improvement for this many iterations
        self._min_improvement = 0.001  # Minimum relative improvement to count as progress

    def plan(self, iterations):
        """Run Informed RRT* for given iterations"""
        logger.info(f"Starting Informed RRT* planning...")
        logger.info(f"  Start: {self.start}")
        logger.info(f"  Goal: {self.goal}")
        logger.info(f"  Iterations: {iterations}, Max nodes: {self.max_nodes}")

        prev_best_cost = np.inf

        for i in range(iterations):
            if len(self.nodes) >= self.max_nodes:
                logger.info(f"Reached max nodes ({self.max_nodes})")
                break

            # Line 6: c_best ← min_{x_soln ∈ X_soln} {Cost(x_soln)}
            c_best = self._get_best_cost()

            # Track convergence for early termination
            if np.isfinite(c_best):
                if prev_best_cost - c_best > self._min_improvement * prev_best_cost:
                    self._stall_iterations = 0
                    prev_best_cost = c_best
                else:
                    self._stall_iterations += 1

                # Early termination check
                if self._stall_iterations >= self._stall_threshold:
                    c_min = np.linalg.norm(self.goal - self.start)
                    gap = (c_best - c_min) / c_min * 100
                    logger.info(f"Early termination: No improvement for {self._stall_threshold} iterations. "
                               f"Cost={c_best:.3f}, Gap from optimal={gap:.1f}%")
                    break

            # Line 7: x_rand ← Sample(x_start, x_goal, c_best)
            x_rand = self._sample(c_best)

            # Line 8: x_nearest ← Nearest(T, x_rand)
            nearest_idx = self._nearest(x_rand)
            x_nearest = self.nodes[nearest_idx]

            # Line 9: x_new ← Steer(x_nearest, x_rand)
            x_new = self._steer(x_nearest, x_rand)

            # Line 10: if CollisionFree(x_nearest, x_new) then
            if self._collision_free_path(x_nearest, x_new):
                # Line 11: V ← V ∪ {x_new}
                new_idx = len(self.nodes)
                self.nodes.append(x_new.copy())
                self.children.append([])  # Initialize children list for new node
                self._nodes_array_valid = False  # Invalidate cache

                # Line 12: X_near ← Near(T, x_new, γ_RRT*)
                near_indices = self._near(x_new)

                # Line 13-14: Find best parent
                x_min = x_nearest
                min_idx = nearest_idx
                c_min = self.costs[nearest_idx] + np.linalg.norm(x_new - x_nearest)

                # Line 15-20: Check all nearby nodes for better parent
                for near_idx in near_indices:
                    x_near = self.nodes[near_idx]
                    c_new = self.costs[near_idx] + np.linalg.norm(x_new - x_near)
                    if c_new < c_min:
                        if self._collision_free_path(x_near, x_new):
                            x_min = x_near
                            min_idx = near_idx
                            c_min = c_new

                # Line 21: E ← E ∪ {(x_min, x_new)}
                self.parents.append(min_idx)
                self.costs.append(c_min)
                self.children[min_idx].append(new_idx)  # Update children lookup

                # Line 22-29: Rewire nearby nodes
                for near_idx in near_indices:
                    x_near = self.nodes[near_idx]
                    c_near = self.costs[near_idx]
                    c_new = c_min + np.linalg.norm(x_new - x_near)
                    if c_new < c_near:
                        if self._collision_free_path(x_new, x_near):
                            # Rewire: update children lookup
                            old_parent = self.parents[near_idx]
                            if old_parent >= 0:
                                self.children[old_parent].remove(near_idx)
                            self.children[new_idx].append(near_idx)

                            # Make x_new the parent of x_near
                            self.parents[near_idx] = new_idx
                            self.costs[near_idx] = c_new
                            self._propagate_cost_to_leaves(near_idx)

                # Line 30-31: if InGoalRegion(x_new) then X_soln ← X_soln ∪ {x_new}
                if self._in_goal_region(x_new):
                    self.goal_nodes.append(new_idx)
                    logger.info(f"Iteration {i+1}: Found goal! Cost={c_min:.3f}, Nodes={len(self.nodes)}")

            # Progress logging
            if (i + 1) % 500 == 0:
                c_min_dist = np.linalg.norm(self.goal - self.start)
                gap_str = f", gap={((c_best - c_min_dist) / c_min_dist * 100):.1f}%" if np.isfinite(c_best) else ""
                logger.info(f"Iteration {i+1}/{iterations}: {len(self.nodes)} nodes, "
                           f"{len(self.goal_nodes)} goal nodes, cost={c_best:.3f}{gap_str}")

            # Call visualization callback
            if self.callback is not None:
                self.callback(self)

        logger.info(f"Planning complete: {len(self.nodes)} nodes, {len(self.goal_nodes)} goal nodes")

        # Line 32: return T
        return self._extract_best_path()

    def _get_best_cost(self):
        """Get cost of best solution found so far"""
        if not self.goal_nodes:
            return np.inf
        return min(self.costs[idx] for idx in self.goal_nodes)

    def _sample(self, c_best):
        """Sample configuration (informed sampling if path found)"""
        if np.isfinite(c_best):
            # Solution found - use informed sampling in ellipsoid (NO goal biasing)
            return self._sample_ellipsoid(c_best)
        else:
            # No solution yet - use goal biasing to find initial path quickly
            if np.random.rand() < self.goal_bias:
                return self.goal.copy()

            # Uniform sampling in bounding box
            # For position (x, y): sample in reasonable area around start and goal
            # For orientation (theta): sample full range [-pi, pi]
            margin = 1.0  # 1 meter margin
            low = np.minimum(self.start, self.goal) - margin
            high = np.maximum(self.start, self.goal) + margin

            # Override theta bounds to full rotation range
            if self.dof >= 3:
                low[2] = -np.pi
                high[2] = np.pi

            return np.random.uniform(low, high)

    def _sample_ellipsoid(self, c_best):
        """Sample from ellipsoid defined by start, goal, and c_best"""
        c_min = np.linalg.norm(self.goal - self.start)

        # Add small epsilon to handle numerical precision and goal_tolerance
        # If c_best is very close to c_min, expand it slightly
        if c_best < c_min * 1.01:
            c_best = c_min * 1.01

        center = (self.start + self.goal) / 2.0
        a = c_best / 2.0
        c = c_min / 2.0
        b = np.sqrt(max(a**2 - c**2, 1e-6))  # Ensure positive

        # Sample unit ball
        x = np.random.randn(self.dof)
        x = x / np.linalg.norm(x) * np.random.uniform(0, 1) ** (1.0 / self.dof)

        # Transform to ellipsoid
        L = np.diag(np.concatenate([[a], np.ones(self.dof - 1) * b]))
        e1 = (self.goal - self.start) / (2.0 * c)

        # Create DETERMINISTIC rotation matrix aligned with start-goal direction
        C = self._rotation_to_world_frame(e1)

        return center + C @ L @ x

    def _rotation_to_world_frame(self, a1):
        """
        Create deterministic rotation matrix with a1 as first column.
        Returns orthonormal matrix C where C[:, 0] = a1 (unit vector).
        """
        # Ensure a1 is normalized
        a1 = a1 / np.linalg.norm(a1)

        # Find a vector not parallel to a1
        if abs(a1[0]) < 0.9:
            # a1 is not too aligned with x-axis
            v = np.array([1.0, 0.0, 0.0] if self.dof == 3 else [1.0, 0.0])
        else:
            # a1 is aligned with x-axis, use y-axis instead
            v = np.array([0.0, 1.0, 0.0] if self.dof == 3 else [0.0, 1.0])

        # Extend to match dimensionality if needed
        if len(v) < self.dof:
            v = np.concatenate([v, np.zeros(self.dof - len(v))])

        # Gram-Schmidt to get second orthonormal vector
        a2 = v - np.dot(v, a1) * a1
        a2 = a2 / np.linalg.norm(a2)

        if self.dof == 2:
            return np.column_stack([a1, a2])

        # For 3D, get third vector via cross product
        a3 = np.cross(a1, a2)
        a3 = a3 / np.linalg.norm(a3)

        return np.column_stack([a1, a2, a3])

    def _nearest(self, x):
        """Find nearest node in tree to x using KD-tree for O(log n) queries"""
        n = len(self.nodes)

        # For small trees, brute force is faster
        if n < 50:
            nodes_arr = self._get_nodes_array()
            distances = np.linalg.norm(nodes_arr - x, axis=1)
            return int(np.argmin(distances))

        # Rebuild KD-tree periodically
        if self._kdtree is None or n - self._kdtree_size >= self._kdtree_rebuild_interval:
            self._kdtree = KDTree(self._get_nodes_array())
            self._kdtree_size = n

        _, idx = self._kdtree.query(x)
        return int(idx)

    def _get_nodes_array(self):
        """Get cached numpy array of nodes"""
        if not self._nodes_array_valid or self._nodes_array is None:
            self._nodes_array = np.array(self.nodes)
            self._nodes_array_valid = True
        return self._nodes_array

    def _steer(self, x_from, x_to):
        """Steer from x_from towards x_to with step size limit"""
        direction = x_to - x_from
        dist = np.linalg.norm(direction)
        if dist <= self.step_size:
            return x_to.copy()
        return x_from + direction / dist * self.step_size

    def _collision_free_path(self, x_from, x_to, steps=3):
        """Check if path from x_from to x_to is collision-free"""
        for i in range(steps + 1):
            alpha = i / steps
            x = x_from + alpha * (x_to - x_from)
            if self.collision_fn(x):
                return False
        return True

    def _near(self, x):
        """Find nodes near x within RRT* radius using KD-tree"""
        n = len(self.nodes)
        if n < self.min_rrt_star_nodes:
            # Return all nodes except the last (x itself)
            return list(range(n - 1))

        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / self.dof)

        # Use KD-tree for range query if available
        if self._kdtree is not None and self._kdtree_size > 0:
            near_indices = self._kdtree.query_ball_point(x, radius)
            # Remove the last node (x itself) if present
            last_idx = n - 1
            if last_idx in near_indices:
                near_indices.remove(last_idx)
            # Also remove indices that are out of range for the current kdtree
            near_indices = [i for i in near_indices if i < n - 1]
        else:
            # Fallback to vectorized computation with cached array
            nodes_array = self._get_nodes_array()[:-1]  # exclude last node
            distances = np.linalg.norm(nodes_array - x, axis=1)
            near_indices = np.where(distances < radius)[0].tolist()

        # Limit maximum near nodes for performance
        max_near = 50
        if len(near_indices) > max_near:
            # Keep the closest max_near nodes
            nodes_array = self._get_nodes_array()
            distances = np.linalg.norm(nodes_array[near_indices] - x, axis=1)
            sorted_order = np.argsort(distances)
            near_indices = [near_indices[i] for i in sorted_order[:max_near]]

        return near_indices

    def _in_goal_region(self, x):
        """Check if x is in goal region"""
        return np.linalg.norm(x - self.goal) < self.goal_tolerance

    def _propagate_cost_to_leaves(self, idx):
        """Propagate cost changes down the tree using children lookup (O(k) where k is subtree size)"""
        # Use iterative approach with stack to avoid recursion limit issues
        stack = [idx]
        while stack:
            current = stack.pop()
            current_cost = self.costs[current]
            current_node = self.nodes[current]

            # Update all children of current node
            for child_idx in self.children[current]:
                new_cost = current_cost + np.linalg.norm(self.nodes[child_idx] - current_node)
                self.costs[child_idx] = new_cost
                stack.append(child_idx)

    def _extract_best_path(self):
        """Extract best path from tree"""
        if not self.goal_nodes:
            logger.warning("No path to goal found")
            return None

        # Find best goal node
        best_idx = min(self.goal_nodes, key=lambda idx: self.costs[idx])
        best_cost = self.costs[best_idx]

        # Reconstruct path
        path = []
        idx = best_idx
        while idx >= 0:
            path.append(self.nodes[idx])
            idx = self.parents[idx]

        path.reverse()
        logger.info(f"Best path: {len(path)} waypoints, cost={best_cost:.3f}")

        # Apply path smoothing
        path_array = np.array(path)
        smoothed_path = self._smooth_path(path_array)
        if smoothed_path is not None:
            smoothed_cost = self._compute_path_cost(smoothed_path)
            logger.info(f"Smoothed path: {len(smoothed_path)} waypoints, cost={smoothed_cost:.3f} "
                       f"(improved by {(best_cost - smoothed_cost):.3f})")
            return smoothed_path

        return path_array

    def _smooth_path(self, path, max_iterations=3):
        """
        Smooth path using shortcutting - try to connect non-adjacent waypoints.
        This can significantly improve paths found by RRT*.
        """
        if len(path) <= 2:
            return path

        smoothed = path.copy()

        for _ in range(max_iterations):
            improved = False
            i = 0
            while i < len(smoothed) - 2:
                # Try to connect node i directly to nodes further ahead
                j = len(smoothed) - 1
                while j > i + 1:
                    if self._collision_free_path(smoothed[i], smoothed[j], steps=10):
                        # Can skip nodes between i and j
                        smoothed = np.vstack([smoothed[:i+1], smoothed[j:]])
                        improved = True
                        break
                    j -= 1
                i += 1

            if not improved:
                break

        return smoothed

    def _compute_path_cost(self, path):
        """Compute total path cost"""
        cost = 0.0
        for i in range(len(path) - 1):
            cost += np.linalg.norm(path[i+1] - path[i])
        return cost

    def generate_cubic_trajectory(self, path=None, num_samples=200, total_time=None):
        """
        Generate a cubic spline trajectory through the path waypoints.

        Args:
            path: Waypoints array (N, D). If None, uses best path from planning.
            num_samples: Number of points to sample along trajectory
            total_time: Total trajectory duration. If None, uses path length (1 sec/meter)

        Returns:
            dict with:
                - 'positions': (num_samples, D) array of positions
                - 'velocities': (num_samples, D) array of velocities
                - 'accelerations': (num_samples, D) array of accelerations
                - 'times': (num_samples,) array of time values
                - 'waypoints': Original waypoints
                - 'total_time': Total trajectory duration
        """
        if path is None:
            path = self._extract_best_path()
        if path is None or len(path) < 2:
            logger.warning("No valid path for trajectory generation")
            return None

        path = np.atleast_2d(path)
        n_waypoints = len(path)
        n_dims = path.shape[1]

        # Compute cumulative distance for time parameterization
        segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total_length = np.sum(segment_lengths)
        cumulative_dist = np.concatenate([[0], np.cumsum(segment_lengths)])

        # Set total time
        if total_time is None:
            total_time = max(1.0, total_length)

        # Normalize to time
        if total_length > 0:
            waypoint_times = cumulative_dist / total_length * total_time
        else:
            waypoint_times = np.linspace(0, total_time, n_waypoints)

        # Build cubic splines for each dimension
        splines = []
        for d in range(n_dims):
            cs = CubicSpline(waypoint_times, path[:, d], bc_type='natural')
            splines.append(cs)

        # Sample trajectory
        times = np.linspace(0, total_time, num_samples)
        positions = np.column_stack([cs(times) for cs in splines])
        velocities = np.column_stack([cs(times, 1) for cs in splines])
        accelerations = np.column_stack([cs(times, 2) for cs in splines])

        return {
            'positions': positions,
            'velocities': velocities,
            'accelerations': accelerations,
            'times': times,
            'waypoints': path,
            'waypoint_times': waypoint_times,
            'total_time': total_time
        }

    def visualize(self, show_tree=True, show_trajectory=True, num_samples=200,
                  figsize=(12, 10), save_path=None):
        """
        Visualize the RRT* tree and cubic trajectory.

        Args:
            show_tree: Whether to show RRT* tree edges
            show_trajectory: Whether to show cubic trajectory
            num_samples: Number of samples for trajectory curve
            figsize: Figure size tuple
            save_path: If provided, save figure to this path

        Returns:
            fig, axes tuple
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse

        # Get best path
        best_path = self._extract_best_path()
        c_best = self._get_best_cost()
        c_min = np.linalg.norm(self.goal - self.start)

        # Create figure with subplots
        fig = plt.figure(figsize=figsize)

        if show_trajectory and best_path is not None:
            # Create grid: main plot + velocity/acceleration profiles
            gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], width_ratios=[2, 1])
            ax_main = fig.add_subplot(gs[0, 0])
            ax_cost = fig.add_subplot(gs[0, 1])
            ax_vel = fig.add_subplot(gs[1, 0])
            ax_acc = fig.add_subplot(gs[1, 1])
        else:
            ax_main = fig.add_subplot(111)
            ax_cost = ax_vel = ax_acc = None

        # === Main plot: Tree and trajectory ===
        ax_main.set_aspect('equal')
        ax_main.grid(True, alpha=0.3)
        ax_main.set_xlabel('X (m)')
        ax_main.set_ylabel('Y (m)')

        # Plot RRT* tree
        if show_tree and len(self.nodes) > 0:
            # Sample edges for performance
            edge_x, edge_y = [], []
            sample_step = max(1, len(self.parents) // 500)
            for i in range(0, len(self.parents), sample_step):
                parent_idx = self.parents[i]
                if parent_idx >= 0:
                    edge_x.extend([self.nodes[parent_idx][0], self.nodes[i][0], None])
                    edge_y.extend([self.nodes[parent_idx][1], self.nodes[i][1], None])
            ax_main.plot(edge_x, edge_y, 'gray', alpha=0.2, linewidth=0.5, label='RRT* Tree')

            # Plot nodes
            nodes_arr = np.array(self.nodes)
            sample_step = max(1, len(nodes_arr) // 300)
            ax_main.plot(nodes_arr[::sample_step, 0], nodes_arr[::sample_step, 1],
                        'b.', markersize=1, alpha=0.3)

        # Plot sampling ellipsoid
        if np.isfinite(c_best) and c_best > c_min:
            center = (self.start[:2] + self.goal[:2]) / 2.0
            major_axis = c_best
            minor_axis = np.sqrt(max(c_best**2 - c_min**2, 1e-6))
            angle = np.degrees(np.arctan2(self.goal[1] - self.start[1],
                                          self.goal[0] - self.start[0]))
            ellipse = Ellipse(center, major_axis, minor_axis, angle=angle,
                             fill=False, edgecolor='cyan', linewidth=1.5,
                             linestyle='--', alpha=0.5, label='Sampling Ellipsoid')
            ax_main.add_patch(ellipse)

        # Plot waypoints and trajectory
        if best_path is not None:
            # Plot waypoints
            ax_main.plot(best_path[:, 0], best_path[:, 1], 'ro-',
                        markersize=6, linewidth=1.5, alpha=0.7, label='Waypoints')

            # Generate and plot cubic trajectory
            if show_trajectory:
                traj = self.generate_cubic_trajectory(best_path, num_samples)
                if traj is not None:
                    positions = traj['positions']
                    ax_main.plot(positions[:, 0], positions[:, 1],
                                'b-', linewidth=2.5, label='Cubic Trajectory')

        # Plot start and goal
        ax_main.plot(self.start[0], self.start[1], 'go', markersize=12,
                    label='Start', zorder=10)
        ax_main.plot(self.goal[0], self.goal[1], 'r*', markersize=15,
                    label='Goal', zorder=10)

        # Add info text
        info_str = f"Nodes: {len(self.nodes)}\n"
        if np.isfinite(c_best):
            gap = (c_best - c_min) / c_min * 100
            info_str += f"Path Cost: {c_best:.3f}\n"
            info_str += f"Gap from optimal: {gap:.1f}%\n"
            info_str += f"Waypoints: {len(best_path) if best_path is not None else 0}"
        ax_main.text(0.02, 0.98, info_str, transform=ax_main.transAxes,
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax_main.legend(loc='upper right', fontsize=8)
        ax_main.set_title('Informed RRT* Path with Cubic Trajectory')

        # === Profile plots ===
        if show_trajectory and best_path is not None and traj is not None:
            times = traj['times']
            positions = traj['positions']
            velocities = traj['velocities']
            accelerations = traj['accelerations']
            waypoint_times = traj['waypoint_times']

            # Cost/position over time
            ax_cost.plot(times, np.linalg.norm(positions[:, :2] - self.start[:2], axis=1),
                        'b-', linewidth=2, label='Distance from start')
            ax_cost.axhline(c_min, color='g', linestyle='--', alpha=0.5, label='Goal distance')
            for wt in waypoint_times:
                ax_cost.axvline(wt, color='r', alpha=0.3, linewidth=0.5)
            ax_cost.set_xlabel('Time (s)')
            ax_cost.set_ylabel('Distance (m)')
            ax_cost.set_title('Progress Along Path')
            ax_cost.legend(fontsize=8)
            ax_cost.grid(True, alpha=0.3)

            # Velocity profile
            colors = ['b', 'g', 'r']
            labels = ['x', 'y', 'theta'] if self.dof >= 3 else ['x', 'y']
            for d in range(min(self.dof, len(labels))):
                ax_vel.plot(times, velocities[:, d], color=colors[d],
                           linewidth=1.5, label=f'v_{labels[d]}')
            ax_vel.set_xlabel('Time (s)')
            ax_vel.set_ylabel('Velocity')
            ax_vel.set_title('Velocity Profile')
            ax_vel.legend(fontsize=8)
            ax_vel.grid(True, alpha=0.3)

            # Acceleration profile
            for d in range(min(self.dof, len(labels))):
                ax_acc.plot(times, accelerations[:, d], color=colors[d],
                           linewidth=1.5, label=f'a_{labels[d]}')
            ax_acc.set_xlabel('Time (s)')
            ax_acc.set_ylabel('Acceleration')
            ax_acc.set_title('Acceleration Profile')
            ax_acc.legend(fontsize=8)
            ax_acc.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved visualization to {save_path}")

        return fig, (ax_main, ax_cost, ax_vel, ax_acc) if ax_cost else (fig, ax_main)