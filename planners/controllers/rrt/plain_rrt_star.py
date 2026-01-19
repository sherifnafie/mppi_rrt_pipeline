"""
Plain RRT* - RRT with Rewiring Optimization
============================================
RRT* implementation with:
- Single tree (not bidirectional)
- Rewiring for path optimization
- No informed/ellipsoid sampling
- Uniform random sampling (with optional goal bias)

This provides asymptotically optimal paths, unlike plain RRT.
"""
import math
import mujoco
import numpy as np
import logging
from typing import Optional, Callable, List
from scipy.spatial import KDTree

logger = logging.getLogger("RRTStar")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(h)

IGNORED_COLLISION_BODIES = {"world", "floor", "ground", "base_platform", "ground_plane", "base", "base_link", "link_base"}
IGNORED_COLLISION_GEOMS = {"floor", "ground", "groundplane", "ground_plane"}


class PlainRRTStar:
    """
    Plain RRT* planner for mobile base navigation.
    Single tree with rewiring for asymptotically optimal paths.
    No bidirectional search, no informed sampling.
    """

    def __init__(
        self,
        model,
        step_size: float = 0.20,
        max_iterations: int = 10000,
        goal_tolerance: float = 0.2,
        max_nodes: int = 15000,
        seed: Optional[int] = None,
        callback: Optional[Callable] = None,
    ):
        """
        Initialize the RRT* planner.

        Args:
            model: MuJoCo model
            step_size: Maximum extension distance per iteration
            max_iterations: Maximum planning iterations
            goal_tolerance: Distance threshold to consider goal reached
            max_nodes: Maximum number of tree nodes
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
        self.gamma_rrt_star = 5.0
        self.min_rrt_star_nodes = 100
        self._yaw_weight = 0.3

        # Early termination parameters
        self._stall_threshold = 5000
        self._min_improvement = 0.005

        # MuJoCo collision detection setup
        self._base_body_id = self._find_base_body_id()
        self._robot_body_ids = self._collect_robot_body_ids(self._base_body_id)
        self._collision_data = mujoco.MjData(self.model)
        self._qpos_template = np.zeros(self.model.nq)
        self.tucked_arm_pose = self._load_tucked_pose_from_model()

        # Single tree storage
        self.nodes = np.zeros((self.max_nodes, 3))
        self.parents = np.full(self.max_nodes, -1, dtype=int)
        self.costs = np.full(self.max_nodes, np.inf)
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 0
        self.goal_nodes = []  # Track all nodes that reached goal

        # KD-tree for nearest neighbor
        self._kdtree = None
        self._kdtree_size = 0
        self._kdtree_rebuild_interval = 50

        # For compatibility with visualization (dummy tree B)
        self._nodes_b = np.zeros((1, 3))
        self._node_count_b = 0
        self._connected = False

        # Ellipsoid parameters for visualization compatibility
        self.ellipsoid_center = None
        self.ellipsoid_c_best = np.inf
        self.ellipsoid_c_min = 0.0
        self.ellipsoid_angle = 0.0

    def plan(self, start_base, goal_base, start_qpos=None, goal_qpos=None, callback=None):
        """
        Plan a path from start to goal using RRT*.
        Continues optimizing until max iterations or stall.
        """
        if callback:
            self.callback = callback

        start = self._sanitize_state(start_base)
        goal = self._sanitize_state(goal_base)
        self._set_qpos_template(start_qpos)

        logger.info(f"Starting RRT* planning...")
        logger.info(f"  Start: {start}")
        logger.info(f"  Goal: {goal}")
        logger.info(f"  Max iterations: {self.max_iterations}")

        # Check for direct path first
        if self._collision_free(start, goal):
            logger.info("Direct path is collision-free")
            dense = self._densify_two_points(start, goal, spacing=0.005)
            return [{"base": s} for s in dense]

        # Reset tree
        self._reset_tree(start)

        # Store goal for visualization compatibility
        self._nodes_b[0] = goal
        self._node_count_b = 1

        # Initialize ellipsoid parameters for visualization
        c_min = np.linalg.norm(goal[:2] - start[:2])
        self.ellipsoid_center = (start[:2] + goal[:2]) / 2.0
        self.ellipsoid_c_min = c_min
        dir_xy = goal[:2] - start[:2]
        self.ellipsoid_angle = np.arctan2(dir_xy[1], dir_xy[0]) if np.linalg.norm(dir_xy) > 1e-6 else 0.0

        prev_best_cost = np.inf
        stall_iterations = 0

        for i in range(self.max_iterations):
            if self.node_count >= self.max_nodes:
                logger.info(f"Reached max nodes ({self.max_nodes})")
                break

            # Sample random configuration (uniform)
            x_rand = self._sample_random(start, goal)

            # Find nearest node in tree
            nearest_idx = self._nearest(x_rand)
            x_nearest = self.nodes[nearest_idx]

            # Steer towards sample
            x_new = self._steer(x_nearest, x_rand)

            # Check collision and extend with RRT* rewiring
            if self._collision_free(x_nearest, x_new):
                new_idx = self.node_count
                self.nodes[new_idx] = x_new
                self.children[new_idx] = []

                # Find near nodes for RRT*
                near_indices = self._near(x_new, new_idx)

                # Choose best parent (RRT* optimization)
                parent_idx, new_cost = self._choose_parent(x_new, nearest_idx, near_indices)

                self.parents[new_idx] = parent_idx
                self.costs[new_idx] = new_cost
                self.children[parent_idx].append(new_idx)
                self.node_count += 1

                # Rewire tree through new node (RRT* optimization)
                self._rewire(new_idx, near_indices)

                # Check if goal reached
                if np.linalg.norm(x_new[:2] - goal[:2]) <= self.goal_tolerance:
                    if self._collision_free(x_new, goal):
                        goal_cost = self.costs[new_idx] + self._distance(x_new, goal)
                        if goal_cost < self._get_best_cost():
                            # Add goal node
                            g_idx = self.node_count
                            if g_idx < self.max_nodes:
                                self.nodes[g_idx] = goal
                                self.costs[g_idx] = goal_cost
                                self.parents[g_idx] = new_idx
                                self.children[g_idx] = []
                                self.children[new_idx].append(g_idx)
                                self.node_count += 1
                                self.goal_nodes.append(g_idx)
                                self._connected = True
                                logger.info(f"Goal reached at iteration {i+1}! Cost={goal_cost:.3f}")

            # Track convergence
            c_best = self._get_best_cost()
            self.ellipsoid_c_best = c_best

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

            # Progress logging
            if (i + 1) % 500 == 0:
                c_best = self._get_best_cost()
                status = "FOUND" if self.goal_nodes else "searching"
                gap_str = f", gap={((c_best - c_min) / c_min * 100):.1f}%" if np.isfinite(c_best) and c_min > 0 else ""
                logger.info(f"Iteration {i+1}/{self.max_iterations}: {self.node_count} nodes, "
                           f"status={status}, cost={c_best:.3f}{gap_str}")

            # Visualization callback
            if self.callback is not None and i % 25 == 0:
                self.callback(self)

        if not self.goal_nodes:
            logger.warning("Failed to find path to goal")
            return None

        logger.info(f"Planning complete: {self.node_count} nodes")

        # Extract best path
        path = self._extract_best_path(goal)

        # Basic smoothing
        smoothed = self._smooth_path(path)
        logger.info(f"Path: {len(path)} waypoints -> {len(smoothed)} after smoothing")

        # Densify with linear interpolation
        dense = self._densify_path(smoothed, spacing=0.005)
        logger.info(f"Path: {len(smoothed)} waypoints -> {len(dense)} after densification")

        return [{"base": s} for s in dense]

    def _reset_tree(self, start):
        """Reset tree to initial state."""
        self.nodes[0] = start
        self.parents[0] = -1
        self.costs[0] = 0.0
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 1
        self.goal_nodes = []
        self._kdtree = None
        self._kdtree_size = 0
        self._connected = False

    def _sample_random(self, start, goal):
        """Sample random configuration in workspace (uniform)."""
        margin = 9.0
        low = np.minimum(start, goal) - margin
        high = np.maximum(start, goal) + margin
        low[2], high[2] = -np.pi, np.pi
        return self.rng.uniform(low, high)

    def _nearest(self, x):
        """Find nearest node in tree."""
        n = self.node_count
        if n < 30:
            dists = [self._distance(self.nodes[j], x) for j in range(n)]
            return int(np.argmin(dists))

        if self._kdtree is None or n - self._kdtree_size >= self._kdtree_rebuild_interval:
            self._kdtree = KDTree(self._metric_points(self.nodes[:n]))
            self._kdtree_size = n

        _, idx = self._kdtree.query(self._metric_point(x))
        return int(idx)

    def _near(self, x, exclude_idx):
        """Find nodes within RRT* radius of x."""
        n = self.node_count
        if n < self.min_rrt_star_nodes:
            return [j for j in range(n) if j != exclude_idx]

        # RRT* radius formula
        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / 3.0)

        if self._kdtree is not None and self._kdtree_size > 0:
            near_indices = self._kdtree.query_ball_point(self._metric_point(x), radius)
            near_indices = [i for i in near_indices if i < n and i != exclude_idx]
        else:
            near_indices = [j for j in range(n) if j != exclude_idx and self._distance(self.nodes[j], x) <= radius]

        # Limit to prevent excessive computation
        if len(near_indices) > 30:
            dists = [self._distance(self.nodes[i], x) for i in near_indices]
            near_indices = [near_indices[i] for i in np.argsort(dists)[:30]]

        return near_indices

    def _choose_parent(self, new_state, nearest_idx, near_indices):
        """Choose best parent from near nodes (RRT* optimization)."""
        best_parent = nearest_idx
        min_cost = self.costs[nearest_idx] + self._distance(self.nodes[nearest_idx], new_state)

        for idx in near_indices:
            c = self.costs[idx] + self._distance(self.nodes[idx], new_state)
            if c < min_cost and self._collision_free(self.nodes[idx], new_state):
                best_parent, min_cost = idx, c

        return best_parent, min_cost

    def _rewire(self, new_idx, near_indices):
        """Rewire tree through new node if it provides shorter paths (RRT* optimization)."""
        new_state = self.nodes[new_idx]
        new_cost = self.costs[new_idx]

        for idx in near_indices:
            if idx == self.parents[new_idx]:
                continue
            potential_cost = new_cost + self._distance(new_state, self.nodes[idx])
            if potential_cost < self.costs[idx] and self._collision_free(new_state, self.nodes[idx]):
                # Remove from old parent's children
                old_parent = self.parents[idx]
                if old_parent >= 0 and idx in self.children[old_parent]:
                    self.children[old_parent].remove(idx)
                # Rewire
                self.parents[idx] = new_idx
                self.children[new_idx].append(idx)
                # Propagate cost changes
                self._propagate_costs(idx)

    def _propagate_costs(self, idx):
        """Propagate cost changes through subtree."""
        stack = [idx]
        while stack:
            curr = stack.pop()
            parent = self.parents[curr]
            if parent >= 0:
                self.costs[curr] = self.costs[parent] + self._distance(self.nodes[parent], self.nodes[curr])
            stack.extend(self.children[curr])

    def _get_best_cost(self):
        """Get cost of best solution found so far."""
        if not self.goal_nodes:
            return np.inf
        return min(self.costs[idx] for idx in self.goal_nodes)

    def _steer(self, x_from, x_to):
        """Steer from x_from towards x_to with step size limit."""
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

    def _state_ok(self, state):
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

            return False
        return True

    def _extract_best_path(self, goal):
        """Extract best path from tree."""
        if not self.goal_nodes:
            return None

        best_idx = min(self.goal_nodes, key=lambda idx: self.costs[idx])

        path = []
        idx = best_idx
        while idx >= 0:
            path.append(self.nodes[idx].copy())
            idx = self.parents[idx]

        path.reverse()
        return np.array(path)

    def _smooth_path(self, path, max_iterations=50):
        """Smooth path using shortcutting."""
        if path is None or len(path) <= 2:
            return path

        smoothed = path.copy()

        for _ in range(max_iterations):
            improved = False
            i = 0
            while i < len(smoothed) - 2:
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

        return smoothed

    def _densify_path(self, path, spacing=0.05):
        """Densify path with linear interpolation."""
        if path is None or len(path) <= 1:
            return path

        # Unwrap yaw for continuous interpolation
        path_continuous = path.copy()
        path_continuous[:, 2] = self._unwrap_angles(path[:, 2])

        dense_points = []
        for i in range(len(path_continuous) - 1):
            p0 = path_continuous[i]
            p1 = path_continuous[i + 1]

            segment_length = np.linalg.norm(p1[:2] - p0[:2])
            num_points = max(2, int(segment_length / spacing) + 1)

            if i < len(path_continuous) - 2:
                t_values = np.linspace(0, 1, num_points)[:-1]
            else:
                t_values = np.linspace(0, 1, num_points)

            for t in t_values:
                point = p0 + t * (p1 - p0)
                dense_points.append(point)

        return np.array(dense_points)

    def _densify_two_points(self, start, goal, spacing):
        """Densify between two points."""
        start = np.array(start)
        goal = np.array(goal)

        dist = np.linalg.norm(goal[:2] - start[:2])
        num_points = max(2, int(dist / spacing) + 1)

        yaw_diff = self._wrap(goal[2] - start[2])

        dense = []
        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0
            x = start[0] + t * (goal[0] - start[0])
            y = start[1] + t * (goal[1] - start[1])
            yaw = start[2] + t * yaw_diff
            dense.append([x, y, yaw])

        return np.array(dense)

    def _unwrap_angles(self, angles):
        """Unwrap angles to make them continuous."""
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
