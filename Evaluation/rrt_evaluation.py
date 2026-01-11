"""
RRT Evaluation Script
Evaluates success rate and path cost vs. planning time budget for Informed RRT*.
Tests planning from start to serving_position3 in bartender_scene_v2.xml.
"""
import os
import sys
import time
import math
import numpy as np
import matplotlib.pyplot as plt
import yaml
import mujoco
from typing import Optional, List, Tuple
from scipy.spatial import KDTree

# Add project root to path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ============================================================================
# Time-Budgeted Informed RRT* (adapted from planners/controllers/rrt/informed_rrt_star.py)
# ============================================================================

IGNORED_COLLISION_BODIES = {"world", "floor", "ground", "base_platform", "ground_plane", "base", "base_link", "link_base"}
IGNORED_COLLISION_GEOMS = {"floor", "ground", "groundplane", "ground_plane"}


class TimeBudgetedRRT:
    """
    Informed RRT* planner with time budget instead of iteration limit.
    Optimized for evaluation - no visualization callbacks or debug plotting.
    """

    def __init__(
        self,
        model,
        step_size: float = 0.4,
        goal_sample_rate: float = 0.15,
        goal_tolerance: float = 0.2,
        max_nodes: int = 15000,
        seed: Optional[int] = None,
    ):
        self.model = model
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.goal_tolerance = goal_tolerance
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)

        # RRT* parameters
        self.gamma_rrt_star = 5.0
        self.min_rrt_star_nodes = 30
        self._stall_threshold = 500
        self._min_improvement = 0.005

        # MuJoCo collision detection setup
        self._base_body_id = self._find_base_body_id()
        self._robot_body_ids = self._collect_robot_body_ids(self._base_body_id)
        self._collision_data = mujoco.MjData(self.model)
        self._qpos_template = np.zeros(self.model.nq)
        self.tucked_arm_pose = self._load_tucked_pose_from_model()

        # Tree storage (from start)
        self.nodes = np.zeros((self.max_nodes, 3))
        self.costs = np.full(self.max_nodes, np.inf)
        self.parents = np.full(self.max_nodes, -1, dtype=int)
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 0
        self.goal_nodes = []

        # Tree B (from goal) for bidirectional
        self._nodes_b = np.zeros((self.max_nodes, 3))
        self._costs_b = np.full(self.max_nodes, np.inf)
        self._parents_b = np.full(self.max_nodes, -1, dtype=int)
        self._children_b = [[] for _ in range(self.max_nodes)]
        self._node_count_b = 0

        # Connection tracking
        self._connected = False
        self._connection_idx_a = -1
        self._connection_idx_b = -1
        self._best_path_cost = np.inf

        # KD-trees
        self._kdtree_a = None
        self._kdtree_b = None
        self._kdtree_size_a = 0
        self._kdtree_size_b = 0
        self._kdtree_rebuild_interval = 50

        # Stats for evaluation
        self.iterations_run = 0

    def plan_with_time_budget(
        self,
        start_base,
        goal_base,
        time_budget: float,
        start_qpos=None
    ) -> Tuple[Optional[List[dict]], float, int]:
        """
        Plan a path with a fixed time budget.

        Args:
            start_base: Start configuration (x, y, yaw)
            goal_base: Goal configuration (x, y, yaw)
            time_budget: Maximum planning time in seconds
            start_qpos: Full start qpos for collision checking

        Returns:
            Tuple of (path, cost, iterations)
            - path: List of waypoint dicts with 'base' key, or None if failed
            - cost: Path cost (inf if no path found)
            - iterations: Number of iterations completed
        """
        start = self._sanitize_state(start_base)
        goal = self._sanitize_state(goal_base)
        self._set_qpos_template(start_qpos)

        # Check for direct path first
        if self._collision_free(start, goal):
            dense = self._densify_two_points(start, goal, spacing=0.05)
            path = [{"base": s} for s in dense]
            cost = np.linalg.norm(goal[:2] - start[:2])
            return path, cost, 0

        # Reset trees
        self._reset_trees(start, goal)

        c_min = np.linalg.norm(goal[:2] - start[:2])
        prev_best_cost = np.inf
        stall_iterations = 0

        start_time = time.perf_counter()
        iteration = 0

        while True:
            # Check time budget
            elapsed = time.perf_counter() - start_time
            if elapsed >= time_budget:
                break

            # Check node limit
            total_nodes = self.node_count + self._node_count_b
            if total_nodes >= self.max_nodes * 2 - 100:
                break

            iteration += 1

            # Phase 1: Bidirectional growth until connected
            if not self._connected:
                tree_b_struggling = self.node_count > self._node_count_b * 3

                if tree_b_struggling and iteration % 3 != 0:
                    self._grow_tree_b(start, goal)
                elif iteration % 2 == 0:
                    self._grow_tree_a(start, goal)
                else:
                    self._grow_tree_b(start, goal)

                # Try to connect
                if self.node_count > 0 and self._node_count_b > 0:
                    self._try_connect_trees()
                    if self.node_count > 50 and self._node_count_b > 3:
                        self._try_connect_trees()

                if self._connected:
                    self._best_path_cost = self._compute_connected_path_cost()
            else:
                # Phase 2: Informed optimization
                c_best = self._get_best_cost()

                if np.isfinite(c_best):
                    if prev_best_cost - c_best > self._min_improvement * prev_best_cost:
                        stall_iterations = 0
                        prev_best_cost = c_best
                    else:
                        stall_iterations += 1

                    if stall_iterations >= self._stall_threshold:
                        break

                self._grow_tree_informed(start, goal, c_best, c_min)

        self.iterations_run = iteration

        # Extract path
        path = self._extract_best_path(goal)
        if path is None or len(path) < 2:
            return None, np.inf, iteration

        # Smooth path
        smoothed = self._smooth_path(path)
        dense = self._densify_path_cubic(smoothed, spacing=0.05)

        result = [{"base": s} for s in dense]
        cost = self._get_best_cost()

        return result, cost, iteration

    def _reset_trees(self, start, goal):
        """Reset both trees."""
        self.nodes[0] = start
        self.costs[0] = 0.0
        self.parents[0] = -1
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 1
        self.goal_nodes = []

        self._nodes_b[0] = goal
        self._costs_b[0] = 0.0
        self._parents_b[0] = -1
        self._children_b = [[] for _ in range(self.max_nodes)]
        self._node_count_b = 1

        self._connected = False
        self._connection_idx_a = -1
        self._connection_idx_b = -1
        self._best_path_cost = np.inf

        self._kdtree_a = None
        self._kdtree_b = None
        self._kdtree_size_a = 0
        self._kdtree_size_b = 0

    def _grow_tree_a(self, start, goal):
        if self.node_count >= self.max_nodes:
            return

        r = self.rng.random()
        if r < 0.10:
            x_rand = goal.copy()
        elif r < 0.25 and self._node_count_b > 0:
            idx = self.rng.integers(0, self._node_count_b)
            x_rand = self._nodes_b[idx].copy()
        elif r < 0.40:
            t = self.rng.uniform(0, 1)
            x_rand = start + t * (goal - start)
            perp = np.array([-(goal[1]-start[1]), goal[0]-start[0], 0])
            if np.linalg.norm(perp[:2]) > 1e-6:
                perp = perp / np.linalg.norm(perp[:2]) * self.rng.uniform(-0.5, 0.5)
                x_rand[:2] += perp[:2]
            x_rand[2] = self._wrap(x_rand[2])
        else:
            margin = 3.0
            low = np.minimum(start, goal) - margin
            high = np.maximum(start, goal) + margin
            low[2], high[2] = -np.pi, np.pi
            x_rand = self.rng.uniform(low, high)

        self._extend_tree_a(x_rand)

    def _grow_tree_b(self, start, goal):
        if self._node_count_b >= self.max_nodes:
            return

        r = self.rng.random()
        if r < 0.10:
            x_rand = start.copy()
        elif r < 0.25 and self.node_count > 0:
            idx = self.rng.integers(0, self.node_count)
            x_rand = self.nodes[idx].copy()
        elif r < 0.40:
            t = self.rng.uniform(0, 1)
            x_rand = goal + t * (start - goal)
            perp = np.array([-(start[1]-goal[1]), start[0]-goal[0], 0])
            if np.linalg.norm(perp[:2]) > 1e-6:
                perp = perp / np.linalg.norm(perp[:2]) * self.rng.uniform(-0.5, 0.5)
                x_rand[:2] += perp[:2]
            x_rand[2] = self._wrap(x_rand[2])
        else:
            margin = 3.0
            low = np.minimum(start, goal) - margin
            high = np.maximum(start, goal) + margin
            low[2], high[2] = -np.pi, np.pi
            x_rand = self.rng.uniform(low, high)

        self._extend_tree_b(x_rand)

    def _extend_tree_a(self, x_rand):
        nearest_idx = self._nearest_a(x_rand)
        x_nearest = self.nodes[nearest_idx]
        x_new = self._steer(x_nearest, x_rand)

        if self._collision_free(x_nearest, x_new):
            new_idx = self.node_count
            self.nodes[new_idx] = x_new
            self.children[new_idx] = []

            near_indices = self._near_a(x_new, new_idx)
            parent_idx, new_cost = self._choose_parent_a(x_new, nearest_idx, near_indices)

            self.parents[new_idx] = parent_idx
            self.costs[new_idx] = new_cost
            self.children[parent_idx].append(new_idx)
            self.node_count += 1

            self._rewire_a(new_idx, near_indices)

    def _extend_tree_b(self, x_rand):
        nearest_idx = self._nearest_b(x_rand)
        x_nearest = self._nodes_b[nearest_idx]
        x_new = self._steer(x_nearest, x_rand)

        if self._collision_free(x_nearest, x_new):
            self._add_node_to_tree_b(x_new, nearest_idx)
            return True

        for scale in [0.5, 0.25, 0.1]:
            diff = x_new - x_nearest
            x_try = x_nearest + diff * scale
            x_try[2] = self._wrap(x_try[2])
            if self._collision_free(x_nearest, x_try):
                self._add_node_to_tree_b(x_try, nearest_idx)
                return True

        return False

    def _add_node_to_tree_b(self, x_new, nearest_idx):
        new_idx = self._node_count_b
        self._nodes_b[new_idx] = x_new
        self._children_b[new_idx] = []

        near_indices = self._near_b(x_new, new_idx)
        parent_idx, new_cost = self._choose_parent_b(x_new, nearest_idx, near_indices)

        self._parents_b[new_idx] = parent_idx
        self._costs_b[new_idx] = new_cost
        self._children_b[parent_idx].append(new_idx)
        self._node_count_b += 1

        self._rewire_b(new_idx, near_indices)

    def _try_connect_trees(self):
        if self.node_count == 0 or self._node_count_b == 0:
            return

        for i in range(max(0, self.node_count - 5), self.node_count):
            node_a = self.nodes[i]
            nearest_b = self._nearest_b(node_a)
            node_b = self._nodes_b[nearest_b]

            dist = np.linalg.norm(node_a[:2] - node_b[:2])
            if dist < self.goal_tolerance:
                if self._collision_free(node_a, node_b):
                    cost = self.costs[i] + self._costs_b[nearest_b] + self._distance(node_a, node_b)
                    if cost < self._best_path_cost:
                        self._connected = True
                        self._connection_idx_a = i
                        self._connection_idx_b = nearest_b
                        self._best_path_cost = cost
                        self._merge_trees_at_connection()
                        return

    def _merge_trees_at_connection(self):
        if not self._connected:
            return

        path_b = []
        idx = self._connection_idx_b
        while idx >= 0:
            path_b.append(self._nodes_b[idx].copy())
            idx = self._parents_b[idx]

        parent_in_a = self._connection_idx_a
        for i, node in enumerate(path_b):
            if i == 0:
                continue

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

        if self.node_count > 0:
            self.goal_nodes.append(self.node_count - 1)

    def _grow_tree_informed(self, start, goal, c_best, c_min):
        if self.node_count >= self.max_nodes:
            return

        r = self.rng.random()
        if r < 0.3:
            t = self.rng.uniform(0, 1)
            x_rand = start + t * (goal - start)
            perp = np.array([-(goal[1]-start[1]), goal[0]-start[0], 0])
            if np.linalg.norm(perp[:2]) > 1e-6:
                perp = perp / np.linalg.norm(perp[:2]) * self.rng.uniform(-0.3, 0.3)
                x_rand[:2] += perp[:2]
            x_rand[2] = self._wrap(start[2] + t * self._wrap(goal[2] - start[2]) + self.rng.uniform(-0.2, 0.2))
        else:
            x_rand = self._sample_ellipsoid(start, goal, c_best, c_min)

        self._extend_tree_a(x_rand)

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
        if not self._connected:
            return np.inf
        return self.costs[self._connection_idx_a] + self._costs_b[self._connection_idx_b]

    def _get_best_cost(self):
        if not self.goal_nodes:
            return self._best_path_cost if self._connected else np.inf
        return min(self.costs[idx] for idx in self.goal_nodes)

    def _sample_ellipsoid(self, start, goal, c_best, c_min):
        if c_best < c_min * 1.01:
            c_best = c_min * 1.01

        center_xy = (start[:2] + goal[:2]) / 2.0
        a = c_best / 2.0
        c = c_min / 2.0
        b = np.sqrt(max(a**2 - c**2, 1e-6))

        r = np.sqrt(self.rng.uniform(0, 1))
        angle = self.rng.uniform(0, 2 * np.pi)
        x_unit = np.array([r * np.cos(angle), r * np.sin(angle)])

        x_ellipse = np.array([a * x_unit[0], b * x_unit[1]])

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

        xy = center_xy + x_rotated

        theta_start = start[2]
        theta_goal = goal[2]
        theta_diff = self._wrap(theta_goal - theta_start)
        t = self.rng.uniform(0, 1)
        theta = self._wrap(theta_start + t * theta_diff + self.rng.uniform(-0.3, 0.3))

        return np.array([xy[0], xy[1], theta])

    # Tree A operations
    def _nearest_a(self, x):
        n = self.node_count
        if n < 30:
            dists = [self._distance(self.nodes[j], x) for j in range(n)]
            return int(np.argmin(dists))

        if self._kdtree_a is None or n - self._kdtree_size_a >= self._kdtree_rebuild_interval:
            self._kdtree_a = KDTree(self.nodes[:n, :2])
            self._kdtree_size_a = n

        _, idx = self._kdtree_a.query(x[:2])
        return int(idx)

    def _near_a(self, x, exclude_idx):
        n = self.node_count
        if n < self.min_rrt_star_nodes:
            return [j for j in range(n) if j != exclude_idx]

        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / 3.0)

        if self._kdtree_a is not None and self._kdtree_size_a > 0:
            near_indices = self._kdtree_a.query_ball_point(x[:2], radius)
            near_indices = [i for i in near_indices if i < n and i != exclude_idx]
        else:
            near_indices = [j for j in range(n) if j != exclude_idx and self._distance(self.nodes[j], x) <= radius]

        if len(near_indices) > 30:
            dists = [self._distance(self.nodes[i], x) for i in near_indices]
            near_indices = [near_indices[i] for i in np.argsort(dists)[:30]]

        return near_indices

    def _choose_parent_a(self, new_state, nearest_idx, near_indices):
        best_parent = nearest_idx
        min_cost = self.costs[nearest_idx] + self._distance(self.nodes[nearest_idx], new_state)

        for idx in near_indices:
            c = self.costs[idx] + self._distance(self.nodes[idx], new_state)
            if c < min_cost and self._collision_free(self.nodes[idx], new_state):
                best_parent, min_cost = idx, c

        return best_parent, min_cost

    def _rewire_a(self, new_idx, near_indices):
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
        stack = [idx]
        while stack:
            curr = stack.pop()
            parent = self.parents[curr]
            if parent >= 0:
                self.costs[curr] = self.costs[parent] + self._distance(self.nodes[parent], self.nodes[curr])
            stack.extend(self.children[curr])

    # Tree B operations
    def _nearest_b(self, x):
        n = self._node_count_b
        if n < 30:
            dists = [self._distance(self._nodes_b[j], x) for j in range(n)]
            return int(np.argmin(dists))

        if self._kdtree_b is None or n - self._kdtree_size_b >= self._kdtree_rebuild_interval:
            self._kdtree_b = KDTree(self._nodes_b[:n, :2])
            self._kdtree_size_b = n

        _, idx = self._kdtree_b.query(x[:2])
        return int(idx)

    def _near_b(self, x, exclude_idx):
        n = self._node_count_b
        if n < self.min_rrt_star_nodes:
            return [j for j in range(n) if j != exclude_idx]

        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / 3.0)

        if self._kdtree_b is not None and self._kdtree_size_b > 0:
            near_indices = self._kdtree_b.query_ball_point(x[:2], radius)
            near_indices = [i for i in near_indices if i < n and i != exclude_idx]
        else:
            near_indices = [j for j in range(n) if j != exclude_idx and self._distance(self._nodes_b[j], x) <= radius]

        if len(near_indices) > 30:
            dists = [self._distance(self._nodes_b[i], x) for i in near_indices]
            near_indices = [near_indices[i] for i in np.argsort(dists)[:30]]

        return near_indices

    def _choose_parent_b(self, new_state, nearest_idx, near_indices):
        best_parent = nearest_idx
        min_cost = self._costs_b[nearest_idx] + self._distance(self._nodes_b[nearest_idx], new_state)

        for idx in near_indices:
            c = self._costs_b[idx] + self._distance(self._nodes_b[idx], new_state)
            if c < min_cost and self._collision_free(self._nodes_b[idx], new_state):
                best_parent, min_cost = idx, c

        return best_parent, min_cost

    def _rewire_b(self, new_idx, near_indices):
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
        stack = [idx]
        while stack:
            curr = stack.pop()
            parent = self._parents_b[curr]
            if parent >= 0:
                self._costs_b[curr] = self._costs_b[parent] + self._distance(self._nodes_b[parent], self._nodes_b[curr])
            stack.extend(self._children_b[curr])

    # Common utilities
    def _steer(self, x_from, x_to):
        diff = x_to - x_from
        diff[2] = self._wrap(diff[2])
        dist = np.linalg.norm(diff[:2])
        if dist > self.step_size:
            diff[:2] = (diff[:2] / dist) * self.step_size
        result = x_from + diff
        result[2] = self._wrap(result[2])
        return result

    def _distance(self, a, b):
        pos_dist = np.linalg.norm(a[:2] - b[:2])
        yaw_dist = abs(self._wrap(b[2] - a[2]))
        return math.hypot(pos_dist, 0.3 * yaw_dist)

    def _collision_free(self, a, b):
        dist = np.linalg.norm(a[:2] - b[:2])
        steps = max(2, int(dist / 0.05))

        for i in range(steps + 1):
            t = i / steps
            state = a + t * (b - a)
            state[2] = self._wrap(a[2] + t * self._wrap(b[2] - a[2]))
            if not self._state_ok(state):
                return False
        return True

    def _state_ok(self, state):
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

    def _extract_best_path(self, _goal):
        """Extract best path. _goal param kept for API compatibility."""
        if not self.goal_nodes:
            return None

        best_idx = min(self.goal_nodes, key=lambda idx: self.costs[idx])
        idx = best_idx

        path = []
        while idx >= 0:
            path.append(self.nodes[idx].copy())
            idx = self.parents[idx]

        path.reverse()
        return np.array(path)

    def _smooth_path(self, path, max_iterations=50):
        if len(path) <= 2:
            return self._smooth_yaw(path)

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

        if len(smoothed) > 2 and self._collision_free(smoothed[0], smoothed[-1]):
            smoothed = np.vstack([smoothed[0:1], smoothed[-1:]])

        return self._smooth_yaw(smoothed)

    def _smooth_yaw(self, path):
        if len(path) <= 1:
            return path

        smoothed = path.copy()
        n = len(smoothed)
        start_yaw = smoothed[0][2]
        goal_yaw = smoothed[-1][2]
        yaw_diff = self._wrap(goal_yaw - start_yaw)

        for i in range(1, n - 1):
            t = i / (n - 1)
            smoothed[i][2] = self._wrap(start_yaw + t * yaw_diff)

        for i in range(len(smoothed) - 1):
            if not self._collision_free(smoothed[i], smoothed[i + 1]):
                return path

        return smoothed

    def _densify_path_cubic(self, path, spacing=0.05):
        if len(path) <= 1:
            return path

        path = np.array(path)
        n = len(path)

        if n == 2:
            return self._densify_two_points(path[0], path[1], spacing)

        path_continuous = path.copy()
        path_continuous[:, 2] = self._unwrap_angles(path[:, 2])

        tangents = np.zeros_like(path_continuous)

        for i in range(1, n - 1):
            tangents[i] = 0.5 * (path_continuous[i + 1] - path_continuous[i - 1])

        tangents[0] = path_continuous[1] - path_continuous[0]
        tangents[-1] = path_continuous[-1] - path_continuous[-2]

        dense_points = []

        for i in range(n - 1):
            p0 = path_continuous[i]
            p1 = path_continuous[i + 1]
            m0 = tangents[i]
            m1 = tangents[i + 1]

            segment_length = np.linalg.norm(p1[:2] - p0[:2])
            num_segment_points = max(2, int(segment_length / spacing) + 1)

            if i < n - 2:
                t_values = np.linspace(0, 1, num_segment_points)[:-1]
            else:
                t_values = np.linspace(0, 1, num_segment_points)

            for t in t_values:
                t2 = t * t
                t3 = t2 * t
                h00 = 2*t3 - 3*t2 + 1
                h10 = t3 - 2*t2 + t
                h01 = -2*t3 + 3*t2
                h11 = t3 - t2

                point = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
                dense_points.append(point)

        dense_path = np.array(dense_points)
        dense_path[0] = path_continuous[0]
        dense_path[-1, :2] = path_continuous[-1, :2]

        return dense_path

    def _densify_two_points(self, start, goal, spacing):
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
        unwrapped = np.zeros_like(angles)
        unwrapped[0] = angles[0]

        for i in range(1, len(angles)):
            diff = self._wrap(angles[i] - unwrapped[i-1])
            unwrapped[i] = unwrapped[i-1] + diff

        return unwrapped

    def _wrap(self, a):
        return math.atan2(math.sin(a), math.cos(a))

    def _sanitize_state(self, s):
        s = np.array(s).flatten()[:3]
        s[2] = self._wrap(s[2])
        return s

    def _set_qpos_template(self, start_qpos):
        self._qpos_template.fill(0)
        if self.tucked_arm_pose is not None:
            n = min(len(self.tucked_arm_pose), self.model.nq - 3)
            self._qpos_template[3:3+n] = self.tucked_arm_pose[:n]
        elif start_qpos is not None:
            self._qpos_template[:] = start_qpos

    def _find_base_body_id(self):
        for name in ["base_link", "base", "chassis", "base_platform"]:
            try:
                return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            except:
                continue
        return 1

    def _collect_robot_body_ids(self, base_id):
        ids = {base_id}
        for i in range(self.model.nbody):
            if self.model.body_parentid[i] in ids:
                ids.add(i)
        return ids

    def _load_tucked_pose_from_model(self):
        try:
            idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "tucked_arm_pose")
            adr = self.model.numeric_adr[idx]
            return self.model.numeric_data[adr:adr + self.model.numeric_size[idx]]
        except:
            return None


# ============================================================================
# Evaluation Functions
# ============================================================================

def load_goals(config_path: str, scene_name: str) -> dict:
    """Load goal configurations from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    normalized_name = os.path.basename(scene_name)
    if normalized_name not in config["goals"]:
        raise ValueError(f"Scene '{normalized_name}' not found in goal configuration")

    return config["goals"][normalized_name]


def evaluate_single_budget(
    model,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    time_budget: float,
    num_trials: int,
    seed_base: int
) -> Tuple[float, float, float, float]:
    """
    Evaluate a single time budget.

    Returns:
        Tuple of (success_rate, mean_cost, std_cost, mean_iterations)
    """
    start_base = start_qpos[:3]
    goal_base = goal_qpos[:3]

    successes = 0
    costs = []
    iterations = []

    for trial in range(num_trials):
        planner = TimeBudgetedRRT(
            model,
            seed=seed_base + int(time_budget * 10000) + trial
        )

        path, cost, iters = planner.plan_with_time_budget(
            start_base,
            goal_base,
            time_budget,
            start_qpos=start_qpos
        )

        iterations.append(iters)

        if path is not None and np.isfinite(cost):
            successes += 1
            costs.append(cost)

    success_rate = successes / num_trials
    mean_cost = np.mean(costs) if costs else np.inf
    std_cost = np.std(costs) if costs else 0
    mean_iters = np.mean(iterations)

    return success_rate, mean_cost, std_cost, mean_iters


def run_adaptive_evaluation(
    model_path: str,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    t_min: float = 0.01,
    t_max: float = 2.0,
    num_trials: int = 10,
    seed_base: int = 42,
    max_total_points: int = 50,
    initial_points: int = 8,
    refinement_rounds: int = 4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run adaptive RRT evaluation that focuses sampling on interesting regions.

    Strategy:
    1. Coarse initial sweep to find boundaries
    2. Dense sampling where success rate is between 0% and 100%
    3. Dense sampling where cost is still improving (finite and changing)
    4. Skip regions where success=0% or where cost has plateaued

    Args:
        model_path: Path to MuJoCo scene XML
        start_qpos: Full starting qpos
        goal_qpos: Full goal qpos
        t_min: Minimum time budget to test
        t_max: Maximum time budget to test
        num_trials: Number of trials per time budget
        seed_base: Base random seed
        max_total_points: Maximum total sample points
        initial_points: Number of initial coarse samples
        refinement_rounds: Number of refinement iterations

    Returns:
        Tuple of (time_budgets, success_rates, mean_costs, std_costs, mean_iterations)
        Arrays are sorted by time_budgets
    """
    model = mujoco.MjModel.from_xml_path(model_path)

    start_base = start_qpos[:3]
    goal_base = goal_qpos[:3]

    print(f"\n{'='*60}")
    print("ADAPTIVE RRT EVALUATION")
    print(f"{'='*60}")
    print(f"Start: ({start_base[0]:.2f}, {start_base[1]:.2f}, {np.degrees(start_base[2]):.1f} deg)")
    print(f"Goal:  ({goal_base[0]:.2f}, {goal_base[1]:.2f}, {np.degrees(goal_base[2]):.1f} deg)")
    print(f"Direct distance: {np.linalg.norm(goal_base[:2] - start_base[:2]):.2f} m")
    print(f"Time range: [{t_min:.3f}s, {t_max:.3f}s]")
    print(f"Max samples: {max_total_points}, Trials per sample: {num_trials}")
    print(f"{'='*60}\n")

    # Store results: time -> (success_rate, mean_cost, std_cost, mean_iters)
    results = {}

    def eval_and_store(t):
        """Evaluate time budget if not already done."""
        if t in results:
            return results[t]

        sr, mc, sc, mi = evaluate_single_budget(
            model, start_qpos, goal_qpos, t, num_trials, seed_base
        )
        results[t] = (sr, mc, sc, mi)

        # Print progress
        status_char = "." if sr > 0 else "x"
        cost_str = f"{mc:.2f}" if np.isfinite(mc) else "inf"
        print(f"  t={t:.4f}s: SR={sr*100:5.1f}%, cost={cost_str:>6}, iters={mi:.0f} [{status_char * int(sr * 10)}{'x' * int((1-sr) * 10)}]")

        return results[t]

    # =========================================================================
    # Phase 1: Coarse initial sweep
    # =========================================================================
    print(f"Phase 1: Coarse sweep ({initial_points} points)")
    print("-" * 40)

    initial_times = np.logspace(np.log10(t_min), np.log10(t_max), initial_points)
    for t in initial_times:
        eval_and_store(t)

    # =========================================================================
    # Phase 2: Iterative refinement
    # =========================================================================
    for round_num in range(refinement_rounds):
        if len(results) >= max_total_points:
            print(f"\nReached max points ({max_total_points}), stopping refinement")
            break

        print(f"\nPhase 2.{round_num + 1}: Refinement round {round_num + 1}")
        print("-" * 40)

        # Sort current results by time
        sorted_times = sorted(results.keys())
        sorted_results = [results[t] for t in sorted_times]

        # Find intervals that need refinement
        new_points = []

        for i in range(len(sorted_times) - 1):
            if len(results) + len(new_points) >= max_total_points:
                break

            t1, t2 = sorted_times[i], sorted_times[i + 1]
            sr1, mc1, _, _ = sorted_results[i]
            sr2, mc2, _, _ = sorted_results[i + 1]

            # Geometric midpoint (better for log scale)
            t_mid = np.sqrt(t1 * t2)

            # Skip if interval is too small (less than 5% relative difference)
            if (t2 - t1) / t1 < 0.05:
                continue

            needs_refinement = False
            reason = ""

            # Criterion 1: Success rate transition region
            # Refine if success rate is changing and not at extremes
            if sr1 == 0 and sr2 > 0:
                # Found first success boundary - refine to find exact threshold
                needs_refinement = True
                reason = "first_success_boundary"
            elif sr1 < 1 and sr2 == 1:
                # Found 100% success boundary
                needs_refinement = True
                reason = "full_success_boundary"
            elif 0 < sr1 < 1 or 0 < sr2 < 1:
                # In the transition region
                if abs(sr2 - sr1) > 0.1:  # Significant change
                    needs_refinement = True
                    reason = "sr_transition"

            # Criterion 2: Cost improvement region
            # Only care about cost when we have successes
            if sr1 > 0 and sr2 > 0:
                if np.isfinite(mc1) and np.isfinite(mc2):
                    cost_change = abs(mc2 - mc1)
                    cost_change_pct = cost_change / max(mc1, mc2) * 100

                    # Refine if cost is changing by more than 2%
                    if cost_change_pct > 2:
                        needs_refinement = True
                        reason = f"cost_change_{cost_change_pct:.1f}%"

            # Criterion 3: First finite cost region
            if np.isinf(mc1) and np.isfinite(mc2):
                needs_refinement = True
                reason = "first_finite_cost"

            if needs_refinement:
                new_points.append((t_mid, reason))

        if not new_points:
            print("  No more refinement needed")
            break

        print(f"  Adding {len(new_points)} new sample points:")
        for t, reason in new_points:
            print(f"    {reason}: ", end="")
            eval_and_store(t)

    # =========================================================================
    # Compile final results
    # =========================================================================
    sorted_times = np.array(sorted(results.keys()))
    n = len(sorted_times)

    success_rates = np.zeros(n)
    mean_costs = np.zeros(n)
    std_costs = np.zeros(n)
    mean_iterations = np.zeros(n)

    for i, t in enumerate(sorted_times):
        sr, mc, sc, mi = results[t]
        success_rates[i] = sr
        mean_costs[i] = mc
        std_costs[i] = sc
        mean_iterations[i] = mi

    print(f"\n{'='*60}")
    print(f"Evaluation complete: {n} sample points")
    print(f"{'='*60}")

    return sorted_times, success_rates, mean_costs, std_costs, mean_iterations


def run_evaluation(
    model_path: str,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    time_budgets: np.ndarray,
    num_trials: int = 10,
    seed_base: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run RRT evaluation over fixed time budgets (non-adaptive version).

    Args:
        model_path: Path to MuJoCo scene XML
        start_qpos: Full starting qpos
        goal_qpos: Full goal qpos
        time_budgets: Array of time budgets to test (in seconds)
        num_trials: Number of trials per time budget
        seed_base: Base random seed for reproducibility

    Returns:
        Tuple of (success_rates, mean_costs, std_costs, mean_iterations)
    """
    model = mujoco.MjModel.from_xml_path(model_path)

    start_base = start_qpos[:3]
    goal_base = goal_qpos[:3]

    success_rates = np.zeros(len(time_budgets))
    mean_costs = np.zeros(len(time_budgets))
    std_costs = np.zeros(len(time_budgets))
    mean_iterations = np.zeros(len(time_budgets))

    print(f"\nRunning evaluation: {len(time_budgets)} time budgets x {num_trials} trials")
    print(f"Start: ({start_base[0]:.2f}, {start_base[1]:.2f}, {np.degrees(start_base[2]):.1f} deg)")
    print(f"Goal:  ({goal_base[0]:.2f}, {goal_base[1]:.2f}, {np.degrees(goal_base[2]):.1f} deg)")
    print(f"Direct distance: {np.linalg.norm(goal_base[:2] - start_base[:2]):.2f} m\n")

    for i, time_budget in enumerate(time_budgets):
        sr, mc, sc, mi = evaluate_single_budget(
            model, start_qpos, goal_qpos, time_budget, num_trials, seed_base
        )

        success_rates[i] = sr
        mean_costs[i] = mc
        std_costs[i] = sc
        mean_iterations[i] = mi

        print(f"Time budget {time_budget:.3f}s: Success: {sr*100:.0f}%, "
              f"Cost: {mc:.2f} +/- {sc:.2f}, Iters: {mi:.0f}")

    return success_rates, mean_costs, std_costs, mean_iterations


def plot_results(
    time_budgets: np.ndarray,
    success_rates: np.ndarray,
    mean_costs: np.ndarray,
    std_costs: np.ndarray,
    mean_iterations: np.ndarray,
    save_path: str = None
):
    """
    Plot evaluation results with logarithmic time axis.
    Formatted for IEEE conference papers (single column width).

    Args:
        time_budgets: Array of time budgets (seconds)
        success_rates: Success rate per time budget
        mean_costs: Mean path cost per time budget
        std_costs: Std dev of path cost per time budget
        mean_iterations: Mean iterations per time budget (unused but kept for API)
        save_path: Optional path to save figure
    """
    _ = mean_iterations  # Unused but kept for API compatibility

    # IEEE conference format settings
    # Single column width: 3.5 inches, double column: 7.16 inches
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 9,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.linewidth': 0.5,
        'grid.linewidth': 0.3,
        'lines.linewidth': 1.0,
        'lines.markersize': 3,
    })

    # Single column figure: 3.5" wide, ~3" tall for two subplots
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.8), sharex=True)
    fig.subplots_adjust(hspace=0.08)  # Minimal space between subplots

    # Replace inf costs with NaN for plotting
    plot_costs = np.where(np.isinf(mean_costs), np.nan, mean_costs)
    plot_std = np.where(np.isinf(mean_costs), np.nan, std_costs)

    # --- Plot 1: Success Rate vs Time (top) ---
    ax1 = axes[0]
    ax1.semilogx(time_budgets, success_rates * 100, 'b-', linewidth=1.0)
    ax1.fill_between(time_budgets, 0, success_rates * 100, alpha=0.15, color='blue')
    ax1.set_ylabel('Success Rate (%)')
    ax1.set_ylim([-5, 105])
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.3)
    ax1.grid(True, which='minor', alpha=0.2, linewidth=0.2)
    ax1.axhline(y=100, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    ax1.tick_params(axis='x', which='both', labelbottom=False)  # Hide x labels on top plot

    # --- Plot 2: Path Cost vs Time (bottom) ---
    ax2 = axes[1]
    valid_mask = ~np.isnan(plot_costs)
    if np.any(valid_mask):
        ax2.semilogx(time_budgets[valid_mask], plot_costs[valid_mask], 'r-', linewidth=1.0, label='Mean Cost')
        ax2.fill_between(
            time_budgets[valid_mask],
            plot_costs[valid_mask] - plot_std[valid_mask],
            plot_costs[valid_mask] + plot_std[valid_mask],
            alpha=0.15, color='red', label=r'($\pm 1\sigma$)'
        )
    ax2.set_xlabel('Planning Time (s)')
    ax2.set_ylabel('Path Cost (m)')
    ax2.grid(True, which='major', alpha=0.4, linewidth=0.3)
    ax2.grid(True, which='minor', alpha=0.2, linewidth=0.2)
    ax2.legend(loc='upper right', fontsize=6)

    fig.tight_layout()

    if save_path:
        # Save as PDF for vector graphics (preferred for IEEE)
        pdf_path = save_path.replace('.png', '.pdf')
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.02)
        print(f"\nFigure saved to: {pdf_path}")
        # Also save PNG for preview
        fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f"Figure saved to: {save_path}")

    plt.show()

    # Reset to defaults
    plt.rcParams.update(plt.rcParamsDefault)


def main():
    """Main evaluation entry point."""
    # Configuration
    scene_name = "bartender_scene_v2.xml"
    model_path = os.path.join(_project_root, "scenes", scene_name)
    goal_config_path = os.path.join(_project_root, "config", "goals.yaml")

    # Load model and get initial position
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Load goal configuration
    goals = load_goals(goal_config_path, scene_name)
    start_qpos = np.array(goals["serving_position2"]["qpos"], dtype=float)
    goal_qpos = np.array(goals["serving_position1"]["qpos"], dtype=float)

    print("=" * 60)
    print("RRT EVALUATION")
    print("=" * 60)
    print(f"Scene: {scene_name}")
    print(f"Start: serving_position2")
    print(f"Goal: serving_position1")

    # Run ADAPTIVE evaluation
    # This will automatically focus sampling on interesting regions:
    # - Where success rate transitions from 0% to 100%
    # - Where cost is still improving
    time_budgets, success_rates, mean_costs, std_costs, mean_iters = run_adaptive_evaluation(
        model_path=model_path,
        start_qpos=start_qpos,
        goal_qpos=goal_qpos,
        t_min=0.01,           # Minimum time budget
        t_max=2.0,            # Maximum time budget
        num_trials=30,        # Trials per time budget
        seed_base=42,
        max_total_points=40,  # Maximum sample points
        initial_points=8,     # Initial coarse sweep points
        refinement_rounds=5   # Refinement iterations
    )

    # Save results
    results = {
        'time_budgets': time_budgets,
        'success_rates': success_rates,
        'mean_costs': mean_costs,
        'std_costs': std_costs,
        'mean_iterations': mean_iters
    }
    np.savez(os.path.join(_project_root, "Evaluation", "rrt_evaluation_results.npz"), **results)

    # Plot results
    save_path = os.path.join(_project_root, "Evaluation", "rrt_evaluation_plot.png")
    plot_results(time_budgets, success_rates, mean_costs, std_costs, mean_iters, save_path)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
