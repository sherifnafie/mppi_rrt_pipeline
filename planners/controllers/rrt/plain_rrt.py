"""
Plain RRT - Basic Rapidly-exploring Random Tree
===============================================
A simple RRT implementation without optimizations for comparison purposes.

Unlike Informed RRT*:
- Single tree (not bidirectional)
- No rewiring (not RRT*)
- No informed/ellipsoid sampling
- Returns first valid path found (no optimization)

This is the baseline algorithm for comparison with more advanced variants.
"""
import math
import mujoco
import numpy as np
import logging
from typing import Optional, Callable, List
from scipy.spatial import KDTree

logger = logging.getLogger("PlainRRT")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(h)

IGNORED_COLLISION_BODIES = {"world", "floor", "ground", "base_platform", "ground_plane", "base", "base_link", "link_base"}
IGNORED_COLLISION_GEOMS = {"floor", "ground", "groundplane", "ground_plane"}


class PlainRRT:
    """
    Plain RRT planner for mobile base navigation.
    Basic implementation without RRT* rewiring or informed sampling.
    """

    def __init__(
        self,
        model,
        step_size: float = 0.4,
        max_iterations: int = 10000,
        goal_sample_rate: float = 0.10,
        goal_tolerance: float = 0.2,
        max_nodes: int = 15000,
        seed: Optional[int] = None,
        callback: Optional[Callable] = None,
    ):
        """
        Initialize the Plain RRT planner.

        Args:
            model: MuJoCo model
            step_size: Maximum extension distance per iteration
            max_iterations: Maximum planning iterations
            goal_sample_rate: Probability of sampling the goal directly
            goal_tolerance: Distance threshold to consider goal reached
            max_nodes: Maximum number of tree nodes
            seed: Random seed for reproducibility
            callback: Optional visualization callback(planner) called each iteration
        """
        self.model = model
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_sample_rate = goal_sample_rate
        self.goal_tolerance = goal_tolerance
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)
        self.callback = callback

        # MuJoCo collision detection setup
        self._base_body_id = self._find_base_body_id()
        self._robot_body_ids = self._collect_robot_body_ids(self._base_body_id)
        self._collision_data = mujoco.MjData(self.model)
        self._qpos_template = np.zeros(self.model.nq)
        self.tucked_arm_pose = self._load_tucked_pose_from_model()

        # Single tree storage
        self.nodes = np.zeros((self.max_nodes, 3))
        self.parents = np.full(self.max_nodes, -1, dtype=int)
        self.costs = np.full(self.max_nodes, np.inf)  # For path cost tracking
        self.node_count = 0
        self.goal_node_idx = -1  # Index of node that reached goal

        # KD-tree for nearest neighbor
        self._kdtree = None
        self._kdtree_size = 0
        self._kdtree_rebuild_interval = 50

        # For compatibility with visualization (dummy tree B)
        self._nodes_b = np.zeros((1, 3))
        self._node_count_b = 0

    def plan(self, start_base, goal_base, start_qpos=None, goal_qpos=None, callback=None):
        """
        Plan a path from start to goal using plain RRT.
        Returns first valid path found (no optimization).
        """
        if callback:
            self.callback = callback

        start = self._sanitize_state(start_base)
        goal = self._sanitize_state(goal_base)
        self._set_qpos_template(start_qpos)

        logger.info(f"Starting Plain RRT planning...")
        logger.info(f"  Start: {start}")
        logger.info(f"  Goal: {goal}")
        logger.info(f"  Max iterations: {self.max_iterations}")

        # Check for direct path first
        if self._collision_free(start, goal):
            logger.info("Direct path is collision-free")
            dense = self._densify_two_points(start, goal, spacing=0.05)
            return [{"base": s} for s in dense]

        # Reset tree
        self._reset_tree(start)

        # Store goal for visualization compatibility
        self._nodes_b[0] = goal
        self._node_count_b = 1

        for i in range(self.max_iterations):
            if self.node_count >= self.max_nodes:
                logger.info(f"Reached max nodes ({self.max_nodes})")
                break

            # Sample random configuration (with goal bias)
            if self.rng.random() < self.goal_sample_rate:
                x_rand = goal.copy()
            else:
                x_rand = self._sample_random(start, goal)

            # Find nearest node in tree
            nearest_idx = self._nearest(x_rand)
            x_nearest = self.nodes[nearest_idx]

            # Steer towards sample
            x_new = self._steer(x_nearest, x_rand)

            # Check collision and extend
            if self._collision_free(x_nearest, x_new):
                new_idx = self._add_node(x_new, nearest_idx)

                # Check if goal reached
                if np.linalg.norm(x_new[:2] - goal[:2]) <= self.goal_tolerance:
                    if self._collision_free(x_new, goal):
                        # Add goal node
                        goal_idx = self._add_node(goal, new_idx)
                        self.goal_node_idx = goal_idx
                        logger.info(f"Goal reached at iteration {i+1}!")
                        break

            # Progress logging
            if (i + 1) % 500 == 0:
                logger.info(f"Iteration {i+1}/{self.max_iterations}: {self.node_count} nodes")

            # Visualization callback
            if self.callback is not None and i % 25 == 0:
                self.callback(self)

        if self.goal_node_idx < 0:
            logger.warning("Failed to find path to goal")
            return None

        logger.info(f"Planning complete: {self.node_count} nodes")

        # Extract path
        path = self._extract_path()

        # Basic smoothing
        smoothed = self._smooth_path(path)
        logger.info(f"Path: {len(path)} waypoints -> {len(smoothed)} after smoothing")

        # Densify
        dense = self._densify_path(smoothed, spacing=0.05)
        logger.info(f"Path: {len(smoothed)} waypoints -> {len(dense)} after densification")

        return [{"base": s} for s in dense]

    def _reset_tree(self, start):
        """Reset tree to initial state."""
        self.nodes[0] = start
        self.parents[0] = -1
        self.costs[0] = 0.0
        self.node_count = 1
        self.goal_node_idx = -1
        self._kdtree = None
        self._kdtree_size = 0

    def _sample_random(self, start, goal):
        """Sample random configuration in workspace."""
        margin = 3.0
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
            self._kdtree = KDTree(self.nodes[:n, :2])
            self._kdtree_size = n

        _, idx = self._kdtree.query(x[:2])
        return int(idx)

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

    def _add_node(self, x_new, parent_idx):
        """Add a node to the tree."""
        new_idx = self.node_count
        self.nodes[new_idx] = x_new
        self.parents[new_idx] = parent_idx
        self.costs[new_idx] = self.costs[parent_idx] + self._distance(self.nodes[parent_idx], x_new)
        self.node_count += 1
        return new_idx

    def _distance(self, a, b):
        """Compute distance between configurations."""
        pos_dist = np.linalg.norm(a[:2] - b[:2])
        yaw_dist = abs(self._wrap(b[2] - a[2]))
        return math.hypot(pos_dist, 0.3 * yaw_dist)

    def _collision_free(self, a, b):
        """Check if path from a to b is collision-free."""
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

    def _extract_path(self):
        """Extract path from tree."""
        if self.goal_node_idx < 0:
            return None

        path = []
        idx = self.goal_node_idx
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

        dense_points = []
        for i in range(len(path) - 1):
            segment = self._densify_two_points(path[i], path[i+1], spacing)
            if i < len(path) - 2:
                dense_points.extend(segment[:-1])
            else:
                dense_points.extend(segment)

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

    def _wrap(self, a):
        """Wrap angle to [-pi, pi]."""
        return math.atan2(math.sin(a), math.cos(a))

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
