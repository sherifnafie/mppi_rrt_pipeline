import math
from dataclasses import dataclass
from typing import List, Optional

import mujoco
import numpy as np


# Bodies/geoms we treat as non-blocking during collision checks.
IGNORED_COLLISION_BODIES = {
    "world",
    "floor",
    "ground",
    "base_platform",
    "ground_plane",
    "base",
    "base_link",
    "link_base",
}
IGNORED_COLLISION_GEOMS = {
    "floor",
    "ground",
    "groundplane",
    "ground_plane",
}


@dataclass
class _Node:
    state: np.ndarray
    parent: Optional[int]
    cost: float


class InformedRRTStar:
    """
    Informed RRT* planner operating in base space (x, y, yaw).

    Collision checks are performed with MuJoCo against the current scene.
    Only the base DOFs are planned; arm joints are held at the provided
    start configuration (or zeros if none is provided).
    """

    def __init__(
        self,
        model,
        step_size: float = 0.35,
        max_iterations: int = 1700,
        goal_sample_rate: float = 0.1,
        neighbor_radius: float = 0.9,
        rewire_scale: float = 1.6,
        collision_step: float = 0.05,
        yaw_weight: float = 0.2,
        shortcut_attempts: int = 120,
        output_step: float = 0.05,
        seed: Optional[int] = None,
    ):
        self.model = model
        self.base_dofs = 3
        self.step_size = float(step_size)
        self.max_iterations = int(max_iterations)
        self.goal_sample_rate = float(goal_sample_rate)
        self.max_neighbor_radius = float(neighbor_radius)
        self.rewire_scale = float(rewire_scale)
        self.collision_step = float(collision_step)
        self.yaw_weight = float(yaw_weight)
        self.shortcut_attempts = int(shortcut_attempts)
        self.output_step = float(output_step)
        self.goal_connection_radius = max(self.step_size * 1.5, 0.3)
        self.rng = np.random.default_rng(seed)

        self._base_body_id = self._find_base_body_id()
        self._robot_body_ids = self._collect_robot_body_ids(self._base_body_id)
        self._collision_data = mujoco.MjData(self.model)
        self._qpos_template = np.zeros(self.model.nq, dtype=float)
        self._base_xy_bounds = self._infer_xy_bounds()
        self._xy_bounds = (
            self._base_xy_bounds[0].copy(),
            self._base_xy_bounds[1].copy(),
        )
        self.tucked_arm_pose = self._load_tucked_pose_from_model()

    def plan(
        self,
        start_base: np.ndarray,
        goal_base: np.ndarray,
        start_qpos: Optional[np.ndarray] = None,
        goal_qpos: Optional[np.ndarray] = None,
    ) -> List[dict]:
        """
        Plan a collision-free base path from start to goal.

        Args:
            start_base: array-like (3,) containing [x, y, yaw]
            goal_base: array-like (3,) containing [x, y, yaw]
            start_qpos: optional full configuration for collision posture
            goal_qpos: unused placeholder for interface symmetry

        Returns:
            List of waypoints as {'base': np.ndarray}
        """
        start = self._sanitize_state(start_base)
        goal = self._sanitize_state(goal_base)
        self._update_runtime_bounds(start, goal)
        self._set_qpos_template(start_qpos)

        if self._collision_free(start, goal):
            print("[InformedRRT*] Direct line is collision-free; returning straight path.")
            path_states = self._densify_path([start, goal])
            return [{"base": state} for state in path_states]

        tree: List[_Node] = [_Node(start, parent=None, cost=0.0)]
        best_goal_idx: Optional[int] = None
        best_goal_cost = math.inf

        for _ in range(self.max_iterations):
            sample = self._sample_state(start, goal, best_goal_cost)
            nearest_idx = self._nearest(tree, sample)
            new_state = self._steer(tree[nearest_idx].state, sample)
            if not self._state_in_bounds(new_state):
                continue
            if not self._collision_free(tree[nearest_idx].state, new_state):
                continue

            parent_idx, new_cost = self._choose_parent(tree, new_state, nearest_idx)
            new_idx = len(tree)
            tree.append(_Node(new_state, parent=parent_idx, cost=new_cost))

            self._rewire(tree, new_idx)

            if self._distance(new_state, goal) <= self.goal_connection_radius:
                if self._collision_free(new_state, goal):
                    goal_cost = new_cost + self._distance(new_state, goal)
                    if goal_cost + 1e-6 < best_goal_cost:
                        tree.append(_Node(goal, parent=new_idx, cost=goal_cost))
                        best_goal_idx = len(tree) - 1
                        best_goal_cost = goal_cost

        if best_goal_idx is None:
            fallback_idx = self._nearest(tree, goal)
            path_states = self._extract_path(tree, fallback_idx)
            if self._collision_free(path_states[-1], goal):
                path_states.append(goal)
                print("[InformedRRT*] Goal not reached by tree; using nearest node + straight connection.")
            else:
                print("[InformedRRT*] Goal not reached; returning partial path to nearest node.")
        else:
            path_states = self._extract_path(tree, best_goal_idx)
            print(f"[InformedRRT*] Reached goal through tree with {len(path_states)} nodes.")

        path_states = self._shortcut_path(path_states)
        path_states = self._densify_path(path_states)
        return [{"base": state} for state in path_states]

    # ---- Sampling and metrics ----

    def _sample_state(self, start: np.ndarray, goal: np.ndarray, best_cost: float) -> np.ndarray:
        if self.rng.random() < self.goal_sample_rate:
            return goal.copy()
        if math.isfinite(best_cost):
            return self._sample_informed(start, goal, best_cost)
        return self._sample_uniform()

    def _sample_uniform(self) -> np.ndarray:
        xy_min, xy_max = self._xy_bounds
        x = self.rng.uniform(xy_min[0], xy_max[0])
        y = self.rng.uniform(xy_min[1], xy_max[1])
        yaw = self.rng.uniform(-math.pi, math.pi)
        return np.array([x, y, yaw], dtype=float)

    def _sample_informed(self, start: np.ndarray, goal: np.ndarray, best_cost: float) -> np.ndarray:
        c_min = self._distance(start, goal)
        if not math.isfinite(best_cost) or best_cost <= c_min + 1e-6:
            return self._sample_uniform()

        direction = goal[:2] - start[:2]
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return self._sample_uniform()

        a1 = direction / dist
        rotation = np.array([[a1[0], -a1[1]], [a1[1], a1[0]]])

        r1 = best_cost / 2.0
        under_sqrt = best_cost * best_cost - c_min * c_min
        r2 = math.sqrt(max(under_sqrt, 0.0)) / 2.0

        ball = self._sample_unit_ball(2)
        xy = rotation @ (np.array([r1, r2]) * ball) + 0.5 * (start[:2] + goal[:2])
        yaw = self.rng.uniform(-math.pi, math.pi)
        return np.array([xy[0], xy[1], yaw], dtype=float)

    def _sample_unit_ball(self, dim: int) -> np.ndarray:
        v = self.rng.normal(size=dim)
        norm = np.linalg.norm(v)
        if norm < 1e-9:
            return self._sample_unit_ball(dim)
        v /= norm
        r = self.rng.random() ** (1.0 / dim)
        return v * r

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        diff_xy = b[:2] - a[:2]
        yaw_diff = self._wrap_angle(b[2] - a[2])
        return math.hypot(np.linalg.norm(diff_xy), self.yaw_weight * abs(yaw_diff))

    def _steer(self, start: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = target - start
        delta[2] = self._wrap_angle(delta[2])
        dist_xy = np.linalg.norm(delta[:2])
        if dist_xy <= self.step_size:
            new_state = start + delta
        else:
            scale = self.step_size / (dist_xy + 1e-9)
            new_state = start + delta * scale
        new_state[2] = self._wrap_angle(new_state[2])
        return new_state

    # ---- Tree helpers ----

    def _nearest(self, tree: List[_Node], state: np.ndarray) -> int:
        dists = [self._distance(node.state, state) for node in tree]
        return int(np.argmin(dists))

    def _near(self, tree: List[_Node], state: np.ndarray) -> List[int]:
        n = len(tree) + 1
        radius = min(
            self.max_neighbor_radius,
            self.rewire_scale * self.step_size * (math.log(n + 1) / (n + 1)) ** (1 / 2),
        )
        idxs = []
        for i, node in enumerate(tree):
            if self._distance(node.state, state) <= radius:
                idxs.append(i)
        return idxs

    def _choose_parent(self, tree: List[_Node], new_state: np.ndarray, nearest_idx: int) -> tuple[int, float]:
        best_parent = nearest_idx
        best_cost = tree[nearest_idx].cost + self._distance(tree[nearest_idx].state, new_state)
        for idx in self._near(tree, new_state):
            candidate_cost = tree[idx].cost + self._distance(tree[idx].state, new_state)
            if candidate_cost + 1e-9 < best_cost and self._collision_free(tree[idx].state, new_state):
                best_parent = idx
                best_cost = candidate_cost
        return best_parent, best_cost

    def _rewire(self, tree: List[_Node], new_idx: int) -> None:
        new_state = tree[new_idx].state
        new_cost = tree[new_idx].cost
        for idx in self._near(tree, new_state):
            if idx == new_idx or idx == tree[new_idx].parent:
                continue
            cost_through_new = new_cost + self._distance(new_state, tree[idx].state)
            if cost_through_new + 1e-9 < tree[idx].cost and self._collision_free(new_state, tree[idx].state):
                tree[idx].parent = new_idx
                tree[idx].cost = cost_through_new

    def _extract_path(self, tree: List[_Node], goal_idx: int) -> List[np.ndarray]:
        path: List[np.ndarray] = []
        idx = goal_idx
        while idx is not None:
            path.append(tree[idx].state)
            idx = tree[idx].parent
        path.reverse()
        return path

    def _shortcut_path(self, path: List[np.ndarray]) -> List[np.ndarray]:
        if len(path) < 3 or self.shortcut_attempts <= 0:
            return path

        path = list(path)
        for _ in range(self.shortcut_attempts):
            i, j = sorted(self.rng.integers(0, len(path), size=2))
            if j <= i + 1:
                continue
            if self._collision_free(path[i], path[j]):
                path = path[: i + 1] + path[j:]
        return path

    def _densify_path(self, path: List[np.ndarray]) -> List[np.ndarray]:
        """Interpolate between path nodes to produce a visually dense path."""
        if len(path) <= 1 or self.output_step <= 0:
            return path

        dense: List[np.ndarray] = [path[0]]
        for seg_idx in range(len(path) - 1):
            a = path[seg_idx]
            b = path[seg_idx + 1]
            delta = b - a
            delta[2] = self._wrap_angle(delta[2])
            length = np.linalg.norm(delta[:2])
            steps = max(1, int(math.ceil(length / self.output_step)))
            for i in range(1, steps + 1):
                alpha = i / steps
                state = a + alpha * delta
                state[2] = self._wrap_angle(state[2])
                # Avoid duplicating points
                if np.linalg.norm(state[:2] - dense[-1][:2]) < 1e-6:
                    continue
                dense.append(state)
        return dense

    # ---- Collision and bounds ----

    def _set_qpos_template(self, start_qpos: Optional[np.ndarray]) -> None:
        self._qpos_template[:] = 0.0
        base_len = min(self.base_dofs, self.model.nq)

        # Prefer tucked arm pose from model; fall back to provided start_qpos.
        if self.tucked_arm_pose is not None and self.tucked_arm_pose.size > 0:
            n_arm = min(self.tucked_arm_pose.size, self.model.nq - base_len)
            self._qpos_template[base_len : base_len + n_arm] = self.tucked_arm_pose[:n_arm]

        if start_qpos is not None:
            start_qpos = np.asarray(start_qpos, dtype=float).flatten()
            n = min(start_qpos.size, self.model.nq)
            # Base comes from current state; arm slots keep tucked defaults unless no tucked pose.
            self._qpos_template[: min(base_len, n)] = start_qpos[: min(base_len, n)]
            if self.tucked_arm_pose is None or self.tucked_arm_pose.size == 0:
                self._qpos_template[base_len:n] = start_qpos[base_len:n]

    def _collision_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        delta = b - a
        delta[2] = self._wrap_angle(delta[2])
        length = np.linalg.norm(delta[:2])
        steps = max(2, int(math.ceil(length / max(self.collision_step, 1e-3))))
        for i in range(steps + 1):
            alpha = i / steps
            state = a + alpha * delta
            state[2] = self._wrap_angle(state[2])
            if not self._state_in_bounds(state):
                return False
            if not self._state_collision_free(state):
                return False
        return True

    def _state_collision_free(self, state: np.ndarray) -> bool:
        self._collision_data.qpos[:] = self._qpos_template
        self._collision_data.qvel[:] = 0.0
        n = min(self.base_dofs, self.model.nq)
        self._collision_data.qpos[:n] = state[:n]

        mujoco.mj_forward(self.model, self._collision_data)
        if self._collision_data.ncon == 0:
            return True

        for i in range(self._collision_data.ncon):
            contact = self._collision_data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            b1 = self.model.geom_bodyid[g1]
            b2 = self.model.geom_bodyid[g2]

            geom1_name = (self.model.geom(g1).name or "").lower()
            geom2_name = (self.model.geom(g2).name or "").lower()
            body1_name = (self.model.body(b1).name or "").lower()
            body2_name = (self.model.body(b2).name or "").lower()

            robot1 = b1 in self._robot_body_ids
            robot2 = b2 in self._robot_body_ids

            geom1_ground = geom1_name in IGNORED_COLLISION_GEOMS
            geom2_ground = geom2_name in IGNORED_COLLISION_GEOMS

            # Skip self-contacts between robot bodies.
            if robot1 and robot2:
                continue
            # Ignore contacts that only involve ground/ignored geoms.
            if geom1_ground and geom2_ground:
                continue
            if robot1 and geom2_ground and body2_name in IGNORED_COLLISION_BODIES:
                continue
            if robot2 and geom1_ground and body1_name in IGNORED_COLLISION_BODIES:
                continue

            return False

        return True

    def _state_in_bounds(self, state: np.ndarray) -> bool:
        xy_min, xy_max = self._xy_bounds
        return (
            xy_min[0] - 1e-9 <= state[0] <= xy_max[0] + 1e-9
            and xy_min[1] - 1e-9 <= state[1] <= xy_max[1] + 1e-9
        )

    # ---- Helpers ----

    def _update_runtime_bounds(self, start: np.ndarray, goal: np.ndarray) -> None:
        xy_min, xy_max = self._base_xy_bounds
        stacked = np.vstack([xy_min, xy_max, start[:2], goal[:2]])
        xy_min_new = np.min(stacked, axis=0) - 0.5
        xy_max_new = np.max(stacked, axis=0) + 0.5
        self._xy_bounds = (xy_min_new, xy_max_new)

    def _infer_xy_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        center = np.zeros(2, dtype=float)
        extent = 3.0
        try:
            center = np.asarray(getattr(self.model.stat, "center", np.zeros(3)))[:2]
            ext_val = float(getattr(self.model.stat, "extent", 3.0))
            if math.isfinite(ext_val) and ext_val > 0:
                extent = ext_val * 1.1
        except Exception:
            pass
        xy_min = center - extent
        xy_max = center + extent
        return xy_min, xy_max

    def _sanitize_state(self, state: np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype=float).flatten()
        if arr.size < self.base_dofs:
            padded = np.zeros(self.base_dofs, dtype=float)
            padded[: arr.size] = arr
            arr = padded
        arr[2] = self._wrap_angle(arr[2])
        return arr[: self.base_dofs]

    def _wrap_angle(self, angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _find_base_body_id(self) -> int:
        for name in ["base_platform", "base_link", "link_base", "base", "torso", "body"]:
            try:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if bid >= 0:
                    return int(bid)
            except mujoco.Error:
                continue
            except Exception:
                continue
        return 1

    def _collect_robot_body_ids(self, base_id: int) -> set:
        parent = np.asarray(self.model.body_parentid, dtype=int)
        robot_ids = set()
        stack = [base_id]
        while stack:
            current = stack.pop()
            if current in robot_ids:
                continue
            robot_ids.add(current)
            children = np.nonzero(parent == current)[0].tolist()
            stack.extend(children)
        return robot_ids

    def _load_tucked_pose_from_model(self) -> Optional[np.ndarray]:
        """Read tucked arm pose from a named numeric in the MJCF (if present)."""
        try:
            idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "tucked_arm_pose")
        except Exception:
            return None
        if idx < 0 or not hasattr(self.model, "numeric_adr"):
            return None
        try:
            adr = int(self.model.numeric_adr[idx])
            size = int(self.model.numeric_size[idx])
            data = np.array(self.model.numeric_data[adr : adr + size], dtype=float)
            return data
        except Exception:
            return None
