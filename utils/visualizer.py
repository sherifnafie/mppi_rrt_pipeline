import numpy as np
import mujoco
import mujoco.viewer as mjviewer
import time
from collections import deque


class WaypointVisualizer:
    """
    Lightweight helper that renders transparent ghost robots at goal qpos,
    and draws small spheres for the current global path (using base XY).
    Rendering can be toggled at runtime.
    """

    def __init__(self, goals, model, overlays=None, enabled=True):
        self.goals = goals
        self.model = model
        self.overlays = overlays or []
        self.enabled = enabled
        self.viewer = None
        self._last_path_obj = None

        # Path marker settings (base-anchored).
        self.path_body_name = "base_platform"
        self.path_body_id = self._lookup_body(self.path_body_name)
        self.path_height_offset = 0.07
        self.path_radius = 0.005
        self.path_rgba = np.array([0.2, 0.6, 1.0, 0.9], dtype=np.float32)
        self.path_active_rgba = np.array([1.0, 0.4, 0.2, 0.9], dtype=np.float32)
        self.path_visited_rgba = np.array([0.6, 0.6, 0.6, 0.7], dtype=np.float32)
        self.path_positions = []
        self.path_idx = 0

        self.ghost_opt = mujoco.MjvOption()
        self.ghost_perturb = mujoco.MjvPerturb()
        self.ghost_data = mujoco.MjData(model)
        self.ghost_rgba = np.array([0.7, 0.7, 0.7, 0.25], dtype=np.float32)
        self.ghost_qpos = self._extract_qpos(goals)

    def _extract_qpos(self, goals):
        """Collect qpos arrays from goals (expects 'qpos')."""
        out = {}
        for name, wp in goals.items():
            if "qpos" not in wp:
                continue
            candidate = wp["qpos"]
            if len(candidate) != self.model.nq:
                print(f"[Visualizer] Waypoint '{name}' qpos length {len(candidate)} != model nq {self.model.nq}; skipping ghost.")
                continue
            qpos = np.array(candidate, dtype=float)
            out[name] = qpos
        return out

    def attach(self, viewer):
        """Attach to a mujoco.viewer.Handle so we can draw into user_scn."""
        self.viewer = viewer
        self._render()

    def toggle(self):
        """Toggle goal rendering on/off."""
        self.enabled = not self.enabled
        self._render()

    def visualize_path(self, path, current_idx=0):
        """Update the active path, path index, and notify overlays."""
        path = path if path is not None else []
        path_changed = path is not self._last_path_obj
        self._last_path_obj = path

        if path_changed:
            self.path_positions = self._compute_path_positions(path)

        max_idx = max(0, len(self.path_positions) - 1) if self.path_positions else 0
        self.path_idx = int(np.clip(current_idx, 0, max_idx))

        for overlay in self.overlays:
            if path_changed and hasattr(overlay, "update_path"):
                overlay.update_path(path, current_idx)
            else:
                if path_changed and hasattr(overlay, "set_path"):
                    overlay.set_path(path)
                if hasattr(overlay, "set_progress"):
                    overlay.set_progress(current_idx)
        self._render()

    def refresh_overlay(self):
        """Append ghost + overlay geoms without clearing existing user geoms."""
        self._render(reset=False)

    def _render(self, reset=True):
        scene = self._get_scene()
        if scene is None:
            return

        with self.viewer.lock():

            if not self.enabled:
                if reset:
                    scene.ngeom = 0
                return

            if reset:
                scene.ngeom = 0  # reset (clears previous frame/user geoms)
            self._render_ghosts(scene)
            self._render_path_markers(scene)
            for overlay in self.overlays:
                draw = getattr(overlay, "draw", None)
                if callable(draw):
                    draw(scene)

    def _render_ghosts(self, scene):
        """Render transparent robot geoms at goal qpos entries."""
        idx = scene.ngeom
        for qpos in self.ghost_qpos.values():
            if idx >= scene.maxgeom:
                break
            self.ghost_data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.ghost_data)
            start = scene.ngeom
            mujoco.mjv_addGeoms(
                self.model,
                self.ghost_data,
                self.ghost_opt,
                self.ghost_perturb,
                int(mujoco.mjtCatBit.mjCAT_DYNAMIC),
                scene,
            )
            end = scene.ngeom
            for gi in range(start, end):
                scene.geoms[gi].rgba = self.ghost_rgba
            idx = scene.ngeom
        return idx

    def _render_path_markers(self, scene):
        """Render base-anchored spheres for the current global path."""
        if self.path_body_id is None or not self.path_positions:
            return

        for i, pos in enumerate(self.path_positions):
            if scene.ngeom >= scene.maxgeom:
                break

            if i < self.path_idx:
                rgba = self.path_visited_rgba
            elif i == self.path_idx:
                rgba = self.path_active_rgba
            else:
                rgba = self.path_rgba

            # Markers stay slightly above the base plane for visibility.
            pos_arr = np.asarray(pos, dtype=np.float64)
            pos_arr = pos_arr.copy()
            pos_arr[2] += self.path_height_offset

            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([self.path_radius, 0, 0], dtype=np.float64),
                pos_arr,
                np.eye(3).flatten().astype(np.float64),
                rgba.astype(np.float32),
            )
            scene.ngeom += 1

    def _compute_path_positions(self, path):
        """
        Compute body-center positions for each waypoint using forward kinematics.

        Supports both base-only paths (with 'base' key) and full qpos paths (with 'qpos' key).
        All paths use FK to get the actual body center position for consistency with
        the current position marker (which uses data.xpos).
        """
        if self.path_body_id is None:
            return []

        positions = []
        for wp in path or []:
            if isinstance(wp, dict):
                if "base" in wp:
                    # Base-only path: set base qpos, keep arm at zero, do FK
                    base = np.asarray(wp["base"], dtype=float)
                    self.ghost_data.qpos[:] = 0  # Reset all joints
                    self.ghost_data.qpos[:len(base)] = base  # Set base (x, y, yaw)
                    mujoco.mj_forward(self.model, self.ghost_data)
                    if hasattr(self.ghost_data, "xipos"):
                        pos = self.ghost_data.xipos[self.path_body_id]
                    else:
                        pos = self.ghost_data.xpos[self.path_body_id]
                    positions.append(np.array(pos, dtype=float))
                    continue
                elif "qpos" in wp:
                    qpos = wp["qpos"]
                else:
                    continue
            else:
                qpos = wp

            # Full qpos or raw array: do FK
            qpos_arr = np.asarray(qpos, dtype=float)

            if qpos_arr.size <= 3:
                # Treat as base-only (x, y, yaw) or (x, y) - do FK
                self.ghost_data.qpos[:] = 0
                self.ghost_data.qpos[:qpos_arr.size] = qpos_arr
            elif qpos_arr.shape == (self.model.nq,):
                # Full qpos
                self.ghost_data.qpos[:] = qpos_arr
            else:
                # Partial qpos - set what we have
                self.ghost_data.qpos[:] = 0
                n = min(qpos_arr.size, self.model.nq)
                self.ghost_data.qpos[:n] = qpos_arr[:n]

            mujoco.mj_forward(self.model, self.ghost_data)
            if hasattr(self.ghost_data, "xipos"):
                pos = self.ghost_data.xipos[self.path_body_id]
            else:
                pos = self.ghost_data.xpos[self.path_body_id]
            positions.append(np.array(pos, dtype=float))

        if not positions and path:
            print("[Visualizer] No waypoint positions computed for path markers.")
        return positions

    def _get_scene(self):
        """Get the MuJoCo scene from various viewer handle styles."""
        if self.viewer is None:
            return None
        for attr in ("user_scn", "scn", "_user_scn"):
            scn = getattr(self.viewer, attr, None)
            if scn is not None:
                return scn
        return None

    def _lookup_body(self, name: str):
        try:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            return bid if bid >= 0 else None
        except mujoco.Error:
            print(f"[Visualizer] Body '{name}' not found; path markers disabled.")
            return None


# -------------------- Frequency helpers --------------------

class FrequencyTracker:
    """
    Lightweight frequency estimator for simulation/control loops.
    Call tick() each cycle; hz() returns a rolling estimate.
    """
    def __init__(self, window: int = 200):
        self.timestamps = deque(maxlen=max(2, window))

    def tick(self):
        self.timestamps.append(time.perf_counter())

    def hz(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        span = self.timestamps[-1] - self.timestamps[0]
        if span <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / span

    def avg_dt(self) -> float:
        freq = self.hz()
        return 0.0 if freq <= 0 else 1.0 / freq


class FrequencyOverlay:
    """
    Optional helper to render control/sim frequencies inside the MuJoCo viewer.
    Usage:
        ctrl_overlay = FrequencyOverlay(\"Control\")
        sim_overlay = FrequencyOverlay(\"Sim\")
        ...
        ctrl_overlay.tick()  # when you run control
        sim_overlay.tick()   # when you step the sim
        ctrl_overlay.draw(viewer)  # after ticks, once per frame
    """
    def __init__(self, label: str = "Frequency", window: int = 200):
        self.label = label
        self.tracker = FrequencyTracker(window=window)

    def tick(self):
        self.tracker.tick()

    def draw(self, viewer):
        """
        Draw the latest frequency estimate, if the viewer supports overlays.
        Returns the current Hz estimate for convenience.
        """
        hz = self.tracker.hz()
        # Prefer new set_texts API; fall back to add_overlay if available.
        if not _push_text_overlay(
            viewer,
            key=f"freq_{self.label}",
            font=mujoco.mjtFontScale.mjFONTSCALE_100,
            gridpos=mujoco.mjtGridPos.mjGRID_TOPLEFT,
            text1=f"{self.label}",
            text2=f"{hz:6.1f} Hz",
        ):
            add_overlay = getattr(viewer, "add_overlay", None)
            overlay_enum = getattr(mjviewer, "Overlay", None)
            if callable(add_overlay) and overlay_enum is not None:
                try:
                    add_overlay(overlay_enum.FastText, f"{self.label} Hz", f"{hz:6.1f}")
                except Exception:
                    # Overlay not available; silently skip.
                    pass
        return hz


class RealTimeRateOverlay:
    """
    Overlay that shows how fast simulation time advances relative to wall time.
    A value of 1.0 means real-time; 0.02 means ~50x slower than real-time.
    """
    def __init__(self, label: str = "Sim Hz", smoothing: float = 0.1):
        self.label = label
        self.alpha = float(np.clip(smoothing, 0.0, 1.0))
        self._last_wall_time = None
        self._last_sim_time = None
        self._rate = 0.0

    def tick(self, sim_time: float) -> float:
        """
        Update the rolling real-time factor using the latest simulation time.
        Call once per simulation step (after mj_step).
        """
        now = time.perf_counter()
        if self._last_wall_time is None or self._last_sim_time is None:
            self._last_wall_time = now
            self._last_sim_time = sim_time
            return self._rate

        wall_dt = now - self._last_wall_time
        sim_dt = sim_time - self._last_sim_time
        self._last_wall_time = now
        self._last_sim_time = sim_time

        if wall_dt <= 0:
            return self._rate

        instantaneous = sim_dt / wall_dt
        if self._rate == 0.0:
            self._rate = instantaneous
        else:
            self._rate = (1 - self.alpha) * self._rate + self.alpha * instantaneous
        return self._rate

    def draw(self, viewer):
        """
        Draw the current sim/real-time ratio into the viewer overlay.
        Returns the current rate for convenience.
        """
        rate = self._rate
        # Center-top placement via set_texts; fall back to add_overlay when available.
        label_text = f"{self.label} (sim/real): {rate:6.3f}"
        if not _push_text_overlay(
            viewer,
            key="sim_rate",
            font=mujoco.mjtFontScale.mjFONTSCALE_150,
            gridpos=mujoco.mjtGridPos.mjGRID_TOP,
            text1=label_text,
            text2="",
        ):
            add_overlay = getattr(viewer, "add_overlay", None)
            overlay_enum = getattr(mjviewer, "Overlay", None)
            if callable(add_overlay) and overlay_enum is not None:
                try:
                    add_overlay(
                        overlay_enum.FastText,
                        label_text,
                        "",
                    )
                except Exception:
                    pass
        return rate


def _push_text_overlay(viewer, key, font, gridpos, text1, text2) -> bool:
    """
    Helper that writes text overlays using the newer set_texts API.
    Maintains a small dict on the viewer so multiple overlays can coexist.
    Returns True if set_texts succeeded, False otherwise.
    """
    set_texts = getattr(viewer, "set_texts", None)
    if not callable(set_texts):
        return False

    try:
        overlays = getattr(viewer, "_custom_text_overlays")
    except Exception:
        overlays = {}
    if not isinstance(overlays, dict):
        overlays = {}
    overlays[key] = (
        font,
        gridpos,
        text1 or "",
        text2 or "",
    )
    try:
        setattr(viewer, "_custom_text_overlays", overlays)
    except Exception:
        # If we can't stash the dict, still attempt to set texts once.
        pass

    try:
        set_texts(list(overlays.values()))
        return True
    except Exception:
        return False


# -------------------- RRT Tree Visualization --------------------

class RRTTreeOverlay:
    """
    Real-time RRT tree visualization overlay for MuJoCo viewer.
    Renders tree nodes, edges, and sampling ellipsoid during planning.

    Usage:
        rrt_overlay = RRTTreeOverlay(model)
        visualizer = WaypointVisualizer(goals, model, overlays=[rrt_overlay])

        # During RRT planning, call update() with the planner instance:
        def rrt_callback(planner):
            rrt_overlay.update(planner)
            viewer.sync()  # Force render update

        rrt.plan(start, goal, callback=rrt_callback)
    """

    def __init__(self, model, enabled=True, max_edges=500, max_nodes=300):
        """
        Args:
            model: MuJoCo model for coordinate transforms
            enabled: Whether visualization is active
            max_edges: Maximum number of tree edges to render (for performance)
            max_nodes: Maximum number of tree nodes to render (for performance)
        """
        self.model = model
        self.enabled = enabled
        self.max_edges = max_edges
        self.max_nodes = max_nodes

        # FK helper for base->world transform
        self._ghost_data = mujoco.MjData(model)
        self._path_body_name = "base_platform"
        self._path_body_id = self._lookup_body(self._path_body_name)

        # Visual settings
        self.height_offset = 0.08  # Height above ground
        self.node_radius = 0.008
        self.edge_width = 0.003
        self.start_radius = 0.03
        self.goal_radius = 0.03

        # Colors (RGBA)
        self.node_rgba = np.array([0.3, 0.5, 0.9, 0.6], dtype=np.float32)
        self.edge_rgba = np.array([0.4, 0.4, 0.4, 0.4], dtype=np.float32)
        self.path_node_rgba = np.array([1.0, 0.3, 0.1, 0.9], dtype=np.float32)
        self.path_edge_rgba = np.array([1.0, 0.2, 0.0, 0.8], dtype=np.float32)
        self.start_rgba = np.array([0.0, 0.9, 0.0, 0.9], dtype=np.float32)
        self.goal_rgba = np.array([0.9, 0.0, 0.0, 0.9], dtype=np.float32)
        self.ellipsoid_rgba = np.array([0.0, 0.8, 0.8, 0.3], dtype=np.float32)

        # Cached tree data (supports both old tree-based and new numpy-based planners)
        self._tree = None
        self._start = None
        self._goal = None
        self._best_cost = float('inf')
        self._path_indices = set()

        # New planner format (numpy arrays)
        self._nodes = None
        self._parents = None
        self._node_count = 0
        self._goal_nodes = []

        # Ellipsoid parameters for informed RRT visualization
        self._ellipsoid_center = None
        self._ellipsoid_c_best = float('inf')
        self._ellipsoid_c_min = 0.0
        self._ellipsoid_angle = 0.0

    def _lookup_body(self, name: str):
        try:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            return bid if bid >= 0 else None
        except mujoco.Error:
            return None

    def _base_to_world(self, base_state):
        """Convert base state [x, y, yaw] to world position [x, y, z]."""
        if self._path_body_id is None:
            # Fallback: just use XY with fixed height
            return np.array([base_state[0], base_state[1], self.height_offset], dtype=np.float64)

        # Do FK to get body center position
        self._ghost_data.qpos[:] = 0
        self._ghost_data.qpos[:len(base_state)] = base_state
        mujoco.mj_forward(self.model, self._ghost_data)

        pos = self._ghost_data.xpos[self._path_body_id].copy()
        pos[2] += self.height_offset
        return pos

    def update(self, planner):
        """
        Update cached tree data from the planner.
        Call this from the RRT planning callback.
        Supports both old tree-based and new numpy-based planners.
        """
        if not self.enabled:
            return

        # Try new numpy-based planner format first
        nodes = getattr(planner, 'nodes', None)
        parents = getattr(planner, 'parents', None)
        node_count = getattr(planner, 'node_count', 0)

        if nodes is not None and parents is not None and node_count > 0:
            # New numpy-based planner
            self._nodes = nodes[:node_count].copy()
            self._parents = parents[:node_count].copy()
            self._node_count = node_count
            self._goal_nodes = list(getattr(planner, 'goal_nodes', []))
            self._tree = None  # Clear old format

            # Extract ellipsoid parameters for informed RRT visualization
            self._ellipsoid_center = getattr(planner, 'ellipsoid_center', None)
            self._ellipsoid_c_best = getattr(planner, 'ellipsoid_c_best', float('inf'))
            self._ellipsoid_c_min = getattr(planner, 'ellipsoid_c_min', 0.0)
            self._ellipsoid_angle = getattr(planner, 'ellipsoid_angle', 0.0)

            # Compute path indices for highlighting
            self._path_indices = set()
            if self._goal_nodes:
                # Find best goal and trace back
                costs = getattr(planner, 'costs', None)
                if costs is not None:
                    best_goal_idx = min(self._goal_nodes, key=lambda i: costs[i])
                    idx = best_goal_idx
                    while idx >= 0:
                        self._path_indices.add(idx)
                        idx = self._parents[idx]
        else:
            # Fall back to old tree-based planner format
            self._tree = getattr(planner, '_tree', None)
            self._start = getattr(planner, '_start', None)
            self._goal = getattr(planner, '_goal', None)
            self._best_cost = getattr(planner, '_best_cost', float('inf'))
            best_goal_idx = getattr(planner, '_best_goal_idx', None)

            # Compute path indices for highlighting
            self._path_indices = set()
            if self._tree is not None and best_goal_idx is not None:
                idx = best_goal_idx
                while idx is not None:
                    self._path_indices.add(idx)
                    idx = self._tree[idx].parent

    def toggle(self):
        """Toggle visualization on/off."""
        self.enabled = not self.enabled

    def draw(self, scene):
        """
        Render the RRT tree into the MuJoCo scene.
        Called by WaypointVisualizer._render().
        Supports both old tree-based and new numpy-based planners.
        """
        if not self.enabled:
            return

        # Use new numpy-based format if available
        if self._nodes is not None and self._node_count > 0:
            self._draw_numpy_tree(scene)
            return

        # Fall back to old tree-based format
        if self._tree is None:
            return

        tree = self._tree
        n_nodes = len(tree)
        if n_nodes == 0:
            return

        # Sample edges for performance
        edge_step = max(1, n_nodes // self.max_edges)
        node_step = max(1, n_nodes // self.max_nodes)

        # Draw tree edges (gray lines)
        for i in range(0, n_nodes, edge_step):
            if scene.ngeom >= scene.maxgeom:
                break
            node = tree[i]
            if node.parent is None:
                continue

            parent_node = tree[node.parent]
            pos1 = self._base_to_world(parent_node.state)
            pos2 = self._base_to_world(node.state)

            # Check if this edge is part of the best path
            is_path_edge = i in self._path_indices and node.parent in self._path_indices
            rgba = self.path_edge_rgba if is_path_edge else self.edge_rgba

            self._draw_line(scene, pos1, pos2, rgba, width=self.edge_width * (2 if is_path_edge else 1))

        # Draw tree nodes (blue dots)
        for i in range(0, n_nodes, node_step):
            if scene.ngeom >= scene.maxgeom:
                break
            node = tree[i]
            pos = self._base_to_world(node.state)

            is_path_node = i in self._path_indices
            rgba = self.path_node_rgba if is_path_node else self.node_rgba
            radius = self.node_radius * (1.5 if is_path_node else 1.0)

            self._draw_sphere(scene, pos, radius, rgba)

        # Draw start (green)
        if self._start is not None and scene.ngeom < scene.maxgeom:
            pos = self._base_to_world(self._start)
            self._draw_sphere(scene, pos, self.start_radius, self.start_rgba)

        # Draw goal (red)
        if self._goal is not None and scene.ngeom < scene.maxgeom:
            pos = self._base_to_world(self._goal)
            self._draw_sphere(scene, pos, self.goal_radius, self.goal_rgba)

    def _draw_numpy_tree(self, scene):
        """Draw only path nodes (dots) - no tree edges or exploration nodes."""
        n_nodes = self._node_count
        if n_nodes == 0:
            return

        # Only draw nodes that are part of the best path
        for i in self._path_indices:
            if scene.ngeom >= scene.maxgeom:
                break
            if i < n_nodes:
                pos = self._base_to_world(self._nodes[i])
                self._draw_sphere(scene, pos, self.node_radius * 1.5, self.path_node_rgba)

        # Draw start (first node, green)
        if n_nodes > 0 and scene.ngeom < scene.maxgeom:
            pos = self._base_to_world(self._nodes[0])
            self._draw_sphere(scene, pos, self.start_radius, self.start_rgba)

        # Draw goal nodes (red)
        for goal_idx in self._goal_nodes:
            if scene.ngeom >= scene.maxgeom:
                break
            if goal_idx < n_nodes:
                pos = self._base_to_world(self._nodes[goal_idx])
                self._draw_sphere(scene, pos, self.goal_radius, self.goal_rgba)

    def _draw_ellipsoid(self, scene):
        """Draw the informed RRT* sampling ellipsoid as a flat ellipse on the ground."""
        if self._ellipsoid_center is None:
            return
        if not np.isfinite(self._ellipsoid_c_best) or self._ellipsoid_c_best <= self._ellipsoid_c_min:
            return

        c_best = self._ellipsoid_c_best
        c_min = self._ellipsoid_c_min

        # Ellipse parameters
        a = c_best / 2.0  # Semi-major axis
        b_sq = (c_best**2 - c_min**2) / 4.0
        b = np.sqrt(max(b_sq, 1e-6))  # Semi-minor axis

        center = self._ellipsoid_center
        angle = self._ellipsoid_angle
        height = self.height_offset + 0.01  # Slightly above tree visualization

        # Draw ellipse as line segments
        n_segments = 48
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        prev_pos = None
        for i in range(n_segments + 1):
            theta = 2 * np.pi * i / n_segments
            # Point on ellipse in local coordinates
            x_local = a * np.cos(theta)
            y_local = b * np.sin(theta)

            # Rotate to world frame
            x_world = center[0] + cos_a * x_local - sin_a * y_local
            y_world = center[1] + sin_a * x_local + cos_a * y_local

            pos = np.array([x_world, y_world, height], dtype=np.float64)

            if prev_pos is not None and scene.ngeom < scene.maxgeom - 1:
                # Draw line segment
                self._draw_line(scene, prev_pos, pos, self.ellipsoid_rgba, width=0.015)

            prev_pos = pos

    def _draw_sphere(self, scene, pos, radius, rgba):
        """Draw a sphere at the given position."""
        if scene.ngeom >= scene.maxgeom:
            return

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0, 0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            np.eye(3).flatten().astype(np.float64),
            rgba.astype(np.float32),
        )
        scene.ngeom += 1

    def _draw_line(self, scene, pos1, pos2, rgba, width=0.003):
        """Draw a line (capsule) between two positions."""
        if scene.ngeom >= scene.maxgeom:
            return

        pos1 = np.asarray(pos1, dtype=np.float64)
        pos2 = np.asarray(pos2, dtype=np.float64)

        # Capsule center and orientation
        center = (pos1 + pos2) / 2.0
        delta = pos2 - pos1
        length = np.linalg.norm(delta)
        if length < 1e-6:
            return

        # Compute rotation matrix to align capsule with the line
        z_axis = delta / length
        # Find perpendicular vector
        if abs(z_axis[2]) < 0.9:
            x_axis = np.cross(np.array([0, 0, 1]), z_axis)
        else:
            x_axis = np.cross(np.array([0, 1, 0]), z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)

        rot = np.column_stack([x_axis, y_axis, z_axis])

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.array([width, length / 2.0, 0], dtype=np.float64),
            center,
            rot.flatten().astype(np.float64),
            rgba.astype(np.float32),
        )
        scene.ngeom += 1
