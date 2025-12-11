import numpy as np
import mujoco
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
        add_overlay = getattr(viewer, "add_overlay", None)
        if callable(add_overlay):
            try:
                import mujoco.viewer
                add_overlay(mujoco.viewer.Overlay.FastText, f"{self.label} Hz", f"{hz:6.1f}")
            except Exception:
                # Overlay not available; silently skip.
                pass
        return hz
