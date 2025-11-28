import numpy as np
import mujoco


class WaypointVisualizer:
    """
    Lightweight helper that renders transparent ghost robots at waypoint qpos.
    Rendering can be toggled at runtime to avoid cluttering the viewer.
    """

    def __init__(self, waypoints, model, enabled=True):
        self.waypoints = waypoints
        self.model = model
        self.enabled = enabled
        self.viewer = None
        self.current_path = []
        self.current_idx = 0

        self.ghost_opt = mujoco.MjvOption()
        self.ghost_perturb = mujoco.MjvPerturb()
        self.ghost_data = mujoco.MjData(model)
        self.ghost_rgba = np.array([0.7, 0.7, 0.7, 0.25], dtype=np.float32)
        self.ghost_qpos = self._extract_qpos(waypoints)

    def _extract_qpos(self, waypoints):
        """Collect qpos arrays from waypoints (expects 'qpos')."""
        out = {}
        for name, wp in waypoints.items():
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
        """Toggle waypoint rendering on/off."""
        self.enabled = not self.enabled
        self._render()

    def visualize_path(self, path, current_idx=0):
        """Update the stored path and refresh the drawing (ghosts only)."""
        self.current_path = path or []
        self.current_idx = current_idx
        self._render()

    def _render(self):
        if self.viewer is None or self.viewer.user_scn is None:
            return

        with self.viewer.lock():
            scene = self.viewer.user_scn

            if not self.enabled:
                scene.ngeom = 0
                return

            scene.ngeom = 0  # reset
            self._render_ghosts(scene)

    def _render_ghosts(self, scene):
        """Render transparent robot geoms at waypoint qpos entries."""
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
