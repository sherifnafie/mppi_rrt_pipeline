# Prevent JAX from preallocating all GPU memory (helps avoid cuSolver errors)
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import mujoco
import mujoco.viewer
import glfw
import sys
from controller import BartenderController
from utils.visualizer import WaypointVisualizer, RealTimeRateOverlay, RRTTreeOverlay

if len(sys.argv) == 1:
    model_name = "scenes/bartender_scene_v2.xml"
else:
    model_name = sys.argv[1]

model = mujoco.MjModel.from_xml_path(model_name)
data  = mujoco.MjData(model)

# === CONTROL FREQUENCY ===
# Run MPPI every N simulation steps (1 = every step, 25 = every 25th step @ 0.1s intervals)
# Lower = more responsive but slower sim; Higher = faster sim but less responsive
CONTROL_EVERY_N_STEPS = 15

# === RRT VISUALIZATION ===
# Enable real-time RRT tree visualization during planning
ENABLE_RRT_VISUALIZATION = False

controller = BartenderController(model, data, model_name,
                                 control_every_n_steps=CONTROL_EVERY_N_STEPS)

# Create RRT visualization overlay
rrt_overlay = RRTTreeOverlay(model, enabled=ENABLE_RRT_VISUALIZATION)
visualizer = WaypointVisualizer(controller.goals, model, overlays=[rrt_overlay])
controller.visualizer = visualizer
sim_speed_overlay = RealTimeRateOverlay(label="Sim Hz")

step_count = 0
control_step_counter = 0
viewer_handle = None  # Will be set after viewer launch

def handle_key(key):
    if key == glfw.KEY_DELETE:
        visualizer.toggle()
        state = "ON" if visualizer.enabled else "OFF"
        print(f"[Visualizer] Waypoint markers {state}")
    elif key == glfw.KEY_R:
        rrt_overlay.toggle()
        state = "ON" if rrt_overlay.enabled else "OFF"
        print(f"[Visualizer] RRT tree overlay {state}")


def rrt_visualization_callback(planner):
    """Callback for real-time RRT tree visualization during planning."""
    if viewer_handle is None or not viewer_handle.is_running():
        return
    rrt_overlay.update(planner)
    visualizer._render()
    viewer_handle.sync()


with mujoco.viewer.launch_passive(model, data, key_callback=handle_key) as viewer:
    viewer_handle = viewer
    visualizer.attach(viewer)

    # Set up RRT visualization callback
    controller.global_planner.set_rrt_callback(rrt_visualization_callback)

    # Plan to goals (RRT tree will be visualized in real-time)
    controller.plan_to_goals(["serving_position2", "serving_position1", "serving_position4", "serving_position5", "serving_position3"])

    # Clear RRT tree after planning (keep only final path markers)
    rrt_overlay._tree = None

    # Get MPPI debug instance (if enabled in planners/controllers/mppi/core.py)
    mppi_debug = getattr(controller.local_planner.mppi, 'debug', None)

    while viewer.is_running():
        # Only compute new control every N steps
        if control_step_counter % CONTROL_EVERY_N_STEPS == 0:
            control = controller.execute_step()
            # Render MPPI debug visualizations with callback to refresh waypoint overlay
            if mppi_debug is not None:
                mppi_debug.visualize(data, viewer, on_complete=visualizer.refresh_overlay)
        control_step_counter += 1

        mujoco.mj_step(model, data)
        sim_speed_overlay.tick(data.time)

        sim_speed_overlay.draw(viewer)  # Show sim speed vs wall-time
        viewer.sync()
        step_count += 1
