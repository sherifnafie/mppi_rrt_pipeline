# Prevent JAX from preallocating all GPU memory (helps avoid cuSolver errors)
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import mujoco
import mujoco.viewer
import glfw
import sys
from controller import BartenderController
from utils.visualizer import WaypointVisualizer, RealTimeRateOverlay

if len(sys.argv) == 1:
    model_name = "scenes/bartender_scene.xml"
else:
    model_name = sys.argv[1]

model = mujoco.MjModel.from_xml_path(model_name)
data  = mujoco.MjData(model)

# === CONTROL FREQUENCY ===
# Run MPPI every N simulation steps (1 = every step, 25 = every 25th step @ 0.1s intervals)
# Lower = more responsive but slower sim; Higher = faster sim but less responsive
CONTROL_EVERY_N_STEPS = 10

controller = BartenderController(model, data, model_name,
                                 control_every_n_steps=CONTROL_EVERY_N_STEPS)
visualizer = WaypointVisualizer(controller.goals, model)
controller.visualizer = visualizer
sim_speed_overlay = RealTimeRateOverlay(label="Sim Hz")

step_count = 0
control_step_counter = 0
def handle_key(key):
    if key == glfw.KEY_DELETE:
        visualizer.toggle()
        state = "ON" if visualizer.enabled else "OFF"
        print(f"[Visualizer] Waypoint markers {state}")


with mujoco.viewer.launch_passive(model, data, key_callback=handle_key) as viewer:
    visualizer.attach(viewer)
    controller.plan_to_goals(["serving_position2", "serving_position1", "serving_position3"])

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
