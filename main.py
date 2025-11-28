import mujoco
import mujoco.viewer
import glfw
from controller import BartenderController
from utils.visualizer import WaypointVisualizer

model = mujoco.MjModel.from_xml_path("bartender_scene.xml")
data  = mujoco.MjData(model)

controller = BartenderController(model, data)
visualizer = WaypointVisualizer(controller.waypoints, model)
controller.visualizer = visualizer

step_count = 0
def handle_key(key):
    if key == glfw.KEY_DELETE:
        visualizer.toggle()
        state = "ON" if visualizer.enabled else "OFF"
        print(f"[Visualizer] Waypoint markers {state}")


with mujoco.viewer.launch_passive(model, data, key_callback=handle_key) as viewer:
    visualizer.attach(viewer)
    controller.plan_to_waypoint("serving_position")

    while viewer.is_running():
        control = controller.execute_step()
        mujoco.mj_step(model, data)
        viewer.sync()
        step_count += 1

