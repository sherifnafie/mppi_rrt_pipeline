import mujoco
import mujoco.viewer
from controller import BartenderController

model = mujoco.MjModel.from_xml_path("bartender_scene.xml")
data  = mujoco.MjData(model)

controller = BartenderController(model, data)

step_count = 0
with mujoco.viewer.launch_passive(model, data) as viewer:
    controller.plan_to_waypoint("serving_position")

    while viewer.is_running():
        control = controller.execute_step()
        mujoco.mj_step(model, data)
        viewer.sync()
        step_count += 1



