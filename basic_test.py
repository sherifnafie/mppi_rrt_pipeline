import mujoco
import mujoco.viewer
from controller import BartenderController

model = mujoco.MjModel.from_xml_path("bartender_scene.xml")
data  = mujoco.MjData(model)

controller = BartenderController(model, data)

print("\n=== Bartender Robot Controller Demo ===")
print("Planning path to 'glass_pickup' waypoint...")
controller.plan_to_waypoint("glass_pickup")

step_count = 0
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        control = controller.execute_step()

        if control is None and step_count > 100:
            print("\nPath execution complete. Planning to 'serving_position'...")
            controller.plan_to_waypoint("serving_position")

        mujoco.mj_step(model, data)
        viewer.sync()
        step_count += 1



