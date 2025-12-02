import mujoco as mj
import mujoco.viewer

model = mj.MjModel.from_xml_path("../simple_robot.xml")
data = mj.MjData(model)

with mj.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mj.mj_step(model, data)
        viewer.sync()
