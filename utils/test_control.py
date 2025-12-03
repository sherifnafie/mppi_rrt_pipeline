import mujoco as mj
import mujoco.viewer
import numpy as np
import time

model = mj.MjModel.from_xml_path("simple_robot.xml")
data = mj.MjData(model)

# Sine trajectory parameters
amp = 0.5           # amplitude (radians)
freq = 0.5          # frequency (Hz)
offset = 0.0        # center position

start_time = time.time()

with mj.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t = time.time() - start_time

        # Desired joint angle = offset + amplitude * sin(2π f t)
        desired_angle = offset + amp * np.sin(2 * np.pi * freq * t)

        # Position actuator command (in radians)
        data.ctrl[3] = 1.5*desired_angle
        data.ctrl[4] = -desired_angle
        data.ctrl[5] = desired_angle

        mj.mj_step(model, data)
        viewer.sync()