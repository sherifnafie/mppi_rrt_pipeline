import mujoco
import mujoco.viewer
import numpy as np

# Load model
model = mujoco.MjModel.from_xml_path("scenes/bartender_scene_v2.xml")
data = mujoco.MjData(model)

# Instructions:
# 1. Run script.
# 2. Double-click the robot in the viewer to select it.
# 3. Hold 'Ctrl' + Right Click to rotate joints / Left Click to drag body.
# 4. Press 'SPACE' to print the current configuration.

def key_callback(keycode):
    if keycode == 32: # Spacebar
        print("\n=== CAPTURED CONFIGURATION (Copy this) ===")
        # formatting to make it easy to copy-paste into python
        print(f"q = np.array({np.array2string(data.qpos, separator=',')})")
        print("==========================================\n")

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    print("Press SPACE to print current qpos...")
    while viewer.is_running():
        # We DO NOT step the physics (mj_step). 
        # We just want to move the robot manually with the mouse (Kinematic mode).
        # However, to make mouse interaction work without physics, we usually need fwd dynamics 
        # or we just let gravity settle it.
        # Actually, for pure posing, we can just run forward kinematics:
        
        mujoco.mj_step(model, data) # Step needed to let mouse interaction work
        viewer.sync()