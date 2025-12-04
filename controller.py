import yaml
import numpy as np
from planners.global_planner import GlobalPlanner
from planners.local_planner import LocalPlanner
import time # DEBUG

class BartenderController:
    """
    Main controller that coordinates global and local planning.
    """

    def __init__(self, model, data, scene_name, goal_config_path="config/goals.yaml"):
        """
        Initialize the bartender controller.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            scene_name: Name of the scene (e.g., "bartender_scene.xml")
            goal_config_path: Path to goal configuration file
        """
        self.model = model
        self.data = data
        self.scene_name = scene_name

        self.goals = self._load_goals(goal_config_path, scene_name)
        self.global_planner = GlobalPlanner(model, data)
        self.local_planner = LocalPlanner(model, data)

        self.current_path = None
        self.visualizer = None

        self.last_step_time = None # DEBUG
        self.filtered_freq = None  # DEBUG

    def _load_goals(self, config_path, scene_name):
        """Load goal configurations from file for the specified scene."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        if "goals" not in config:
            raise ValueError("Goal config missing 'goals' key")

        # Normalize scene name: strip "scenes/" prefix if present
        import os
        normalized_name = os.path.basename(scene_name)

        if normalized_name not in config["goals"]:
            raise ValueError(f"Scene '{normalized_name}' not found in goal configuration. "
                           f"Available scenes: {list(config['goals'].keys())}")

        goals = config["goals"][normalized_name]
        print(f"[Controller] Loaded {len(goals)} goals for scene '{normalized_name}'")
        return goals

    def get_goal(self, name):
        """Get a specific goal by name."""
        if name not in self.goals:
            raise ValueError(f"Goal '{name}' not found in configuration")
        return self.goals[name]

    def plan_to_goal(self, goal_name):
        """
        Plan a path to a named goal.

        Args:
            goal_name: Name of the target goal
        """
        current_state = self._get_current_state()
        goal_cfg = self.get_goal(goal_name)
        if "qpos" not in goal_cfg:
            raise ValueError(f"Goal '{goal_name}' missing required 'qpos' (length {self.model.nq})")
        goal_qpos = np.array(goal_cfg["qpos"], dtype=float)

        print(f"[Controller] Planning path to goal '{goal_name}'")
        self.current_path = self.global_planner.plan(current_state["qpos"], goal_qpos)
        self.local_planner.set_path(self.current_path)

        if self.visualizer:
            self.visualizer.visualize_path(self.current_path, 0)

    def execute_step(self):
        """
        Execute one step of the control loop.
        Returns the control command and prints the loop frequency.
        """

        # --- Frequency Debugging ---
        now = time.time()

        if self.last_step_time is not None:
            dt = now - self.last_step_time
            freq = 1.0 / dt if dt > 0 else 0.0

            # Optional smoothing (EMA)
            alpha = 0.1
            if self.filtered_freq is None:
                self.filtered_freq = freq
            else:
                self.filtered_freq = (1 - alpha) * self.filtered_freq + alpha * freq

            print(f"[DEBUG] Control loop freq: {self.filtered_freq:.1f} Hz (instant: {freq:.1f} Hz)")

        self.last_step_time = now
        # ---------------------------

        if self.current_path is None:
            return None

        current_state = self._get_current_state()
        control = self.local_planner.compute_control(current_state, self.current_path)

        if control is not None:
            self._apply_control(control)

        if self.visualizer:
            self.visualizer.visualize_path(
                self.current_path,
                int(self.local_planner.path_progress)
            )

        return control


    def _get_current_state(self):
        """
        Get the current robot configuration (qpos).
        """
        return {
            "qpos": np.copy(self.data.qpos)
        }

    def _apply_control(self, control):
        """
        Apply control command to the robot.
        """
        control = np.asarray(control).flatten()

        ctrl = np.zeros(self.model.nu)

        # Base actuators (velocity control)
        base_len = min(3, control.shape[0])
        ctrl[:base_len] = control[:base_len]

        # Arm actuators (position control): send position targets (current + delta)
        pos_ctrl_len = min(self.model.nu - 3, control.shape[0] - base_len)
        if pos_ctrl_len > 0:
            current_qpos = self.data.qpos[3 : 3 + pos_ctrl_len]
            ctrl[3 : 3 + pos_ctrl_len] = current_qpos + control[base_len : base_len + pos_ctrl_len]

        # Clip to actuator ctrl ranges
        low = self.model.actuator_ctrlrange[:, 0]
        high = self.model.actuator_ctrlrange[:, 1]
        ctrl = np.clip(ctrl, low, high)

        self.data.ctrl[: self.model.nu] = ctrl
