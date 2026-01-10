import yaml
import numpy as np
from typing import List
from planners.global_planner import GlobalPlanner
from planners.local_planner import LocalPlanner

class BartenderController:
    """
    Main controller that coordinates global and local planning.
    """

    def __init__(
        self,
        model,
        data,
        scene_name,
        goal_config_path="config/goals.yaml",
        control_every_n_steps: int = 1,
        mppi_config=None,
        mppi_seed: int = 0,
    ):
        """
        Initialize the bartender controller.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            scene_name: Name of the scene (e.g., "bartender_scene.xml")
            goal_config_path: Path to goal configuration file
            control_every_n_steps: Number of simulation steps between control updates.
                This is passed to the local planner so MPPI rollouts use the correct
                effective timestep (dt = control_every_n_steps * model.opt.timestep).
            mppi_config: Optional MPPIConfig override (horizon, samples, etc.).
            mppi_seed: Random seed for MPPI rollouts.
        """
        self.model = model
        self.data = data
        self.scene_name = scene_name
        self.control_every_n_steps = control_every_n_steps

        self.goals = self._load_goals(goal_config_path, scene_name)
        self.global_planner = GlobalPlanner(model, data)
        self.local_planner = LocalPlanner(
            model,
            data,
            control_every_n_steps=control_every_n_steps,
            mppi_config=mppi_config,
            mppi_seed=mppi_seed,
        )

        self.current_path = None
        self.visualizer = None

        # Sequential goals state
        self.goal_sequence: List[str] = []
        self.current_goal_index: int = 0
        self.sequence_active: bool = False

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
        self.local_planner.set_path(self.current_path, goal_qpos=goal_qpos)

        if self.visualizer:
            self.visualizer.visualize_path(self.current_path, 0)

    def plan_to_goals(self, goal_names: List[str]):
        """
        Plan and execute a sequence of goals.

        Args:
            goal_names: List of goal names to visit in order
        """
        if not goal_names:
            print("[Controller] Empty goal sequence")
            return

        # Validate all goals exist
        for name in goal_names:
            if name not in self.goals:
                raise ValueError(f"Goal '{name}' not found. Available: {list(self.goals.keys())}")

        self.goal_sequence = goal_names
        self.current_goal_index = 0
        self.sequence_active = True
        print(f"[Controller] Starting goal sequence: {goal_names}")
        self._plan_to_current_goal()

    def _plan_to_current_goal(self):
        """Plan to the current goal in the sequence."""
        if self.current_goal_index >= len(self.goal_sequence):
            self.sequence_active = False
            print("[Controller] All goals in sequence completed!")
            return False

        goal_name = self.goal_sequence[self.current_goal_index]
        print(f"[Controller] Goal {self.current_goal_index + 1}/{len(self.goal_sequence)}: '{goal_name}'")
        self.plan_to_goal(goal_name)
        return True

    def _check_and_advance_goal(self, current_state):
        """Check if current goal is reached and advance to next if so."""
        if not self.sequence_active:
            return False

        goal_name = self.goal_sequence[self.current_goal_index]
        goal_config = self.goals[goal_name]
        goal_qpos = np.array(goal_config["qpos"], dtype=float)
        wait_for_arm = goal_config.get("wait_for_arm", True)  # Default: wait for arm

        if self.local_planner.is_goal_reached(current_state, goal_qpos,
                                               wait_for_arm=wait_for_arm):
            print(f"[Controller] Goal '{goal_name}' reached!")
            self.current_goal_index += 1
            self._plan_to_current_goal()
            return True

        return False

    def execute_step(self):
        """
        Execute one step of the control loop.
        Returns the control command. Debug info is printed by MPPIDebug if enabled.
        """
        if self.current_path is None:
            return None

        current_state = self._get_current_state()

        # Check if current goal reached and advance to next
        if self.sequence_active:
            self._check_and_advance_goal(current_state)

        control = self.local_planner.compute_control(current_state, self.current_path)

        if control is not None:
            self._apply_control(control)

        if self.visualizer:
            self.visualizer.visualize_path(
                self.current_path,
                self.local_planner.path_index
            )
            # Ensure overlays are redrawn even if another component cleared user geoms.
            self.visualizer.refresh_overlay()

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
        # MPPI outputs velocity (rad/s), so multiply by control_dt to get position delta.
        # control_dt = N * simulation_timestep, where N = control_every_n_steps.
        pos_ctrl_len = min(self.model.nu - 3, control.shape[0] - base_len)
        if pos_ctrl_len > 0:
            current_qpos = self.data.qpos[3 : 3 + pos_ctrl_len]
            arm_velocity = control[base_len : base_len + pos_ctrl_len]
            control_dt = self.model.opt.timestep * self.control_every_n_steps

            # Damping compensation: position actuators with high joint damping have
            # first-order lag with time constant tau = damping/kp. The actual position
            # change is: actual = commanded * (1 - exp(-dt/tau)).
            # To achieve the intended position change, we scale up the command:
            # commanded = intended / (1 - exp(-dt/tau))
            # We compute this per-actuator using the model's damping and actuator gains.
            arm_actuator_ids = np.arange(base_len, base_len + pos_ctrl_len)
            position_delta = arm_velocity * control_dt

            for i, act_id in enumerate(arm_actuator_ids):
                # Get the joint this actuator controls
                jnt_id = self.model.actuator_trnid[act_id, 0]
                damping = self.model.dof_damping[jnt_id]
                kp = self.model.actuator_gainprm[act_id, 0]  # kp is first gain param for position actuator

                if kp > 0 and damping > 0:
                    tau = damping / kp  # time constant
                    # Compensation factor: 1 / (1 - exp(-dt/tau))
                    exp_factor = np.exp(-control_dt / tau)
                    compensation = 1.0 / max(1.0 - exp_factor, 0.01)  # Clamp to avoid division issues
                    position_delta[i] *= compensation

            ctrl[3 : 3 + pos_ctrl_len] = current_qpos + position_delta

        # Clip to actuator ctrl ranges
        low = self.model.actuator_ctrlrange[:, 0]
        high = self.model.actuator_ctrlrange[:, 1]
        ctrl = np.clip(ctrl, low, high)

        self.data.ctrl[: self.model.nu] = ctrl
