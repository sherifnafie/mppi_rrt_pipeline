import yaml
import numpy as np
from planners.global_planner import GlobalPlanner
from planners.local_planner import LocalPlanner

class BartenderController:
    """
    Main controller that coordinates global and local planning.
    """

    def __init__(self, model, data, waypoint_config_path="config/waypoints.yaml"):
        """
        Initialize the bartender controller.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            waypoint_config_path: Path to waypoint configuration file
        """
        self.model = model
        self.data = data

        self.waypoints = self._load_waypoints(waypoint_config_path)
        self.global_planner = GlobalPlanner(model, data)
        self.local_planner = LocalPlanner(model, data)

        self.current_path = None
        self.visualizer = None

    def _load_waypoints(self, config_path):
        """Load waypoints from configuration file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"[Controller] Loaded {len(config['waypoints'])} waypoints")
        return config['waypoints']

    def get_waypoint(self, name):
        """Get a specific waypoint by name."""
        if name not in self.waypoints:
            raise ValueError(f"Waypoint '{name}' not found in configuration")
        return self.waypoints[name]

    def plan_to_waypoint(self, waypoint_name):
        """
        Plan a path to a named waypoint.

        Args:
            waypoint_name: Name of the target waypoint
        """
        current_state = self._get_current_state()
        goal_wp = self.get_waypoint(waypoint_name)
        if "qpos" not in goal_wp:
            raise ValueError(f"Waypoint '{waypoint_name}' missing required 'qpos' (length {self.model.nq})")
        goal_qpos = np.array(goal_wp["qpos"], dtype=float)

        print(f"[Controller] Planning path to waypoint '{waypoint_name}'")
        self.current_path = self.global_planner.plan(current_state["qpos"], goal_qpos)
        self.local_planner.reset()

        if self.visualizer:
            self.visualizer.visualize_path(self.current_path, 0)

    def execute_step(self):
        """
        Execute one step of the control loop.

        Returns:
            Control command or None if no active path
        """
        if self.current_path is None:
            return None

        current_state = self._get_current_state()
        control = self.local_planner.compute_control(current_state, self.current_path)

        if control is not None:
            self._apply_control(control)

        if self.visualizer:
            self.visualizer.visualize_path(
                self.current_path,
                self.local_planner.current_waypoint_idx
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
        Placeholder implementation - prints control.
        """
        # TODO
        print(f"[Controller] Applying control: {control}")
        pass
