import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union


PathInput = Sequence[Union[dict, np.ndarray, Sequence[float]]]

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


@dataclass
class MPPIConfig:
    horizon: int = 32
    num_samples: int = 12000
    temperature: float = 100.0
    noise_sigma: Union[float, Sequence[float], np.ndarray] = field(
        default_factory=lambda: np.array([
            0.3,  # base x vel noise (m/s)   (<< 1.0 to avoid clipping)
            0.3,  # base y vel noise (m/s)
            0.3,  # base yaw vel noise (rad/s)
            0.2,  # arm joint noise (rad) - repeated to pad to nu
            0.2,
            0.2,
            0.2,
            0.2,
            0.2,
            0.2,
            0.1,
            0.1,
        ])
    )

    control_penalty: float = 0.05
    collision_penalty: float = 1e7
    spill_penalty: float = 450.0
    terminal_weight: float = 90.0
    desired_speed: float = 0.5  # meters per second along the path
    active_dofs: Optional[Sequence[int]] = None  # if set, only these qpos (and matching actuators) are used
    # End-effector body used for spill/tilt cost (drink uprightness).
    # Set to None to disable. "link_gripper" matches the bartender robot end effector.
    ee_body_name: Optional[str] = "link_gripper"
    # Axis in the EE body frame that should align with +world Z (upright drink axis).
    # For the bartender gripper, the local +X axis is the drink axis.
    ee_upright_axis: Optional[Sequence[float]] = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))

    # Base path tracking weights (per DOF: x, y, yaw)
    # This is the PRIMARY cost for following the global path reference trajectory
    # cost += sum(base_tracking_weight[i] * (current_base[i] - reference[i])²)
    # Higher = stronger path following
    # Note: x,y are in meters, yaw is in radians - may want different weights
    base_tracking_weight: Union[float, Sequence[float]] = field(
        default_factory=lambda: np.array([40.0, 40.0, 20.0])  # yaw scaled down to reflect rad vs m
    )

    # Arm pose cost: incentivize keeping arm in a tucked/default pose during navigation.
    # Default rotates the wrist so the gripper's upright axis aligns with +world Z (matches spill cost).
    # Values are padded/truncated to match the arm DOF count.
    tucked_arm_pose: Optional[Sequence[float]] = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.5708, 0.0, 0.0, 0.0], dtype=float)
    )
    arm_pose_weight: float = 35  # weight for arm pose cost (keep tucked without fighting base tracking)

    # Near-goal behavior: switch from path-tracking to direct goal-seeking
    near_goal_distance: float = 0.25  # meters of remaining path distance to treat as near-goal
    near_goal_noise_scale: float = 0.5  # multiply base noise_sigma by this when near-goal
    near_goal_arm_noise_scale: float = 0.5  # multiply arm noise_sigma by this when near-goal (lower since nominal is now strong)
    near_goal_arm_weight: Optional[float] = 2.0  # cost weight for arm pose error when near-goal (higher to prioritize arm positioning)
    near_goal_base_speed: float = 0.2  # m/s cap for base XY velocity when near-goal
    near_goal_yaw_speed: float = 0.5  # rad/s cap for base yaw velocity when near-goal
    near_goal_arm_speed_factor: float = 1.4  # proportional gain for arm velocity (rad/s per rad error). Higher = faster arm motion.
