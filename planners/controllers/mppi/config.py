import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union


PathInput = Sequence[Union[dict, np.ndarray, Sequence[float]]]

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


@dataclass
class MPPIConfig:
    horizon: int = 32
    num_samples: int = 2048
    temperature: float = 20.0
    noise_sigma: Union[float, Sequence[float], np.ndarray] = field(
        default_factory=lambda: np.array([
            0.35,  # base x vel noise (m/s)   (<< 1.0 to avoid clipping)
            0.35,  # base y vel noise (m/s)
            0.35,  # base yaw vel noise (rad/s)
            0.15,  # arm joint noise (rad) - repeated to pad to nu
            0.15,
            0.15,
            0.15,
            0.15,
            0.15,
            0.15,
            0.1,
            0.1,
        ])
    )

    control_penalty: float = 0.08
    collision_penalty: float = 1e9
    spill_penalty: float = 200.0
    terminal_weight: float = 30.0
    desired_speed: float = 0.5  # meters per second along the path
    active_dofs: Optional[Sequence[int]] = None  # if set, only these qpos (and matching actuators) are used
    ee_body_name: Optional[str] = None  # used for spill/tilt cost; can be None to disable

    # Base path tracking weights (per DOF: x, y, yaw)
    # This is the PRIMARY cost for following the global path reference trajectory
    # cost += sum(base_tracking_weight[i] * (current_base[i] - reference[i])²)
    # Higher = stronger path following
    # Note: x,y are in meters, yaw is in radians - may want different weights
    base_tracking_weight: Union[float, Sequence[float]] = field(
        default_factory=lambda: np.array([60.0, 60.0, 15])  # yaw scaled down to reflect rad vs m
    )

    # Arm pose cost: incentivize keeping arm in a tucked/default pose during navigation.
    # Default is all zeros (straight arm up). Set to None to pull from model numeric (tucked_arm_pose).
    # Values are padded/truncated to match the arm DOF count.
    tucked_arm_pose: Optional[Sequence[float]] = field(default_factory=lambda: np.zeros(1, dtype=float))
    arm_pose_weight: float = 1.5  # weight for arm pose cost (keep tucked without fighting base tracking)

    # Near-goal behavior: switch from path-tracking to direct goal-seeking
    near_goal_distance: float = 0.25  # meters of remaining path distance to treat as near-goal
    near_goal_noise_scale: float = 0.5  # multiply base noise_sigma by this when near-goal
    near_goal_arm_noise_scale: float = 0.5  # multiply arm noise_sigma by this when near-goal (lower since nominal is now strong)
    near_goal_arm_weight: Optional[float] = 2.0  # cost weight for arm pose error when near-goal (higher to prioritize arm positioning)
    near_goal_base_speed: float = 0.25  # m/s cap for base XY velocity when near-goal
    near_goal_yaw_speed: float = 0.6  # rad/s cap for base yaw velocity when near-goal
    near_goal_arm_speed_factor: float = 1.5  # proportional gain for arm velocity (rad/s per rad error). Higher = faster arm motion.
