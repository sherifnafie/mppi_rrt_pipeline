import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union


PathInput = Sequence[Union[dict, np.ndarray, Sequence[float]]]

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


@dataclass
class MPPIConfig:
    horizon: int = 64  # ~0.16s at dt=0.004; short enough for real-time, long enough to see obstacles
    num_samples: int = 512  # more samples to cover a longer horizon
    temperature: float = 1.0  # soft-min weight temperature (lambda in MPPI literature)
    noise_sigma: Union[float, Sequence[float], np.ndarray] = field(
        default_factory=lambda: np.array([
            2.5,  # base x velocity noise (m/s)
            2.5,  # base y velocity noise (m/s)
            2.5,  # base yaw velocity noise (rad/s)
            0.05,  # arm joint noise (rad) - repeated to pad to nu
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
        ])
    )

    control_penalty: float = 0.02
    collision_penalty: float = 1e4
    spill_penalty: float = 200.0
    terminal_weight: float = 80.0
    desired_speed: float = 2  # meters per second along the path
    active_dofs: Optional[Sequence[int]] = None  # if set, only these qpos (and matching actuators) are used
    ee_body_name: Optional[str] = None  # used for spill/tilt cost; can be None to disable

    # Base path tracking weights (per DOF: x, y, yaw)
    # This is the PRIMARY cost for following the global path reference trajectory
    # cost += sum(base_tracking_weight[i] * (current_base[i] - reference[i])²)
    # Higher = stronger path following
    # Note: x,y are in meters, yaw is in radians - may want different weights
    base_tracking_weight: Union[float, Sequence[float]] = field(
        default_factory=lambda: np.array([6.0, 6.0, 0.5])  # yaw scaled down to reflect rad vs m
    )

    # Arm pose cost: incentivize keeping arm in a tucked/default pose during navigation
    # If None, MPPI will try to read a tucked pose from the model's custom numeric (tucked_arm_pose).
    # This is the desired arm joint positions (for DOFs >= BASE_DOFS)
    tucked_arm_pose: Optional[Sequence[float]] = None
    arm_pose_weight: float = 0.05  # weight for arm pose cost (keep tucked without fighting base tracking)

    # Near-goal behavior: scale noise down and bias arm towards goal pose
    near_goal_distance: float = 0.25  # meters of remaining path distance to treat as near-goal
    near_goal_noise_scale: float = 0.25  # multiply noise_sigma by this when near-goal
    near_goal_arm_weight: Optional[float] = 0.15  # if set, overrides arm_pose_weight when near-goal
    near_goal_base_speed: float = 0.3  # m/s cap for base XY when near-goal
    near_goal_yaw_speed: float = 0.8  # rad/s cap for base yaw when near-goal
