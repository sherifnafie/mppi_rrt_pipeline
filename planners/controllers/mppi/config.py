import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union


PathInput = Union[Sequence[dict], Sequence[np.ndarray], Callable[[float], np.ndarray]]

# Number of base DOFs (x, y, yaw)
BASE_DOFS = 3


@dataclass
class MPPIConfig:
    horizon: int = 60  # ~0.24s at dt=0.004; short enough for real-time, long enough to see obstacles
    num_samples: int = 96  # more samples to cover a longer horizon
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
    desired_speed: float = 1.2  # meters per second along the path
    continuous_samples: int = 96  # discretization for callable/continuous paths
    active_dofs: Optional[Sequence[int]] = None  # if set, only these qpos (and matching actuators) are used
    ee_body_name: Optional[str] = None  # used for spill/tilt cost; can be None to disable

    # Base path tracking weights (per DOF: x, y, yaw)
    # This is the PRIMARY cost for following the global path reference trajectory
    # cost += sum(base_tracking_weight[i] * (current_base[i] - reference[i])²)
    # Higher = stronger path following
    # Note: x,y are in meters, yaw is in radians - may want different weights
    base_tracking_weight: Union[float, Sequence[float]] = field(
        default_factory=lambda: np.array([6.0, 6.0, 2.5])  # yaw scaled down to reflect rad vs m
    )

    # Arm pose cost: incentivize keeping arm in a tucked/default pose during navigation
    # This is the desired arm joint positions (for DOFs >= BASE_DOFS)
    tucked_arm_pose: Optional[Sequence[float]] = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0])  # default tucked pose for first arm joints; padded as needed
    )
    arm_pose_weight: float = 0.05  # weight for arm pose cost (keep tucked without fighting base tracking)
