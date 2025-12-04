import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union


PathInput = Union[Sequence[dict], Sequence[np.ndarray], Callable[[float], np.ndarray]]


@dataclass
class MPPIConfig:
    horizon: int = 32  # planning horizon (number of timesteps)
    num_samples: int = 128
    temperature: float = 1.0  # soft-min weight temperature (lambda in MPPI literature)
    noise_sigma: Union[float, Sequence[float], np.ndarray] = field(
        default_factory=lambda: np.array([
            6,  # base x noise
            6,  # base y noise
            1.5,  # base yaw noise
            0.001,  # joint 1 noise
            0.001,  # joint 2 noise
            0.001,  # joint 3 noise
        ])
    )

    control_penalty: float = 1e-1
    collision_penalty: float = 1e6
    spill_penalty: float = 50.0
    terminal_weight: float = 30.0
    desired_speed: float = 5.0  # distance meters per second along the path
    continuous_samples: int = 96  # discretization for callable/continuous paths
    active_dofs: Optional[Sequence[int]] = None  # if set, only these qpos (and matching actuators) are used
    # ee_body_name: Optional[str] = "link_gripper"  # used for spill/tilt cost; can be None to disable
    ee_body_name: Optional[str] = None  # used for spill/tilt cost; can be None to disable
