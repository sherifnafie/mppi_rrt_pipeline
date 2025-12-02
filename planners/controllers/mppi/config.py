import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union


PathInput = Union[Sequence[dict], Sequence[np.ndarray], Callable[[float], np.ndarray]]


@dataclass
class MPPIConfig:
    horizon: int = 24
    num_samples: int = 256
    temperature: float = 1.0  # soft-min weight temperature (lambda in MPPI literature)
    noise_sigma: float = 0.2
    control_penalty: float = 1e-3
    collision_penalty: float = 1e4
    spill_penalty: float = 50.0
    terminal_weight: float = 20.0
    waypoints_per_second: float = 1.0
    min_progress_rate: float = 0.4
    max_progress_rate: float = 3.5
    speed_time_horizon: float = 2.0  # seconds used to pick a comfortable speed
    continuous_samples: int = 96  # discretization for callable/continuous paths
    active_dofs: Optional[Sequence[int]] = None  # if set, only these qpos (and matching actuators) are used
    ee_body_name: Optional[str] = "link_gripper"  # used for spill/tilt cost; can be None to disable
