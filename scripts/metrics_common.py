#!/usr/bin/env python3
import os

# Prevent JAX from preallocating all GPU memory (helps avoid cuSolver errors).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import sys
import time
from typing import Dict, Optional, Sequence

import mujoco
import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from planners.global_planner import GlobalPlanner
from planners.local_planner import LocalPlanner
from planners.controllers import MPPIConfig
import planners.controllers.mppi.core as mppi_core


def disable_mppi_debug() -> None:
    """Disable MPPI debug logging/visualization for batch runs."""
    mppi_core.DEBUG_ENABLED = False


class ProgressBar:
    """Simple progress bar with rate, ETA, and optional status."""

    def __init__(
        self,
        total: int,
        label: str = "",
        width: int = 24,
        unit: str = "it",
    ) -> None:
        self.total = max(int(total), 1)
        self.label = label
        self.width = max(int(width), 8)
        self.unit = unit
        self.start = time.perf_counter()
        self.current = 0
        self.status = ""

    def _format_bar(self) -> str:
        filled = int(self.width * (self.current / self.total))
        return "[" + "#" * filled + "-" * (self.width - filled) + "]"

    def set_status(self, status: str) -> None:
        self.status = status or ""

    def update(self, current: int, status: Optional[str] = None) -> None:
        if status is not None:
            self.set_status(status)
        self.current = min(int(current), self.total)
        elapsed = time.perf_counter() - self.start
        rate = self.current / elapsed if elapsed > 0 else 0.0
        remaining = (self.total - self.current) / rate if rate > 0 else float("inf")
        eta = f"{remaining:6.1f}s" if np.isfinite(remaining) else "  --.-s"
        percent = 100.0 * self.current / self.total
        bar = self._format_bar()
        label = f"{self.label} " if self.label else ""
        status = f" | {self.status}" if self.status else ""
        msg = (
            f"\r{label}{bar} {percent:5.1f}% ({self.current}/{self.total} {self.unit}) | "
            f"{rate:5.2f} {self.unit}/s | ETA {eta}{status}"
        )
        print(msg, end="", flush=True)

    def advance(self, step: int = 1) -> None:
        self.update(self.current + step)

    def close(self) -> None:
        print()


def load_goals(goal_config_path: str, scene_name: str) -> Dict[str, dict]:
    """Load goal configurations from file for the specified scene."""
    with open(goal_config_path, "r") as f:
        config = yaml.safe_load(f)
    if "goals" not in config:
        raise ValueError("Goal config missing 'goals' key")
    normalized_name = os.path.basename(scene_name)
    if normalized_name not in config["goals"]:
        raise ValueError(
            f"Scene '{normalized_name}' not found in goal configuration. "
            f"Available scenes: {list(config['goals'].keys())}"
        )
    return config["goals"][normalized_name]


def get_goal_qpos(goals: Dict[str, dict], goal_name: str, model: mujoco.MjModel) -> np.ndarray:
    """Fetch a goal qpos and validate length."""
    if goal_name not in goals:
        raise ValueError(f"Goal '{goal_name}' not found. Available: {list(goals.keys())}")
    goal_cfg = goals[goal_name]
    if "qpos" not in goal_cfg:
        raise ValueError(f"Goal '{goal_name}' missing required 'qpos' (length {model.nq})")
    qpos = np.asarray(goal_cfg["qpos"], dtype=float)
    if qpos.size != model.nq:
        raise ValueError(f"Goal '{goal_name}' qpos length {qpos.size} != model.nq {model.nq}")
    return qpos


def plan_global_path(
    model: mujoco.MjModel,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    rrt_seed: Optional[int] = None,
) -> list:
    """Compute a global base path using the RRT planner."""
    data = mujoco.MjData(model)
    planner = GlobalPlanner(model, data)
    if rrt_seed is not None:
        planner.rrt.rng = np.random.default_rng(rrt_seed)
    path = planner.plan(start_qpos, goal_qpos)
    if not path:
        raise RuntimeError("Global planner returned an empty path")
    return path


def apply_control(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    control: np.ndarray,
    control_every_n_steps: int,
) -> None:
    """Apply MPPI control to MuJoCo actuators (matches controller._apply_control)."""
    control = np.asarray(control).flatten()
    ctrl = np.zeros(model.nu)

    base_len = min(3, control.shape[0])
    ctrl[:base_len] = control[:base_len]

    pos_ctrl_len = min(model.nu - 3, control.shape[0] - base_len)
    if pos_ctrl_len > 0:
        current_qpos = data.qpos[3 : 3 + pos_ctrl_len]
        arm_velocity = control[base_len : base_len + pos_ctrl_len]
        control_dt = model.opt.timestep * control_every_n_steps

        arm_actuator_ids = np.arange(base_len, base_len + pos_ctrl_len)
        position_delta = arm_velocity * control_dt

        for i, act_id in enumerate(arm_actuator_ids):
            jnt_id = model.actuator_trnid[act_id, 0]
            damping = model.dof_damping[jnt_id]
            kp = model.actuator_gainprm[act_id, 0]

            if kp > 0 and damping > 0:
                tau = damping / kp
                exp_factor = np.exp(-control_dt / tau)
                compensation = 1.0 / max(1.0 - exp_factor, 0.01)
                position_delta[i] *= compensation

        ctrl[3 : 3 + pos_ctrl_len] = current_qpos + position_delta

    low = model.actuator_ctrlrange[:, 0]
    high = model.actuator_ctrlrange[:, 1]
    ctrl = np.clip(ctrl, low, high)
    data.ctrl[: model.nu] = ctrl


def simulate_control_loop(
    model: mujoco.MjModel,
    path: Sequence,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    control_every_n_steps: int,
    mppi_config: MPPIConfig,
    mppi_seed: int,
    max_sim_time: Optional[float] = None,
    num_control_updates: Optional[int] = None,
    warmup_updates: int = 0,
    measure_control_time: bool = False,
    record_base: bool = False,
    check_goal: bool = True,
    wait_for_arm: bool = True,
) -> Dict[str, object]:
    """Run a headless control loop and optionally collect timing and path data."""
    if max_sim_time is None and num_control_updates is None:
        raise ValueError("Provide either max_sim_time or num_control_updates")

    data = mujoco.MjData(model)
    data.qpos[:] = start_qpos
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    local_planner = LocalPlanner(
        model,
        data,
        control_every_n_steps=control_every_n_steps,
        mppi_config=mppi_config,
        mppi_seed=mppi_seed,
    )
    local_planner.set_path(path, goal_qpos=goal_qpos)

    base_path = []
    if record_base:
        base_path.append(np.asarray(data.qpos[:2], dtype=float).copy())

    control_times = []
    success = False
    control_updates = 0

    total_updates = None
    if num_control_updates is not None:
        total_updates = int(num_control_updates) + int(warmup_updates)
        total_steps = total_updates * control_every_n_steps
    else:
        total_steps = int(max_sim_time / model.opt.timestep)

    steps_run = 0
    for step in range(total_steps):
        if step % control_every_n_steps == 0:
            current_state = {"qpos": np.copy(data.qpos)}
            if check_goal and local_planner.is_goal_reached(
                current_state, goal_qpos, wait_for_arm=wait_for_arm
            ):
                success = True
                break

            t0 = time.perf_counter()
            control = local_planner.compute_control(current_state, path)
            t1 = time.perf_counter()

            if measure_control_time and control_updates >= warmup_updates:
                control_times.append(t1 - t0)
            control_updates += 1

            if control is None:
                break
            apply_control(model, data, control, control_every_n_steps)

            if total_updates is not None and control_updates >= total_updates:
                break

        mujoco.mj_step(model, data)
        steps_run += 1
        if record_base:
            base_path.append(np.asarray(data.qpos[:2], dtype=float).copy())

    result = {
        "success": success,
        "control_times": np.asarray(control_times, dtype=float),
        "base_path": np.asarray(base_path, dtype=float) if record_base else None,
        "control_updates": control_updates,
        "steps_run": steps_run,
    }
    return result


def path_cumulative_distances(path_xy: np.ndarray) -> np.ndarray:
    """Compute cumulative distances along a 2D path."""
    if path_xy.size == 0:
        return np.zeros((0,), dtype=float)
    if path_xy.ndim == 1:
        path_xy = path_xy[None, :]
    if path_xy.shape[0] == 1:
        return np.array([0.0], dtype=float)
    diffs = np.diff(path_xy, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    return np.concatenate(([0.0], np.cumsum(seg_lengths)))


def resample_path(
    path_xy: np.ndarray,
    target_distances: np.ndarray,
    distances: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Resample a path at specific arc-length distances (clamped at ends)."""
    if path_xy.size == 0:
        return np.zeros((len(target_distances), 2), dtype=float)
    if path_xy.ndim == 1:
        path_xy = path_xy[None, :]
    if path_xy.shape[0] == 1:
        return np.repeat(path_xy, len(target_distances), axis=0)

    if distances is None:
        distances = path_cumulative_distances(path_xy)

    xs = np.interp(target_distances, distances, path_xy[:, 0], left=path_xy[0, 0], right=path_xy[-1, 0])
    ys = np.interp(target_distances, distances, path_xy[:, 1], left=path_xy[0, 1], right=path_xy[-1, 1])
    return np.stack([xs, ys], axis=1)


def compute_path_mse(
    actual_xy: np.ndarray,
    global_xy: np.ndarray,
    num_samples: int = 200,
) -> float:
    """Compute MSE between actual and global paths sampled along global distance."""
    actual_xy = np.asarray(actual_xy, dtype=float)
    global_xy = np.asarray(global_xy, dtype=float)
    if actual_xy.size == 0 or global_xy.size == 0:
        return float("nan")

    global_distances = path_cumulative_distances(global_xy)
    if global_distances.size == 0 or global_distances[-1] <= 0:
        return 0.0

    target = np.linspace(0.0, global_distances[-1], num_samples)
    global_resampled = resample_path(global_xy, target, distances=global_distances)
    actual_resampled = resample_path(actual_xy, target)

    diffs = actual_resampled - global_resampled
    return float(np.mean(np.sum(diffs * diffs, axis=1)))
