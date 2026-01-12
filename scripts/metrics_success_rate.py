#!/usr/bin/env python3
import argparse
import os

import mujoco
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics_common import (
    PhaseTracker,
    ProgressBar,
    disable_mppi_debug,
    get_goal_qpos,
    load_goals,
    plan_global_path,
    print_run_header,
    simulate_control_loop,
)
from planners.controllers import MPPIConfig

IEEE_FIGSIZE = (3.5, 6.0)
IEEE_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "lines.linewidth": 1.5,
    "lines.markersize": 5.0,
}
plt.rcParams.update(IEEE_STYLE)

DEFAULT_HORIZONS = [8, 12, 16, 24, 32, 40, 48, 64]
DEFAULT_ROLLOUTS = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
DEFAULT_REPEATS = 5
DEFAULT_FIXED_ROLLOUTS = 2048
DEFAULT_FIXED_HORIZON = 32
DEFAULT_MAX_SIM_TIME = 35.0


def run_success_sweep(
    model,
    path,
    start_qpos,
    goal_qpos,
    values,
    fixed_rollouts,
    fixed_horizon,
    trials,
    max_sim_time,
    control_every_n_steps,
    seed_base,
    wait_for_arm,
    sweep_label,
):
    success_rates = []
    success_counts = []
    total = len(values)
    bar = ProgressBar(total, label=sweep_label, unit="pt", num_trials=trials)
    for idx, value in enumerate(values):
        successes = 0
        if fixed_horizon is None:
            horizon = value
            rollouts = fixed_rollouts
        else:
            horizon = fixed_horizon
            rollouts = value

        bar.set_status(f"h={horizon} r={rollouts}")
        bar.update(idx, trial=0)

        for trial in range(trials):
            bar.update(idx, trial=trial)
            cfg = MPPIConfig(horizon=int(horizon), num_samples=int(rollouts))
            result = simulate_control_loop(
                model=model,
                path=path,
                start_qpos=start_qpos,
                goal_qpos=goal_qpos,
                control_every_n_steps=control_every_n_steps,
                mppi_config=cfg,
                mppi_seed=int(seed_base + trial),
                max_sim_time=max_sim_time,
                measure_control_time=False,
                record_base=False,
                check_goal=True,
                wait_for_arm=wait_for_arm,
            )
            if result["success"]:
                successes += 1
        success_counts.append(successes)
        success_rates.append(successes / max(trials, 1))
        bar.advance()
    bar.close()
    return success_rates, success_counts


def plot_success_rates(
    horizons,
    horizon_rates,
    rollouts,
    rollout_rates,
    fixed_rollouts,
    fixed_horizon,
    output_path,
    title_suffix,
):
    fig, axes = plt.subplots(2, 1, figsize=IEEE_FIGSIZE)

    axes[0].plot(horizons, np.array(horizon_rates) * 100.0, marker="o")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Horizon length (steps)")
    axes[0].set_ylabel("Success rate (%)")
    suffix = title_suffix or ""
    axes[0].set_title(f"Fixed rollouts = {fixed_rollouts}{suffix}")
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    axes[1].plot(rollouts, np.array(rollout_rates) * 100.0, marker="o", color="tab:green")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of rollouts")
    axes[1].set_ylabel("Success rate (%)")
    axes[1].set_title(f"Fixed horizon = {fixed_horizon}{suffix}")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure success rate vs horizon/rollouts.")
    parser.add_argument("--scene", default="scenes/bartender_scene_v2.xml")
    parser.add_argument("--goal-config", default="config/goals.yaml")
    parser.add_argument("--start-goal", default="serving_position2")
    parser.add_argument("--goal", default="serving_position1")
    parser.add_argument("--control-every-n-steps", type=int, default=15)
    parser.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    parser.add_argument("--rollouts", type=int, nargs="+", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--fixed-rollouts", type=int, default=DEFAULT_FIXED_ROLLOUTS)
    parser.add_argument("--fixed-horizon", type=int, default=DEFAULT_FIXED_HORIZON)
    parser.add_argument("--trials", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--max-sim-time", type=float, default=DEFAULT_MAX_SIM_TIME)
    parser.add_argument("--rrt-seed", type=int, default=0)
    parser.add_argument("--mppi-seed", type=int, default=0)
    parser.add_argument("--output-dir", default="metrics_outputs")
    parser.add_argument("--skip-preview", action="store_true")
    args = parser.parse_args()

    disable_mppi_debug()
    os.makedirs(args.output_dir, exist_ok=True)

    # Print run summary
    print_run_header(
        title="MPPI Success Rate Metrics",
        scene=args.scene,
        start_goal=args.start_goal,
        goal=args.goal,
        horizons=args.horizons,
        rollouts=args.rollouts,
        fixed_rollouts=args.fixed_rollouts,
        fixed_horizon=args.fixed_horizon,
        trials=args.trials,
        skip_preview=args.skip_preview,
    )

    # Setup phase tracking
    phases = ["Planning", "Preview", "Horizon sweep", "Rollout sweep", "Save results"]
    tracker = PhaseTracker(phases)

    # Phase 1: Planning
    tracker.start_phase("Planning global path")
    model = mujoco.MjModel.from_xml_path(args.scene)
    goals = load_goals(args.goal_config, args.scene)
    start_qpos = get_goal_qpos(goals, args.start_goal, model)
    goal_qpos = get_goal_qpos(goals, args.goal, model)
    wait_for_arm = goals.get(args.goal, {}).get("wait_for_arm", True)
    path = plan_global_path(model, start_qpos, goal_qpos, rrt_seed=args.rrt_seed)

    # Phase 2: Preview
    if not args.skip_preview:
        tracker.start_phase("Preview sweep (quick sanity check)")
        preview_horizons = [args.horizons[0], args.horizons[-1]] if len(args.horizons) >= 2 else args.horizons
        preview_rollouts = [args.rollouts[0], args.rollouts[-1]] if len(args.rollouts) >= 2 else args.rollouts
        preview_trials = min(2, args.trials)

        preview_horizon_rates, _ = run_success_sweep(
            model,
            path,
            start_qpos,
            goal_qpos,
            preview_horizons,
            fixed_rollouts=args.fixed_rollouts,
            fixed_horizon=None,
            trials=preview_trials,
            max_sim_time=args.max_sim_time,
            control_every_n_steps=args.control_every_n_steps,
            seed_base=args.mppi_seed,
            wait_for_arm=wait_for_arm,
            sweep_label="  Horizons",
        )
        preview_rollout_rates, _ = run_success_sweep(
            model,
            path,
            start_qpos,
            goal_qpos,
            preview_rollouts,
            fixed_rollouts=None,
            fixed_horizon=args.fixed_horizon,
            trials=preview_trials,
            max_sim_time=args.max_sim_time,
            control_every_n_steps=args.control_every_n_steps,
            seed_base=args.mppi_seed,
            wait_for_arm=wait_for_arm,
            sweep_label="  Rollouts",
        )

        preview_path = os.path.join(args.output_dir, "preview_success_rate.png")
        plot_success_rates(
            preview_horizons,
            preview_horizon_rates,
            preview_rollouts,
            preview_rollout_rates,
            args.fixed_rollouts,
            args.fixed_horizon,
            preview_path,
            title_suffix=" (preview)",
        )
        print(f"  Saved: {preview_path}")
    else:
        tracker.skip_phase("Preview sweep")

    # Phase 3: Full horizon sweep
    tracker.start_phase(f"Horizon sweep ({len(args.horizons)} points x {args.trials} trials)")
    horizon_rates, horizon_counts = run_success_sweep(
        model,
        path,
        start_qpos,
        goal_qpos,
        args.horizons,
        fixed_rollouts=args.fixed_rollouts,
        fixed_horizon=None,
        trials=args.trials,
        max_sim_time=args.max_sim_time,
        control_every_n_steps=args.control_every_n_steps,
        seed_base=args.mppi_seed,
        wait_for_arm=wait_for_arm,
        sweep_label="  Progress",
    )

    # Phase 4: Full rollout sweep
    tracker.start_phase(f"Rollout sweep ({len(args.rollouts)} points x {args.trials} trials)")
    rollout_rates, rollout_counts = run_success_sweep(
        model,
        path,
        start_qpos,
        goal_qpos,
        args.rollouts,
        fixed_rollouts=None,
        fixed_horizon=args.fixed_horizon,
        trials=args.trials,
        max_sim_time=args.max_sim_time,
        control_every_n_steps=args.control_every_n_steps,
        seed_base=args.mppi_seed,
        wait_for_arm=wait_for_arm,
        sweep_label="  Progress",
    )

    # Phase 5: Save results
    tracker.start_phase("Saving results")
    output_plot = os.path.join(args.output_dir, "success_rate.png")
    plot_success_rates(
        args.horizons,
        horizon_rates,
        args.rollouts,
        rollout_rates,
        args.fixed_rollouts,
        args.fixed_horizon,
        output_plot,
        title_suffix="",
    )

    np.savez(
        os.path.join(args.output_dir, "success_rate_results.npz"),
        horizons=np.array(args.horizons),
        rollouts=np.array(args.rollouts),
        fixed_rollouts=int(args.fixed_rollouts),
        fixed_horizon=int(args.fixed_horizon),
        horizon_success_rates=np.array(horizon_rates),
        rollout_success_rates=np.array(rollout_rates),
        horizon_success_counts=np.array(horizon_counts),
        rollout_success_counts=np.array(rollout_counts),
        trials=int(args.trials),
        max_sim_time=float(args.max_sim_time),
        control_every_n_steps=int(args.control_every_n_steps),
    )
    print(f"  Plot: {output_plot}")
    print(f"  Data: {os.path.join(args.output_dir, 'success_rate_results.npz')}")

    tracker.finish()


if __name__ == "__main__":
    main()
