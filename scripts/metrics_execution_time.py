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
DEFAULT_REPEATS = 20
DEFAULT_FIXED_ROLLOUTS = 2048
DEFAULT_FIXED_HORIZON = 32
DEFAULT_CONTROL_UPDATES = 40
DEFAULT_WARMUP_UPDATES = 10


def run_exec_sweep(
    model,
    path,
    start_qpos,
    goal_qpos,
    values,
    fixed_rollouts,
    fixed_horizon,
    repeats,
    control_updates,
    warmup_updates,
    control_every_n_steps,
    seed_base,
    sweep_label,
):
    results = []
    total = len(values)
    bar = ProgressBar(total, label=sweep_label, unit="pt", num_trials=repeats)
    for idx, value in enumerate(values):
        times = []
        if fixed_horizon is None:
            horizon = value
            rollouts = fixed_rollouts
        else:
            horizon = fixed_horizon
            rollouts = value

        bar.set_status(f"h={horizon} r={rollouts}")
        bar.update(idx, trial=0)

        for rep in range(repeats):
            bar.update(idx, trial=rep)
            cfg = MPPIConfig(horizon=int(horizon), num_samples=int(rollouts))
            result = simulate_control_loop(
                model=model,
                path=path,
                start_qpos=start_qpos,
                goal_qpos=goal_qpos,
                control_every_n_steps=control_every_n_steps,
                mppi_config=cfg,
                mppi_seed=int(seed_base + rep),
                num_control_updates=control_updates,
                warmup_updates=warmup_updates,
                measure_control_time=True,
                record_base=False,
                check_goal=False,
            )
            if result["control_times"].size:
                times.extend(result["control_times"].tolist())
        mean_ms = float(np.mean(times) * 1000.0) if times else float("nan")
        std_ms = float(np.std(times) * 1000.0) if times else float("nan")
        results.append((mean_ms, std_ms))
        bar.advance()
    bar.close()
    return results


def plot_exec_time(
    horizons,
    horizon_means,
    horizon_stds,
    rollouts,
    rollout_means,
    rollout_stds,
    fixed_rollouts,
    fixed_horizon,
    output_path,
    title_suffix,
):
    fig, axes = plt.subplots(2, 1, figsize=IEEE_FIGSIZE)

    axes[0].errorbar(horizons, horizon_means, yerr=horizon_stds, marker="o")
    axes[0].set_xlabel("Horizon length (steps)")
    axes[0].set_ylabel("MPPI compute time (ms)")
    suffix = title_suffix or ""
    axes[0].set_title(f"Fixed rollouts = {fixed_rollouts}{suffix}")
    axes[0].grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    axes[1].errorbar(rollouts, rollout_means, yerr=rollout_stds, marker="o", color="tab:orange")
    axes[1].set_xlabel("Number of rollouts")
    axes[1].set_ylabel("MPPI compute time (ms)")
    axes[1].set_title(f"Fixed horizon = {fixed_horizon}{suffix}")
    axes[1].grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure MPPI execution time vs horizon/rollouts.")
    parser.add_argument("--scene", default="scenes/bartender_scene_v2.xml")
    parser.add_argument("--goal-config", default="config/goals.yaml")
    parser.add_argument("--start-goal", default="serving_position2")
    parser.add_argument("--goal", default="serving_position1")
    parser.add_argument("--control-every-n-steps", type=int, default=15)
    parser.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    parser.add_argument("--rollouts", type=int, nargs="+", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--fixed-rollouts", type=int, default=DEFAULT_FIXED_ROLLOUTS)
    parser.add_argument("--fixed-horizon", type=int, default=DEFAULT_FIXED_HORIZON)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--control-updates", type=int, default=DEFAULT_CONTROL_UPDATES)
    parser.add_argument("--warmup-updates", type=int, default=DEFAULT_WARMUP_UPDATES)
    parser.add_argument("--rrt-seed", type=int, default=0)
    parser.add_argument("--mppi-seed", type=int, default=0)
    parser.add_argument("--output-dir", default="metrics_outputs")
    parser.add_argument("--skip-preview", action="store_true")
    args = parser.parse_args()

    disable_mppi_debug()
    os.makedirs(args.output_dir, exist_ok=True)

    # Print run summary
    print_run_header(
        title="MPPI Execution Time Metrics",
        scene=args.scene,
        start_goal=args.start_goal,
        goal=args.goal,
        horizons=args.horizons,
        rollouts=args.rollouts,
        fixed_rollouts=args.fixed_rollouts,
        fixed_horizon=args.fixed_horizon,
        trials=args.repeats,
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
    path = plan_global_path(model, start_qpos, goal_qpos, rrt_seed=args.rrt_seed)

    # Phase 2: Preview
    if not args.skip_preview:
        tracker.start_phase("Preview sweep (quick sanity check)")
        preview_horizons = [args.horizons[0], args.horizons[-1]] if len(args.horizons) >= 2 else args.horizons
        preview_rollouts = [args.rollouts[0], args.rollouts[-1]] if len(args.rollouts) >= 2 else args.rollouts
        preview_updates = max(5, min(10, args.control_updates))
        preview_repeats = 1

        preview_horizon_results = run_exec_sweep(
            model,
            path,
            start_qpos,
            goal_qpos,
            preview_horizons,
            fixed_rollouts=args.fixed_rollouts,
            fixed_horizon=None,
            repeats=preview_repeats,
            control_updates=preview_updates,
            warmup_updates=1,
            control_every_n_steps=args.control_every_n_steps,
            seed_base=args.mppi_seed,
            sweep_label="  Horizons",
        )
        preview_rollout_results = run_exec_sweep(
            model,
            path,
            start_qpos,
            goal_qpos,
            preview_rollouts,
            fixed_rollouts=None,
            fixed_horizon=args.fixed_horizon,
            repeats=preview_repeats,
            control_updates=preview_updates,
            warmup_updates=1,
            control_every_n_steps=args.control_every_n_steps,
            seed_base=args.mppi_seed,
            sweep_label="  Rollouts",
        )

        preview_path = os.path.join(args.output_dir, "preview_execution_time.png")
        plot_exec_time(
            preview_horizons,
            [m for m, _ in preview_horizon_results],
            [s for _, s in preview_horizon_results],
            preview_rollouts,
            [m for m, _ in preview_rollout_results],
            [s for _, s in preview_rollout_results],
            args.fixed_rollouts,
            args.fixed_horizon,
            preview_path,
            title_suffix=" (preview)",
        )
        print(f"  Saved: {preview_path}")
    else:
        tracker.skip_phase("Preview sweep")

    # Phase 3: Full horizon sweep
    tracker.start_phase(f"Horizon sweep ({len(args.horizons)} points x {args.repeats} repeats)")
    horizon_results = run_exec_sweep(
        model,
        path,
        start_qpos,
        goal_qpos,
        args.horizons,
        fixed_rollouts=args.fixed_rollouts,
        fixed_horizon=None,
        repeats=args.repeats,
        control_updates=args.control_updates,
        warmup_updates=args.warmup_updates,
        control_every_n_steps=args.control_every_n_steps,
        seed_base=args.mppi_seed,
        sweep_label="  Progress",
    )

    # Phase 4: Full rollout sweep
    tracker.start_phase(f"Rollout sweep ({len(args.rollouts)} points x {args.repeats} repeats)")
    rollout_results = run_exec_sweep(
        model,
        path,
        start_qpos,
        goal_qpos,
        args.rollouts,
        fixed_rollouts=None,
        fixed_horizon=args.fixed_horizon,
        repeats=args.repeats,
        control_updates=args.control_updates,
        warmup_updates=args.warmup_updates,
        control_every_n_steps=args.control_every_n_steps,
        seed_base=args.mppi_seed,
        sweep_label="  Progress",
    )

    # Phase 5: Save results
    tracker.start_phase("Saving results")
    output_plot = os.path.join(args.output_dir, "execution_time.png")
    plot_exec_time(
        args.horizons,
        [m for m, _ in horizon_results],
        [s for _, s in horizon_results],
        args.rollouts,
        [m for m, _ in rollout_results],
        [s for _, s in rollout_results],
        args.fixed_rollouts,
        args.fixed_horizon,
        output_plot,
        title_suffix="",
    )

    np.savez(
        os.path.join(args.output_dir, "execution_time_results.npz"),
        horizons=np.array(args.horizons),
        rollouts=np.array(args.rollouts),
        fixed_rollouts=int(args.fixed_rollouts),
        fixed_horizon=int(args.fixed_horizon),
        horizon_means_ms=np.array([m for m, _ in horizon_results]),
        horizon_stds_ms=np.array([s for _, s in horizon_results]),
        rollout_means_ms=np.array([m for m, _ in rollout_results]),
        rollout_stds_ms=np.array([s for _, s in rollout_results]),
        repeats=int(args.repeats),
        control_updates=int(args.control_updates),
        warmup_updates=int(args.warmup_updates),
        control_every_n_steps=int(args.control_every_n_steps),
    )
    print(f"  Plot: {output_plot}")
    print(f"  Data: {os.path.join(args.output_dir, 'execution_time_results.npz')}")

    tracker.finish()


if __name__ == "__main__":
    main()
