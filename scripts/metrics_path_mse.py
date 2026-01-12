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
    compute_path_mse,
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
DEFAULT_REPEATS = 3
DEFAULT_FIXED_ROLLOUTS = 2048
DEFAULT_FIXED_HORIZON = 32
DEFAULT_MAX_SIM_TIME = 40.0


def extract_global_xy(path):
    points = []
    for wp in path:
        if isinstance(wp, dict) and "base" in wp:
            points.append(np.asarray(wp["base"][:2], dtype=float))
        else:
            arr = np.asarray(wp, dtype=float)
            points.append(arr[:2])
    return np.asarray(points, dtype=float)


def run_mse_sweep(
    model,
    path,
    global_xy,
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
    num_samples,
    sweep_label,
):
    mses = []
    mse_stds = []
    success_counts = []
    total = len(values)
    bar = ProgressBar(total, label=sweep_label, unit="pt", num_trials=trials)
    for idx, value in enumerate(values):
        trial_mses = []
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
                record_base=True,
                check_goal=True,
                wait_for_arm=wait_for_arm,
            )
            if result["success"]:
                successes += 1
                actual_xy = result["base_path"]
                mse = compute_path_mse(actual_xy, global_xy, num_samples=num_samples)
            else:
                mse = float("nan")
            trial_mses.append(mse)

        trial_mses_arr = np.asarray(trial_mses, dtype=float)
        valid = np.isfinite(trial_mses_arr)
        if np.any(valid):
            mses.append(float(np.mean(trial_mses_arr[valid])))
            mse_stds.append(float(np.std(trial_mses_arr[valid])))
        else:
            mses.append(float("nan"))
            mse_stds.append(float("nan"))
        success_counts.append(successes)
        bar.advance()
    bar.close()
    return mses, mse_stds, success_counts


def plot_mse(
    horizons,
    horizon_mses,
    horizon_stds,
    horizon_failure_rates,
    rollouts,
    rollout_mses,
    rollout_stds,
    rollout_failure_rates,
    fixed_rollouts,
    fixed_horizon,
    output_path,
    title_suffix,
):
    def _bar_width(values):
        values = np.asarray(values, dtype=float)
        if values.size < 2:
            return 1.0
        diffs = np.diff(np.sort(values))
        diffs = diffs[diffs > 0]
        if diffs.size == 0:
            return 1.0
        return float(np.min(diffs)) * 0.6

    def _add_failure_bars(ax, xvals, failure_rates):
        ax2 = ax.twinx()
        ax2.bar(
            xvals,
            np.asarray(failure_rates) * 100.0,
            width=_bar_width(xvals),
            color="tab:gray",
            alpha=0.2,
        )
        ax2.set_ylim(0, 100)
        ax2.set_yticks([])
        ax2.set_ylabel("")
        ax2.tick_params(right=False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(False)

    fig, axes = plt.subplots(2, 1, figsize=IEEE_FIGSIZE)

    axes[0].errorbar(horizons, horizon_mses, yerr=horizon_stds, marker="o")
    axes[0].set_xlabel("Horizon length (steps)")
    axes[0].set_ylabel("Path MSE (m^2)")
    suffix = title_suffix or ""
    axes[0].set_title(f"Fixed rollouts = {fixed_rollouts}{suffix}")
    axes[0].grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    if horizon_failure_rates is not None:
        _add_failure_bars(axes[0], horizons, horizon_failure_rates)

    axes[1].errorbar(rollouts, rollout_mses, yerr=rollout_stds, marker="o", color="tab:red")
    axes[1].set_xlabel("Number of rollouts")
    axes[1].set_ylabel("Path MSE (m^2)")
    axes[1].set_title(f"Fixed horizon = {fixed_horizon}{suffix}")
    axes[1].grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    if rollout_failure_rates is not None:
        _add_failure_bars(axes[1], rollouts, rollout_failure_rates)

    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure base-path MSE vs horizon/rollouts.")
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
    parser.add_argument("--mse-samples", type=int, default=200)
    parser.add_argument("--output-dir", default="metrics_outputs")
    parser.add_argument("--skip-preview", action="store_true")
    args = parser.parse_args()

    disable_mppi_debug()
    os.makedirs(args.output_dir, exist_ok=True)

    # Print run summary
    print_run_header(
        title="MPPI Path MSE Metrics",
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
    global_xy = extract_global_xy(path)

    # Phase 2: Preview
    if not args.skip_preview:
        tracker.start_phase("Preview sweep (quick sanity check)")
        preview_horizons = [args.horizons[0], args.horizons[-1]] if len(args.horizons) >= 2 else args.horizons
        preview_rollouts = [args.rollouts[0], args.rollouts[-1]] if len(args.rollouts) >= 2 else args.rollouts
        preview_trials = min(2, args.trials)

        preview_horizon_mses, preview_horizon_stds, preview_horizon_success = run_mse_sweep(
            model,
            path,
            global_xy,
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
            num_samples=min(args.mse_samples, 100),
            sweep_label="  Horizons",
        )
        preview_rollout_mses, preview_rollout_stds, preview_rollout_success = run_mse_sweep(
            model,
            path,
            global_xy,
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
            num_samples=min(args.mse_samples, 100),
            sweep_label="  Rollouts",
        )

        preview_horizon_failure_rates = [
            1.0 - (count / max(preview_trials, 1)) for count in preview_horizon_success
        ]
        preview_rollout_failure_rates = [
            1.0 - (count / max(preview_trials, 1)) for count in preview_rollout_success
        ]

        preview_path = os.path.join(args.output_dir, "preview_path_mse.png")
        plot_mse(
            preview_horizons,
            preview_horizon_mses,
            preview_horizon_stds,
            preview_horizon_failure_rates,
            preview_rollouts,
            preview_rollout_mses,
            preview_rollout_stds,
            preview_rollout_failure_rates,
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
    horizon_mses, horizon_stds, horizon_success = run_mse_sweep(
        model,
        path,
        global_xy,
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
        num_samples=args.mse_samples,
        sweep_label="  Progress",
    )

    # Phase 4: Full rollout sweep
    tracker.start_phase(f"Rollout sweep ({len(args.rollouts)} points x {args.trials} trials)")
    rollout_mses, rollout_stds, rollout_success = run_mse_sweep(
        model,
        path,
        global_xy,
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
        num_samples=args.mse_samples,
        sweep_label="  Progress",
    )

    # Phase 5: Save results
    tracker.start_phase("Saving results")
    output_plot = os.path.join(args.output_dir, "path_mse.png")
    horizon_failure_rates = [1.0 - (count / max(args.trials, 1)) for count in horizon_success]
    rollout_failure_rates = [1.0 - (count / max(args.trials, 1)) for count in rollout_success]
    plot_mse(
        args.horizons,
        horizon_mses,
        horizon_stds,
        horizon_failure_rates,
        args.rollouts,
        rollout_mses,
        rollout_stds,
        rollout_failure_rates,
        args.fixed_rollouts,
        args.fixed_horizon,
        output_plot,
        title_suffix="",
    )

    np.savez(
        os.path.join(args.output_dir, "path_mse_results.npz"),
        horizons=np.array(args.horizons),
        rollouts=np.array(args.rollouts),
        fixed_rollouts=int(args.fixed_rollouts),
        fixed_horizon=int(args.fixed_horizon),
        horizon_mse=np.array(horizon_mses),
        rollout_mse=np.array(rollout_mses),
        horizon_mse_std=np.array(horizon_stds),
        rollout_mse_std=np.array(rollout_stds),
        horizon_success_counts=np.array(horizon_success),
        rollout_success_counts=np.array(rollout_success),
        horizon_success_rates=np.array([c / max(args.trials, 1) for c in horizon_success]),
        rollout_success_rates=np.array([c / max(args.trials, 1) for c in rollout_success]),
        trials=int(args.trials),
        max_sim_time=float(args.max_sim_time),
        mse_samples=int(args.mse_samples),
        control_every_n_steps=int(args.control_every_n_steps),
    )
    print(f"  Plot: {output_plot}")
    print(f"  Data: {os.path.join(args.output_dir, 'path_mse_results.npz')}")

    tracker.finish()


if __name__ == "__main__":
    main()
