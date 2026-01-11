"""
RRT Comparison Evaluation Script
================================
Compares RRT* (single tree) vs Bidirectional Informed RRT* on success rate and path cost.
Uses the same path (serving_position2 -> serving_position1) as rrt_evaluation.py.

Run: python Evaluation/rrt_comparison.py
"""
import os
import sys
import time
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
import mujoco
from typing import Optional, List, Tuple
from scipy.spatial import KDTree

# Add project root to path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ==============================================================================
# Import Time-Budgeted Planners
# ==============================================================================

# We need time-budgeted versions of both planners for fair comparison
# Import the existing TimeBudgetedRRT (Informed RRT*) from rrt_evaluation
from Evaluation.rrt_evaluation import TimeBudgetedRRT as InformedRRTBudgeted

IGNORED_COLLISION_BODIES = {"world", "floor", "ground", "base_platform", "ground_plane", "base", "base_link", "link_base"}
IGNORED_COLLISION_GEOMS = {"floor", "ground", "groundplane", "ground_plane"}


class RRTStarBudgeted:
    """
    RRT* planner with time budget (for fair comparison with Bidirectional Informed RRT*).
    RRT* with rewiring but no bidirectional search or informed sampling.
    """

    def __init__(
        self,
        model,
        step_size: float = 0.20,
        goal_tolerance: float = 0.2,
        max_nodes: int = 15000,
        seed: Optional[int] = None,
    ):
        self.model = model
        self.step_size = step_size
        self.goal_tolerance = goal_tolerance
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)

        # RRT* parameters
        self.gamma_rrt_star = 5.0
        self.min_rrt_star_nodes = 100

        # MuJoCo collision detection setup
        self._base_body_id = self._find_base_body_id()
        self._robot_body_ids = self._collect_robot_body_ids(self._base_body_id)
        self._collision_data = mujoco.MjData(self.model)
        self._qpos_template = np.zeros(self.model.nq)
        self.tucked_arm_pose = self._load_tucked_pose_from_model()

        # Single tree storage
        self.nodes = np.zeros((self.max_nodes, 3))
        self.parents = np.full(self.max_nodes, -1, dtype=int)
        self.costs = np.full(self.max_nodes, np.inf)
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 0
        self.goal_nodes = []

        # KD-tree
        self._kdtree = None
        self._kdtree_size = 0
        self._kdtree_rebuild_interval = 50

        self.iterations_run = 0

    def plan_with_time_budget(
        self,
        start_base,
        goal_base,
        time_budget: float,
        start_qpos=None
    ) -> Tuple[Optional[List[dict]], float, int]:
        """
        Plan with fixed time budget. RRT* continues optimizing until time runs out.
        """
        start = self._sanitize_state(start_base)
        goal = self._sanitize_state(goal_base)
        self._set_qpos_template(start_qpos)

        # Check direct path
        if self._collision_free(start, goal):
            dense = self._densify_two_points(start, goal, spacing=0.05)
            path = [{"base": s} for s in dense]
            cost = np.linalg.norm(goal[:2] - start[:2])
            return path, cost, 0

        # Reset tree
        self._reset_tree(start)

        start_time = time.perf_counter()
        iteration = 0

        while True:
            elapsed = time.perf_counter() - start_time
            if elapsed >= time_budget:
                break

            if self.node_count >= self.max_nodes:
                break

            iteration += 1

            # Sample (uniform random)
            x_rand = self._sample_random(start, goal)

            # Nearest
            nearest_idx = self._nearest(x_rand)
            x_nearest = self.nodes[nearest_idx]

            # Steer
            x_new = self._steer(x_nearest, x_rand)

            # Extend if collision-free with RRT* rewiring
            if self._collision_free(x_nearest, x_new):
                new_idx = self.node_count
                self.nodes[new_idx] = x_new
                self.children[new_idx] = []

                # Find near nodes for RRT*
                near_indices = self._near(x_new, new_idx)

                # Choose best parent
                parent_idx, new_cost = self._choose_parent(x_new, nearest_idx, near_indices)

                self.parents[new_idx] = parent_idx
                self.costs[new_idx] = new_cost
                self.children[parent_idx].append(new_idx)
                self.node_count += 1

                # Rewire
                self._rewire(new_idx, near_indices)

                # Check goal
                if np.linalg.norm(x_new[:2] - goal[:2]) <= self.goal_tolerance:
                    if self._collision_free(x_new, goal):
                        goal_cost = self.costs[new_idx] + self._distance(x_new, goal)
                        if goal_cost < self._get_best_cost():
                            g_idx = self.node_count
                            if g_idx < self.max_nodes:
                                self.nodes[g_idx] = goal
                                self.costs[g_idx] = goal_cost
                                self.parents[g_idx] = new_idx
                                self.children[g_idx] = []
                                self.children[new_idx].append(g_idx)
                                self.node_count += 1
                                self.goal_nodes.append(g_idx)

        self.iterations_run = iteration

        # Extract best path
        if not self.goal_nodes:
            return None, np.inf, iteration

        path = self._extract_best_path()
        if path is None:
            return None, np.inf, iteration

        # Smooth and densify
        smoothed = self._smooth_path(path)
        dense = self._densify_path(smoothed, spacing=0.05)

        result = [{"base": s} for s in dense]
        cost = self._get_best_cost()

        return result, cost, iteration

    def _reset_tree(self, start):
        self.nodes[0] = start
        self.parents[0] = -1
        self.costs[0] = 0.0
        self.children = [[] for _ in range(self.max_nodes)]
        self.node_count = 1
        self.goal_nodes = []
        self._kdtree = None
        self._kdtree_size = 0

    def _sample_random(self, start, goal):
        margin = 3.0
        low = np.minimum(start, goal) - margin
        high = np.maximum(start, goal) + margin
        low[2], high[2] = -np.pi, np.pi
        return self.rng.uniform(low, high)

    def _nearest(self, x):
        n = self.node_count
        if n < 30:
            dists = [self._distance(self.nodes[j], x) for j in range(n)]
            return int(np.argmin(dists))

        if self._kdtree is None or n - self._kdtree_size >= self._kdtree_rebuild_interval:
            self._kdtree = KDTree(self.nodes[:n, :2])
            self._kdtree_size = n

        _, idx = self._kdtree.query(x[:2])
        return int(idx)

    def _near(self, x, exclude_idx):
        n = self.node_count
        if n < self.min_rrt_star_nodes:
            return [j for j in range(n) if j != exclude_idx]

        radius = self.gamma_rrt_star * (np.log(n) / n) ** (1.0 / 3.0)

        if self._kdtree is not None and self._kdtree_size > 0:
            near_indices = self._kdtree.query_ball_point(x[:2], radius)
            near_indices = [i for i in near_indices if i < n and i != exclude_idx]
        else:
            near_indices = [j for j in range(n) if j != exclude_idx and self._distance(self.nodes[j], x) <= radius]

        if len(near_indices) > 30:
            dists = [self._distance(self.nodes[i], x) for i in near_indices]
            near_indices = [near_indices[i] for i in np.argsort(dists)[:30]]

        return near_indices

    def _choose_parent(self, new_state, nearest_idx, near_indices):
        best_parent = nearest_idx
        min_cost = self.costs[nearest_idx] + self._distance(self.nodes[nearest_idx], new_state)

        for idx in near_indices:
            c = self.costs[idx] + self._distance(self.nodes[idx], new_state)
            if c < min_cost and self._collision_free(self.nodes[idx], new_state):
                best_parent, min_cost = idx, c

        return best_parent, min_cost

    def _rewire(self, new_idx, near_indices):
        new_state = self.nodes[new_idx]
        new_cost = self.costs[new_idx]

        for idx in near_indices:
            if idx == self.parents[new_idx]:
                continue
            potential_cost = new_cost + self._distance(new_state, self.nodes[idx])
            if potential_cost < self.costs[idx] and self._collision_free(new_state, self.nodes[idx]):
                old_parent = self.parents[idx]
                if old_parent >= 0 and idx in self.children[old_parent]:
                    self.children[old_parent].remove(idx)
                self.parents[idx] = new_idx
                self.children[new_idx].append(idx)
                self._propagate_costs(idx)

    def _propagate_costs(self, idx):
        stack = [idx]
        while stack:
            curr = stack.pop()
            parent = self.parents[curr]
            if parent >= 0:
                self.costs[curr] = self.costs[parent] + self._distance(self.nodes[parent], self.nodes[curr])
            stack.extend(self.children[curr])

    def _get_best_cost(self):
        if not self.goal_nodes:
            return np.inf
        return min(self.costs[idx] for idx in self.goal_nodes)

    def _steer(self, x_from, x_to):
        diff = x_to - x_from
        diff[2] = self._wrap(diff[2])
        dist = np.linalg.norm(diff[:2])
        if dist > self.step_size:
            diff[:2] = (diff[:2] / dist) * self.step_size
        result = x_from + diff
        result[2] = self._wrap(result[2])
        return result

    def _distance(self, a, b):
        pos_dist = np.linalg.norm(a[:2] - b[:2])
        yaw_dist = abs(self._wrap(b[2] - a[2]))
        return math.hypot(pos_dist, 0.3 * yaw_dist)

    def _collision_free(self, a, b):
        dist = np.linalg.norm(a[:2] - b[:2])
        steps = max(2, int(dist / 0.05))

        for i in range(steps + 1):
            t = i / steps
            state = a + t * (b - a)
            state[2] = self._wrap(a[2] + t * self._wrap(b[2] - a[2]))
            if not self._state_ok(state):
                return False
        return True

    def _state_ok(self, state):
        self._collision_data.qpos[:] = self._qpos_template
        self._collision_data.qpos[:3] = state
        mujoco.mj_forward(self.model, self._collision_data)

        for i in range(self._collision_data.ncon):
            con = self._collision_data.contact[i]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]

            if {b1, b2} <= self._robot_body_ids:
                continue

            g1 = (self.model.geom(con.geom1).name or "").lower()
            g2 = (self.model.geom(con.geom2).name or "").lower()
            if {g1, g2} & IGNORED_COLLISION_GEOMS:
                continue

            return False
        return True

    def _extract_best_path(self):
        if not self.goal_nodes:
            return None

        best_idx = min(self.goal_nodes, key=lambda idx: self.costs[idx])

        path = []
        idx = best_idx
        while idx >= 0:
            path.append(self.nodes[idx].copy())
            idx = self.parents[idx]

        path.reverse()
        return np.array(path)

    def _smooth_path(self, path, max_iterations=50):
        if path is None or len(path) <= 2:
            return path

        smoothed = path.copy()

        for _ in range(max_iterations):
            improved = False
            i = 0
            while i < len(smoothed) - 2:
                j = len(smoothed) - 1
                while j > i + 1:
                    if self._collision_free(smoothed[i], smoothed[j]):
                        smoothed = np.vstack([smoothed[:i+1], smoothed[j:]])
                        improved = True
                        break
                    j -= 1
                i += 1

            if not improved:
                break

        return smoothed

    def _densify_path(self, path, spacing=0.05):
        if path is None or len(path) <= 1:
            return path

        dense_points = []
        for i in range(len(path) - 1):
            segment = self._densify_two_points(path[i], path[i+1], spacing)
            if i < len(path) - 2:
                dense_points.extend(segment[:-1])
            else:
                dense_points.extend(segment)

        return np.array(dense_points)

    def _densify_two_points(self, start, goal, spacing):
        start = np.array(start)
        goal = np.array(goal)

        dist = np.linalg.norm(goal[:2] - start[:2])
        num_points = max(2, int(dist / spacing) + 1)

        yaw_diff = self._wrap(goal[2] - start[2])

        dense = []
        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0
            x = start[0] + t * (goal[0] - start[0])
            y = start[1] + t * (goal[1] - start[1])
            yaw = start[2] + t * yaw_diff
            dense.append([x, y, yaw])

        return np.array(dense)

    def _wrap(self, a):
        return math.atan2(math.sin(a), math.cos(a))

    def _sanitize_state(self, s):
        s = np.array(s).flatten()[:3]
        s[2] = self._wrap(s[2])
        return s

    def _set_qpos_template(self, start_qpos):
        self._qpos_template.fill(0)
        if self.tucked_arm_pose is not None:
            n = min(len(self.tucked_arm_pose), self.model.nq - 3)
            self._qpos_template[3:3+n] = self.tucked_arm_pose[:n]
        elif start_qpos is not None:
            self._qpos_template[:] = start_qpos

    def _find_base_body_id(self):
        for name in ["base_link", "base", "chassis", "base_platform"]:
            try:
                return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            except:
                continue
        return 1

    def _collect_robot_body_ids(self, base_id):
        ids = {base_id}
        for i in range(self.model.nbody):
            if self.model.body_parentid[i] in ids:
                ids.add(i)
        return ids

    def _load_tucked_pose_from_model(self):
        try:
            idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "tucked_arm_pose")
            adr = self.model.numeric_adr[idx]
            return self.model.numeric_data[adr:adr + self.model.numeric_size[idx]]
        except:
            return None


# ==============================================================================
# Evaluation Functions
# ==============================================================================

def load_goals(config_path: str, scene_name: str) -> dict:
    """Load goal configurations from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    normalized_name = os.path.basename(scene_name)
    if normalized_name not in config["goals"]:
        raise ValueError(f"Scene '{normalized_name}' not found in goal configuration")

    return config["goals"][normalized_name]


def evaluate_single_budget(
    planner_class,
    model,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    time_budget: float,
    num_trials: int,
    seed_base: int
) -> Tuple[float, float, float]:
    """Evaluate a single time budget for one planner."""
    start_base = start_qpos[:3]
    goal_base = goal_qpos[:3]

    successes = 0
    costs = []

    for trial in range(num_trials):
        planner = planner_class(
            model,
            seed=seed_base + int(time_budget * 10000) + trial
        )

        path, cost, _ = planner.plan_with_time_budget(
            start_base,
            goal_base,
            time_budget,
            start_qpos=start_qpos
        )

        if path is not None and np.isfinite(cost):
            successes += 1
            costs.append(cost)

    success_rate = successes / num_trials
    mean_cost = np.mean(costs) if costs else np.inf
    std_cost = np.std(costs) if costs else 0

    return success_rate, mean_cost, std_cost


def run_adaptive_comparison(
    model,
    start_qpos: np.ndarray,
    goal_qpos: np.ndarray,
    t_min: float = 0.01,
    t_max: float = 3.0,
    num_trials: int = 30,
    seed_base: int = 42,
    max_total_points: int = 40,
    initial_points: int = 8,
    refinement_rounds: int = 2
) -> Tuple[np.ndarray, dict, dict]:
    """
    Run adaptive comparison of RRT* vs Bidirectional Informed RRT*.
    Focuses sampling on interesting regions where curves change.

    Returns:
        Tuple of (time_budgets, rrtstar_results, informed_results)
        where each results dict has keys: 'sr', 'mc', 'sc' (success rate, mean cost, std cost)
    """
    start_base = start_qpos[:3]
    goal_base = goal_qpos[:3]

    print(f"\n{'='*70}")
    print("ADAPTIVE RRT COMPARISON: RRT* vs Bi-Informed RRT*")
    print(f"{'='*70}")
    print(f"Start: ({start_base[0]:.2f}, {start_base[1]:.2f}, {np.degrees(start_base[2]):.1f} deg)")
    print(f"Goal:  ({goal_base[0]:.2f}, {goal_base[1]:.2f}, {np.degrees(goal_base[2]):.1f} deg)")
    print(f"Direct distance: {np.linalg.norm(goal_base[:2] - start_base[:2]):.2f} m")
    print(f"Time range: [{t_min:.3f}s, {t_max:.3f}s]")
    print(f"Max samples: {max_total_points}, Trials per sample: {num_trials}")
    print(f"{'='*70}\n")

    # Store results: time -> (sr, mc, sc) for each planner
    rrtstar_results = {}
    informed_results = {}

    def eval_and_store(t):
        """Evaluate time budget for both planners if not already done."""
        if t in rrtstar_results:
            return

        # Evaluate RRT*
        r_sr, r_mc, r_sc = evaluate_single_budget(
            RRTStarBudgeted, model, start_qpos, goal_qpos, t, num_trials, seed_base
        )
        rrtstar_results[t] = (r_sr, r_mc, r_sc)

        # Evaluate Bidirectional Informed RRT*
        i_sr, i_mc, i_sc = evaluate_single_budget(
            InformedRRTBudgeted, model, start_qpos, goal_qpos, t, num_trials, seed_base + 10000
        )
        informed_results[t] = (i_sr, i_mc, i_sc)

        # Print progress
        r_cost_str = f"{r_mc:.2f}" if np.isfinite(r_mc) else "inf"
        i_cost_str = f"{i_mc:.2f}" if np.isfinite(i_mc) else "inf"
        print(f"  t={t:.4f}s: RRT* SR={r_sr*100:5.1f}% cost={r_cost_str:>6} | Bi-Inf-RRT* SR={i_sr*100:5.1f}% cost={i_cost_str:>6}")

    # =========================================================================
    # Phase 1: Coarse initial sweep
    # =========================================================================
    print(f"Phase 1: Coarse sweep ({initial_points} points)")
    print("-" * 50)

    initial_times = np.logspace(np.log10(t_min), np.log10(t_max), initial_points)
    for t in initial_times:
        eval_and_store(t)

    # =========================================================================
    # Phase 2: Iterative refinement
    # =========================================================================
    for round_num in range(refinement_rounds):
        if len(rrtstar_results) >= max_total_points:
            print(f"\nReached max points ({max_total_points}), stopping refinement")
            break

        print(f"\nPhase 2.{round_num + 1}: Refinement round {round_num + 1}")
        print("-" * 50)

        sorted_times = sorted(rrtstar_results.keys())
        new_points = []

        for i in range(len(sorted_times) - 1):
            if len(rrtstar_results) + len(new_points) >= max_total_points:
                break

            t1, t2 = sorted_times[i], sorted_times[i + 1]
            r_sr1, r_mc1, _ = rrtstar_results[t1]
            r_sr2, r_mc2, _ = rrtstar_results[t2]
            i_sr1, i_mc1, _ = informed_results[t1]
            i_sr2, i_mc2, _ = informed_results[t2]

            # Geometric midpoint (better for log scale)
            t_mid = np.sqrt(t1 * t2)

            # Skip if interval too small
            if (t2 - t1) / t1 < 0.05:
                continue

            needs_refinement = False
            reason = ""

            # Criterion 1: Success rate transitions (either planner)
            for sr1, sr2, name in [(r_sr1, r_sr2, "rrtstar"), (i_sr1, i_sr2, "informed")]:
                if sr1 == 0 and sr2 > 0:
                    needs_refinement = True
                    reason = f"{name}_first_success"
                elif sr1 < 1 and sr2 == 1:
                    needs_refinement = True
                    reason = f"{name}_full_success"
                elif 0 < sr1 < 1 or 0 < sr2 < 1:
                    if abs(sr2 - sr1) > 0.1:
                        needs_refinement = True
                        reason = f"{name}_sr_transition"

            # Criterion 2: Cost changes (either planner)
            for mc1, mc2, sr1, sr2, name in [(r_mc1, r_mc2, r_sr1, r_sr2, "rrtstar"),
                                              (i_mc1, i_mc2, i_sr1, i_sr2, "informed")]:
                if sr1 > 0 and sr2 > 0 and np.isfinite(mc1) and np.isfinite(mc2):
                    cost_change_pct = abs(mc2 - mc1) / max(mc1, mc2) * 100
                    if cost_change_pct > 2:
                        needs_refinement = True
                        reason = f"{name}_cost_{cost_change_pct:.1f}%"

            # Criterion 3: First finite cost
            for mc1, mc2, name in [(r_mc1, r_mc2, "rrtstar"), (i_mc1, i_mc2, "informed")]:
                if np.isinf(mc1) and np.isfinite(mc2):
                    needs_refinement = True
                    reason = f"{name}_first_cost"

            if needs_refinement:
                new_points.append((t_mid, reason))

        if not new_points:
            print("  No more refinement needed")
            break

        print(f"  Adding {len(new_points)} new sample points:")
        for t, reason in new_points:
            print(f"    {reason}: ", end="")
            eval_and_store(t)

    # =========================================================================
    # Compile final results
    # =========================================================================
    sorted_times = np.array(sorted(rrtstar_results.keys()))
    n = len(sorted_times)

    rrt_sr = np.zeros(n)
    rrt_mc = np.zeros(n)
    rrt_sc = np.zeros(n)
    informed_sr = np.zeros(n)
    informed_mc = np.zeros(n)
    informed_sc = np.zeros(n)

    for i, t in enumerate(sorted_times):
        rrt_sr[i], rrt_mc[i], rrt_sc[i] = rrtstar_results[t]
        informed_sr[i], informed_mc[i], informed_sc[i] = informed_results[t]

    print(f"\n{'='*70}")
    print(f"Evaluation complete: {n} sample points")
    print(f"{'='*70}")

    return (sorted_times,
            {'sr': rrt_sr, 'mc': rrt_mc, 'sc': rrt_sc},
            {'sr': informed_sr, 'mc': informed_mc, 'sc': informed_sc})


def plot_comparison(
    time_budgets: np.ndarray,
    rrtstar_results: dict,
    informed_results: dict,
    save_path: str = None
):
    """
    Plot comparison of RRT* vs Bidirectional Informed RRT*.

    Args:
        time_budgets: Array of time values
        rrtstar_results: Dict with 'sr', 'mc', 'sc' arrays
        informed_results: Dict with 'sr', 'mc', 'sc' arrays
        save_path: Path to save figure
    """
    rrt_sr = rrtstar_results['sr']
    rrt_mc = rrtstar_results['mc']
    rrt_sc = rrtstar_results['sc']
    informed_sr = informed_results['sr']
    informed_mc = informed_results['mc']
    informed_sc = informed_results['sc']

    # IEEE format settings
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 9,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 6,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.linewidth': 0.5,
        'grid.linewidth': 0.3,
        'lines.linewidth': 1.0,
    })

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
    fig.subplots_adjust(hspace=0.08)

    # Replace inf with NaN for plotting
    rrt_mc_plot = np.where(np.isinf(rrt_mc), np.nan, rrt_mc)
    rrt_sc_plot = np.where(np.isinf(rrt_mc), np.nan, rrt_sc)
    informed_mc_plot = np.where(np.isinf(informed_mc), np.nan, informed_mc)
    informed_sc_plot = np.where(np.isinf(informed_mc), np.nan, informed_sc)

    # --- Plot 1: Success Rate ---
    ax1 = axes[0]
    ax1.semilogx(time_budgets, rrt_sr * 100, 'r-', linewidth=1.0, label='RRT*')
    ax1.semilogx(time_budgets, informed_sr * 100, 'b-', linewidth=1.0, label='Bi-Inf-RRT*')
    ax1.set_ylabel('Success Rate (%)')
    ax1.set_ylim([-5, 105])
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.3)
    ax1.grid(True, which='minor', alpha=0.2, linewidth=0.2)
    ax1.axhline(y=100, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    ax1.legend(loc='lower right', fontsize=4)
    ax1.tick_params(axis='x', which='both', labelbottom=False)

    # --- Plot 2: Path Cost ---
    ax2 = axes[1]

    # RRT* - mean line
    valid_rrt = ~np.isnan(rrt_mc_plot)
    if np.any(valid_rrt):
        ax2.semilogx(time_budgets[valid_rrt], rrt_mc_plot[valid_rrt], 'r-', linewidth=1.0,
                     label='RRT* (mean)')
        ax2.fill_between(
            time_budgets[valid_rrt],
            rrt_mc_plot[valid_rrt] - rrt_sc_plot[valid_rrt],
            rrt_mc_plot[valid_rrt] + rrt_sc_plot[valid_rrt],
            alpha=0.15, color='red', label=r'RRT* ($\pm 1\sigma$)'
        )

    # Bidirectional Informed RRT* - mean line
    valid_informed = ~np.isnan(informed_mc_plot)
    if np.any(valid_informed):
        ax2.semilogx(time_budgets[valid_informed], informed_mc_plot[valid_informed], 'b-', linewidth=1.0,
                     label='Bi-Inf-RRT* (mean)')
        ax2.fill_between(
            time_budgets[valid_informed],
            informed_mc_plot[valid_informed] - informed_sc_plot[valid_informed],
            informed_mc_plot[valid_informed] + informed_sc_plot[valid_informed],
            alpha=0.15, color='blue', label=r'Bi-Inf-RRT* ($\pm 1\sigma$)'
        )

    ax2.set_xlabel('Planning Time (s)')
    ax2.set_ylabel('Path Cost (m)')
    ax2.grid(True, which='major', alpha=0.4, linewidth=0.3)
    ax2.grid(True, which='minor', alpha=0.2, linewidth=0.2)
    #ax2.legend(loc='center right', fontsize=5)
    ax2.legend(
    loc='center left',          # anchor the left side of the legend box
    bbox_to_anchor=(0.15, 0.26), # right edge, slightly below vertical center
    framealpha=0.6,
    fontsize=4
)

    fig.tight_layout()

    if save_path:
        pdf_path = save_path.replace('.png', '.pdf')
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.02)
        print(f"\nFigure saved to: {pdf_path}")
        fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f"Figure saved to: {save_path}")

    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def main():
    """Main comparison entry point."""
    print("=" * 70)
    print("RRT COMPARISON: RRT* vs Bidirectional Informed RRT*")
    print("=" * 70)

    # Configuration
    scene_name = "bartender_scene_v2.xml"
    model_path = os.path.join(_project_root, "scenes", scene_name)
    goal_config_path = os.path.join(_project_root, "config", "goals.yaml")

    # Load model
    print(f"\nLoading model: {scene_name}")
    model = mujoco.MjModel.from_xml_path(model_path)

    # Load goals (same as rrt_evaluation.py)
    goals = load_goals(goal_config_path, scene_name)
    start_qpos = np.array(goals["serving_position1"]["qpos"], dtype=float)
    goal_qpos = np.array(goals["serving_position3"]["qpos"], dtype=float)

    print(f"Start: serving_position2 ({start_qpos[0]:.2f}, {start_qpos[1]:.2f})")
    print(f"Goal:  serving_position1 ({goal_qpos[0]:.2f}, {goal_qpos[1]:.2f})")
    print(f"Direct distance: {np.linalg.norm(goal_qpos[:2] - start_qpos[:2]):.2f} m")

    # Run adaptive comparison (evaluates both planners with fine-grained sampling)
    time_budgets, rrtstar_results, informed_results = run_adaptive_comparison(
        model,
        start_qpos,
        goal_qpos,
        t_min=0.01,
        t_max=3.0,
        num_trials=30,
        seed_base=42,
        max_total_points=40,
        initial_points=8,
        refinement_rounds=2
    )

    # Save results
    results = {
        'time_budgets': time_budgets,
        'rrtstar_success_rates': rrtstar_results['sr'],
        'rrtstar_mean_costs': rrtstar_results['mc'],
        'rrtstar_std_costs': rrtstar_results['sc'],
        'informed_success_rates': informed_results['sr'],
        'informed_mean_costs': informed_results['mc'],
        'informed_std_costs': informed_results['sc'],
    }
    np.savez(os.path.join(_project_root, "Evaluation", "rrt_comparison_results.npz"), **results)

    # Plot comparison
    save_path = os.path.join(_project_root, "Evaluation", "rrt_comparison_plot.png")
    plot_comparison(time_budgets, rrtstar_results, informed_results, save_path)

    # Print summary
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)

    # Find time to 90% success
    rrt_90_idx = np.where(rrtstar_results['sr'] >= 0.9)[0]
    informed_90_idx = np.where(informed_results['sr'] >= 0.9)[0]

    if len(rrt_90_idx) > 0:
        print(f"RRT*:          90% success at t >= {time_budgets[rrt_90_idx[0]]:.3f}s")
    else:
        print(f"RRT*:          Never reached 90% success")

    if len(informed_90_idx) > 0:
        print(f"Bi-Inf-RRT*:   90% success at t >= {time_budgets[informed_90_idx[0]]:.3f}s")
    else:
        print(f"Bi-Inf-RRT*:   Never reached 90% success")

    # Compare costs at highest time budget
    print(f"\nAt t={time_budgets[-1]:.1f}s:")
    print(f"  RRT*:        SR={rrtstar_results['sr'][-1]*100:.0f}%, Cost={rrtstar_results['mc'][-1]:.3f}m")
    print(f"  Bi-Inf-RRT*: SR={informed_results['sr'][-1]*100:.0f}%, Cost={informed_results['mc'][-1]:.3f}m")

    if np.isfinite(rrtstar_results['mc'][-1]) and np.isfinite(informed_results['mc'][-1]):
        improvement = (rrtstar_results['mc'][-1] - informed_results['mc'][-1]) / rrtstar_results['mc'][-1] * 100
        print(f"  Cost improvement: {improvement:.1f}%")

    print("=" * 70)


if __name__ == "__main__":
    main()
