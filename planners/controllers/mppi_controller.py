import numpy as np
import mujoco


class MPPIController:
    """
    Minimal MPPI-style controller that evaluates noisy control sequences against
    the global path. Uses a simple kinematic rollout (qpos integration) with
    collision penalties and tracks progress along the provided path at a fixed
    waypoint rate.
    """

    def __init__(
        self,
        model,
        *,
        num_samples=32,
        horizon=10,
        noise_sigma=0.05,
        control_penalty=1e-3,
        collision_penalty=1e3,
        waypoints_per_second=1.0,
    ):
        self.model = model
        self.num_samples = num_samples
        self.horizon = horizon
        self.noise_sigma = noise_sigma
        self.control_penalty = control_penalty
        self.collision_penalty = collision_penalty
        self.waypoints_per_second = waypoints_per_second
        self.dt = model.opt.timestep

        self.state_cost_weights = np.ones(model.nq)
        self.state_cost_weights[:3] = 0.5  # de-emphasize base drift a bit

        self.scratch_data = mujoco.MjData(model)

    def compute_control(self, current_state, path, path_progress):
        """
        Compute a control vector that best follows the global path over a short horizon.

        Args:
            current_state: dict with 'qpos'
            path: list of dicts with 'qpos'
            path_progress: float index along the path (in waypoint units)
        """
        if not path:
            return None

        qpos0 = np.array(current_state["qpos"], dtype=float)

        base_u_seq = self._base_sequence(qpos0, path, path_progress)
        best_cost = np.inf
        best_u0 = np.zeros(self.model.nu)

        for _ in range(self.num_samples):
            noise = np.random.randn(self.horizon, self.model.nu) * self.noise_sigma
            u_seq = base_u_seq + noise
            cost = self._rollout_cost(qpos0, u_seq, path, path_progress)
            if cost < best_cost:
                best_cost = cost
                best_u0 = u_seq[0]

        return best_u0

    def _base_sequence(self, qpos0, path, path_progress):
        """
        Deterministic nominal sequence that drives toward the path at the configured rate.
        """
        target_progress = path_progress + self.horizon * self.dt * self.waypoints_per_second
        desired = self._desired_qpos(path, target_progress)
        if desired is None:
            desired = qpos0
        vel = (desired - qpos0) / max(self.horizon * self.dt, 1e-6)
        return np.tile(vel, (self.horizon, 1))

    def _rollout_cost(self, qpos_start, u_seq, path, path_progress):
        qpos = np.copy(qpos_start)
        progress = path_progress
        total = 0.0

        for t in range(self.horizon):
            u = u_seq[t]
            qpos = qpos + u * self.dt
            qpos = self._clip_to_joint_limits(qpos)

            desired = self._desired_qpos(path, progress)
            if desired is not None:
                err = qpos - desired
                total += np.dot(err * self.state_cost_weights, err)

            total += self.control_penalty * float(np.dot(u, u))

            if self._in_collision(qpos):
                total += self.collision_penalty

            progress += self.dt * self.waypoints_per_second

        return total

    def _desired_qpos(self, path, progress):
        if not path:
            return None
        if progress <= 0:
            return np.array(path[0]["qpos"], dtype=float)
        if progress >= len(path) - 1:
            return np.array(path[-1]["qpos"], dtype=float)
        i0 = int(np.floor(progress))
        i1 = min(len(path) - 1, i0 + 1)
        alpha = progress - i0
        q0 = np.array(path[i0]["qpos"], dtype=float)
        q1 = np.array(path[i1]["qpos"], dtype=float)
        return (1 - alpha) * q0 + alpha * q1

    def _clip_to_joint_limits(self, qpos):
        qpos = np.copy(qpos)
        for j in range(self.model.njnt):
            if self.model.jnt_limited[j]:
                adr = self.model.jnt_qposadr[j]
                low, high = self.model.jnt_range[j]
                qpos[adr] = np.clip(qpos[adr], low, high)
        return qpos

    def _in_collision(self, qpos):
        self.scratch_data.qpos[:] = qpos
        self.scratch_data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.scratch_data)
        return self.scratch_data.ncon > 0

    def reset(self):
        """Reset any internal state (not used heavily here)."""
        pass
