import numpy as np
import mujoco
from typing import Callable, Optional, Tuple
import jax
import jax.numpy as jnp

# ---------------------- Informed RRT ----------------------
from typing import Callable, Optional, Tuple


def sample_unit_nball(key: jax.Array, dim: int, n: int) -> jnp.ndarray:
    key1, key2 = jax.random.split(key)
    x = jax.random.normal(key1, (n, dim))
    norms = jnp.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    u = x / norms
    r = jax.random.uniform(key2, (n, 1)) ** (1.0 / dim)
    return u * r

def sample_informed_hyperspheroid(key: jax.Array, start: jnp.ndarray, goal: jnp.ndarray, c_best: float, n_samples: int) -> Tuple[jnp.ndarray, jax.Array]:
    d = start.shape[0]
    key, sub = jax.random.split(key)
    if not jnp.isfinite(c_best) or c_best <= jnp.linalg.norm(goal - start):
        low = jnp.minimum(start, goal) - jnp.pi
        high = jnp.maximum(start, goal) + jnp.pi
        samples = jax.random.uniform(sub, (n_samples, d), minval=0.0, maxval=1.0)
        samples = low + samples * (high - low)
        return samples, key
    center = (start + goal) / 2.0
    c = jnp.linalg.norm(goal - start) / 2.0
    a = c_best / 2.0
    if a <= c:
        low = jnp.minimum(start, goal) - jnp.pi
        high = jnp.maximum(start, goal) + jnp.pi
        samples = jax.random.uniform(sub, (n_samples, d), minval=0.0, maxval=1.0)
        samples = low + samples * (high - low)
        return samples, key
    b = jnp.sqrt(a * a - c * c)
    e1 = (goal - start) / (2.0 * c + 1e-12)
    rng = jax.random.normal(sub, (d, d))
    rng = rng.at[:, 0].set(e1)
    q, _ = jnp.linalg.qr(rng)
    key, sub2 = jax.random.split(key)
    pts = sample_unit_nball(sub2, d, n_samples)
    L = jnp.diag(jnp.concatenate([jnp.array([a]), jnp.ones(d - 1) * b]))
    mapped = center + (q @ L @ pts.T).T
    return mapped, key

def nearest_neighbors(nodes: jnp.ndarray, samples: jnp.ndarray) -> jnp.ndarray:
    nodes_norm2 = (nodes ** 2).sum(axis=1)
    samples_norm2 = (samples ** 2).sum(axis=1)
    cross = samples @ nodes.T
    d2 = samples_norm2[:, None] + nodes_norm2[None, :] - 2.0 * cross
    return jnp.argmin(d2, axis=1)

def steer_towards(q_near: jnp.ndarray, q_sample: jnp.ndarray, step_size: float) -> jnp.ndarray:
    if q_near.ndim == 1:
        q_near = q_near[None, :]
    dir = q_sample - q_near
    dist = jnp.linalg.norm(dir, axis=1, keepdims=True)
    eps = 1e-12
    dir_unit = dir / (dist + eps)
    step = jnp.minimum(dist, step_size)
    return (q_near + dir_unit * step)

def default_collision_fn_batch(qs: jnp.ndarray) -> jnp.ndarray:
    return jnp.zeros((qs.shape[0],), dtype=bool)

class GlobalPlanner:
    """
    Placeholder for global motion planner (informed RRT* will be implemented here).
    Responsible for finding a collision-free path from start to goal.
    """

    def __init__(self, model, data, max_nodes: int = 16384, step_size: float = 0.2):
        """
        Initialize the global planner.

        Args:
            model: MuJoCo model
            data: MuJoCo data
        """
        self.model = model
        self.data = data
        self.max_nodes = max_nodes
        self.step_size = step_size

    def plan(self, start_qpos, goal_qpos, key: Optional[jax.Array] = None):
        """
        Plan a global path from start to goal.

        Args:
            start_qpos: ndarray of shape (nq,)
            goal_qpos: ndarray of shape (nq,)

        Returns:
            List of waypoints forming the path
        """
        print(f"[GlobalPlanner] Planning path in qpos space")

        start_qpos_j = jnp.array(start_qpos)
        goal_qpos_j = jnp.array(goal_qpos)

        if key is None:
            key = jax.random.PRNGKey(0)

        planner = InformedRRT(dof=len(start_qpos),
                               q_min=-jnp.pi*jnp.ones_like(start_qpos_j),
                               q_max=jnp.pi*jnp.ones_like(start_qpos_j),
                               collision_fn_batch=self._collision_fn_batch,
                               max_nodes=self.max_nodes,
                               step_size=self.step_size)

        path_jnp = planner.plan(key, start_qpos_j, goal_qpos_j, max_iters=4000, batch_size=512)

        if path_jnp is None:
            path = self._placeholder_rrt_star(start_qpos, goal_qpos)
        else:
            path = [{"qpos": np.array(q)} for q in path_jnp]

        print(f"[GlobalPlanner] Generated path with {len(path)} waypoints")
        return path

    def _placeholder_rrt_star(self, start_qpos, goal_qpos):
        """
        Placeholder for RRT* algorithm.
        Currently returns a simple linear interpolation in configuration space.
        """
        num_waypoints = 50
        path = []
        for i in range(num_waypoints):
            alpha = i / (num_waypoints - 1)
            qpos = (1 - alpha) * start_qpos + alpha * goal_qpos
            path.append({
                "qpos": qpos,
            })
        return path

    def _collision_fn_batch(self, qs: jnp.ndarray) -> jnp.ndarray:
        res = []
        for q in np.array(qs):
            self.data.qpos[:] = q
            mujoco.mj_forward(self.model, self.data)
            res.append(self.data.ncon > 0)
        return jnp.array(res)