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

# ------------------- InformedRRT class -------------------
class InformedRRT:
    def __init__(self,
                 dof: int,
                 q_min: jnp.ndarray,
                 q_max: jnp.ndarray,
                 collision_fn_batch: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
                 max_nodes: int = 16384,
                 step_size: float = 0.2,
                 goal_sample_rate: float = 0.05,
                 device: Optional[str] = None):
        self.dof = dof
        self.q_min = q_min
        self.q_max = q_max
        self.collision_fn_batch = collision_fn_batch or default_collision_fn_batch
        self.max_nodes = max_nodes
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate

    def _rand_in_box(self, key: jax.Array, n: int) -> Tuple[jnp.ndarray, jax.Array]:
        key, sub = jax.random.split(key)
        r = jax.random.uniform(sub, (n, self.dof))
        samples = self.q_min + r * (self.q_max - self.q_min)
        return samples, key

    def plan(self, key: jax.Array, q_start: jnp.ndarray, q_goal: jnp.ndarray, max_iters: int = 10000, batch_size: int = 1024, timeout: Optional[float] = None) -> Optional[jnp.ndarray]:
        import time
        t0 = time.time()
        nodes = jnp.zeros((self.max_nodes, self.dof))
        parents = -jnp.ones((self.max_nodes,), dtype=jnp.int32)
        cost = jnp.full((self.max_nodes,), jnp.inf)
        nodes = nodes.at[0].set(q_start)
        parents = parents.at[0].set(-1)
        cost = cost.at[0].set(0.0)
        node_count = 1
        best_cost = jnp.inf
        best_goal_idx = -1
        curr_key = key
        for it in range(max_iters):
            if timeout is not None and (time.time() - t0) > timeout:
                break
            curr_key, sub = jax.random.split(curr_key)
            u = jax.random.uniform(sub, ())
            use_goal_bias = (u < self.goal_sample_rate)
            if jnp.isfinite(best_cost):
                curr_key, sub = jax.random.split(curr_key)
                samples, curr_key = sample_informed_hyperspheroid(curr_key, q_start, q_goal, best_cost, batch_size)
            else:
                samples, curr_key = self._rand_in_box(curr_key, batch_size)
            if use_goal_bias:
                samples = samples.at[0].set(q_goal)
            active_nodes = nodes[:node_count, :]
            nearest_idx = nearest_neighbors(active_nodes, samples)
            q_near = active_nodes[nearest_idx]
            q_new = steer_towards(q_near, samples, self.step_size)
            in_collision = self.collision_fn_batch(q_new)
            q_new_np = np.array(q_new)
            in_collision_np = np.array(in_collision)
            nearest_idx_np = np.array(nearest_idx)
            for i in range(batch_size):
                if in_collision_np[i]:
                    continue
                if node_count >= self.max_nodes:
                    break
                q_insert = jnp.array(q_new_np[i])
                parent = int(nearest_idx_np[i])
                parent_cost = float(cost[parent])
                add_cost = float(jnp.linalg.norm(q_insert - active_nodes[parent]))
                new_cost = parent_cost + add_cost
                nodes = nodes.at[node_count].set(q_insert)
                parents = parents.at[node_count].set(parent)
                cost = cost.at[node_count].set(new_cost)
                if float(jnp.linalg.norm(q_insert - q_goal)) < 1e-2:
                    if new_cost < float(best_cost):
                        best_cost = new_cost
                        best_goal_idx = int(node_count)
                node_count += 1
            if it % 100 == 0:
                print(f"iter {it}, nodes={node_count}, best_cost={best_cost}")
        if best_goal_idx == -1:
            print("No path found")
            return None
        path = []
        idx = best_goal_idx
        nodes_host = np.array(nodes[:node_count])
        parents_host = np.array(parents[:node_count])
        while idx != -1:
            path.append(nodes_host[idx])
            idx = int(parents_host[idx])
        path = np.array(path[::-1])
        return path
