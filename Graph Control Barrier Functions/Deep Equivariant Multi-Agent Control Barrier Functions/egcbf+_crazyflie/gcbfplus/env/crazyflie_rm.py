"""CrazyflieRM (interface v2): Crazyflie swarm environment for (E)GCBF+.

Implements CLAUDE_CODE_HANDOFF.md Section 9 as amended by CLAUDE_CODE_HANDOFF_ADDENDUM_v2.md:
  * rotation-matrix rigid body, instantaneous motor thrusts (official model/PARAMS), linear drag on airspeed, wind;
  * learned action = velocity reference in the agent's HEADING frame + yaw-rate reference (official GCBF+ CrazyFlie
    interface, `vel_targets_scale` = (2, 2, 0.5, 0.1)), tracked inside the env by the official low-level LQR
    (`CrazyFlie._compute_K_ll`) fed with heading-frame quantities => yaw-equivariant closed loop;
  * nominal: saturated P-controller on the goal position, expressed in the heading frame (equivariant);
  * swing-twist heading frame, canonicalisation modes {none, yaw, se3};
  * heading-frame LiDAR (official 514-ray grid rotated by the agent's yaw), reserved floor node;
  * density randomisation at reset (N fixed, random area side l), spherical obstacles at fixed density.

State per agent (21): p(3, world) | v(3, world) | vec(R)(9, row-major) | omega(3, body) | w_hat(3, world)
Non-agent nodes (goal, LiDAR hit, floor point) carry [position, 0, ..., 0].
Action (4, in [-1, 1]): v_ref^H = (2 u0, 2 u1, 0.5 u2) in the heading frame, yaw-rate ref = 0.1 u3.
"""
import functools as ft
import pathlib
import warnings

import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from typing import NamedTuple, Optional, Tuple

from ..utils.graph import EdgeBlock, GetGraph, GraphsTuple
from ..utils.typing import Action, Array, Cost, Done, Info, Pos3d, Reward, State
from ..utils.utils import merge01, jax_vmap
from .base import MultiAgentEnv, RolloutResult
from .obstacle import Obstacle, Sphere
from .utils import inside_obstacles, raytracing
from .crazyflie import CrazyFlie


# ----------------------------------------------------------------------------------------------------------------------
# Small SO(3) helpers
# ----------------------------------------------------------------------------------------------------------------------
E1 = jnp.array([1.0, 0.0, 0.0])
E3 = jnp.array([0.0, 0.0, 1.0])


def hat(w: Array) -> Array:
    return jnp.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def vee(M: Array) -> Array:
    return jnp.array([M[2, 1], M[0, 2], M[1, 0]])


def rot_z(angle: Array) -> Array:
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def safe_norm(x: Array, axis=-1, keepdims=False, eps=1e-12) -> Array:
    return jnp.sqrt(jnp.sum(x ** 2, axis=axis, keepdims=keepdims) + eps)


def gram_schmidt(R: Array) -> Array:
    """Re-orthonormalise a near-rotation matrix (columns b1, b2, b3). Equivariant under left rotations."""
    b1 = R[:, 0] / safe_norm(R[:, 0])
    b2 = R[:, 1] - jnp.dot(b1, R[:, 1]) * b1
    b2 = b2 / safe_norm(b2)
    b3 = jnp.cross(b1, b2)
    return jnp.stack([b1, b2, b3], axis=1)


def swing_twist_frame(R: Array) -> Array:
    """Heading frame Q = [b1~, e3 x b1~, e3] (Section 9.4).

    Q_tilt is the minimal rotation taking b3 -> e3 (Rodrigues); b1~ = Q_tilt b1 is the levelled nose.
    Smooth everywhere except b3 = -e3 (inverted), unreachable under the tilt guard.
    """
    b1, b3 = R[:, 0], R[:, 2]
    v = jnp.cross(b3, E3)
    c = jnp.clip(jnp.dot(b3, E3), -1.0 + 1e-6, 1.0)
    vx = hat(v)
    Q_tilt = jnp.eye(3) + vx + vx @ vx / (1.0 + c)
    b1t = Q_tilt @ b1
    b1t = b1t.at[2].set(0.0)  # numerically horizontal already; remove round-off
    b1t = b1t / safe_norm(b1t)
    b2t = jnp.cross(E3, b1t)
    return jnp.stack([b1t, b2t, E3], axis=1)


def heading_angle(R: Array) -> Array:
    """Swing-twist yaw angle (only used by tests / diagnostics)."""
    Q = swing_twist_frame(R)
    return jnp.arctan2(Q[1, 0], Q[0, 0])


class CrazyflieRM(MultiAgentEnv):
    AGENT = 0
    GOAL = 1
    OBS = 2
    FLOOR = 3

    # state slices
    P = slice(0, 3)
    V = slice(3, 6)
    ROT = slice(6, 15)
    OMEGA = slice(15, 18)
    W_HAT = slice(18, 21)

    class EnvState(NamedTuple):
        agent: State  # (N, 21)
        goal: State  # (N, 21) position + zeros
        obstacle: Obstacle  # Sphere, fixed max count, inactive ones parked far away
        wind: Array  # (3,) true wind, world frame
        area: Array  # () area side length l of this episode

        @property
        def n_agent(self) -> int:
            return self.agent.shape[0]

    EnvGraphsTuple = GraphsTuple[State, EnvState]

    PARAMS = {
        # geometry / sensing (official CrazyFlie values)
        "drone_radius": 0.05,
        "comm_radius": 1.0,
        "n_rays": 32,  # LiDAR grid parameter: 16 elevations x 32 azimuths + 2 poles = 514 rays
        "n_returns": 16,  # keep the 16 closest hits
        # rigid body (official PARAMS)
        "m": 0.0299,
        "Ixx": 1.395e-5,
        "Iyy": 1.395e-5,
        "Izz": 2.173e-5,
        "g": 9.81,
        # actuation (official PARAMS; normalize_by_CT => motor commands are thrusts in N)
        "CT": 3.1582e-10,
        "CD": 7.9379e-12,
        "d": 0.03973,
        "motor_f_max": 0.15,  # per-motor thrust limit [N] (hover 0.0733 N); official code has no limit
        "vel_targets_scale": [2.0, 2.0, 0.5, 0.1],  # official: vx, vy, vz [m/s], yaw rate [rad/s]
        # aerodynamics / wind
        "drag_xy": 0.01,  # linear drag [N s/m] on airspeed, isotropic in xy (needed for exact yaw equivariance)
        "drag_z": 0.015,
        "wind_max": 0.5,  # [m/s]
        "wind_sigma": 0.05,  # std of the per-agent wind estimate error [m/s]
        # nominal controller: v_ref = sat_{|.|<=v_max}(k_p (p_goal - p)) in the heading frame, yaw rate 0
        "k_p": 3.0,  # [1/s]; tested 1/3/5/10: 3 = stiffest without oscillation (10 = official-equivalent limit-cycles)
        "v_max": 1.0,  # [m/s]
        # scene
        "density_range": [0.125, 8.0],  # agents per m^3 (log-uniform) for training
        "z_min": 0.2,  # spawn/goal height lower bound
        "obs_density": 0.625,  # obstacles per m^3 (= EGCBF: 5 in 2^3)
        "obs_radius_range": [0.05, 0.3],
        "n_obs_max": 40,
        # simulation / scene switches (used by the gated env checks of addendum v2)
        "n_substeps": 1,  # RK4 steps per 0.03 s policy step (official: 1)
        "random_yaw": True,
        "floor": True,
        "canon": "none",  # none | yaw | se3
    }

    def __init__(
            self,
            num_agents: int,
            area_size: Optional[float] = None,
            max_step: int = 256,
            max_travel: float = None,
            dt: float = 0.03,
            params: dict = None,
    ):
        params = dict(self.PARAMS) if params is None else {**self.PARAMS, **params}  # never mutate class PARAMS
        super().__init__(num_agents, area_size, max_step, max_travel, dt, params)
        assert params["canon"] in ("none", "yaw", "se3")
        self.n_rays = params["n_returns"]
        self.sim_dt = dt / params["n_substeps"]
        self.J = jnp.array([params["Ixx"], params["Iyy"], params["Izz"]])
        self.T_hover = params["m"] * params["g"]
        self.drag = jnp.array([params["drag_xy"], params["drag_xy"], params["drag_z"]])
        self.vel_scale = jnp.array(params["vel_targets_scale"])
        # gravity direction ("up") used as an edge-feature block; only rotated in unit tests of the se3 arm.
        self.gravity_dir = E3

        # official mixer (normalize_by_CT): [T, tau_x, tau_y, tau_z] = M @ f
        sd = np.sqrt(2) * params["d"]
        k = params["CD"] / params["CT"]
        self.mixer = jnp.array([
            [1.0, 1.0, 1.0, 1.0],
            [-sd, -sd, sd, sd],
            [-sd, sd, sd, -sd],
            [-k, k, -k, k],
        ])
        self.u_eq = jnp.full(4, self.T_hover / 4)
        # official low-level LQR gain (4 x 9 on [phi, theta, psi, p, q, r, vx, vy, vz]; psi column is zero),
        # computed by the official code from the same PARAMS.
        cf_params = dict(CrazyFlie.PARAMS)
        for key in ("m", "Ixx", "Iyy", "Izz", "CT", "CD", "d"):
            cf_params[key] = params[key]
        self.K_ll = jnp.array(CrazyFlie(num_agents=1, area_size=1.0, params=cf_params)._K_ll)

        # unit ray directions of the official LiDAR grid (Sphere/Cuboid branch of env.utils.get_lidar)
        nb = params["n_rays"]
        thetas = np.linspace(-np.pi / 2 + 2 * np.pi / nb, np.pi / 2 - 2 * np.pi / nb, nb // 2)
        phis = np.linspace(-np.pi, np.pi - 2 * np.pi / nb, nb)
        th, ph = np.meshgrid(thetas, phis, indexing="ij")
        dirs = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)], axis=-1).reshape(-1, 3)
        dirs = np.concatenate([dirs, [[0.0, 0.0, 1.0]], [[0.0, 0.0, -1.0]]], axis=0)
        self.ray_dirs = jnp.array(dirs)  # (514, 3)

    # ------------------------------------------------------------------------------------------------------------------
    # dimensions
    # ------------------------------------------------------------------------------------------------------------------
    @property
    def state_dim(self) -> int:
        return 21

    @property
    def node_dim(self) -> int:
        return 3  # one-hot: agent 001, goal 010, obstacle (LiDAR hit or floor point) 100

    @property
    def edge_dim(self) -> int:
        return 21  # p, v, b3, b1, omega_W, w_hat, gravity dir (all world-frame 3-vectors)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def canon(self) -> str:
        return self._params["canon"]

    @property
    def comm_radius(self) -> float:
        return self._params["comm_radius"]

    @property
    def n_nodes(self) -> int:
        return self.num_agents * (3 + self.n_rays)

    # ------------------------------------------------------------------------------------------------------------------
    # dynamics
    # ------------------------------------------------------------------------------------------------------------------
    def motor_thrusts(self, x: State, u: Action) -> Array:
        """Low-level LQR (official gains) fed with heading-frame quantities => yaw-equivariant. Returns 4 thrusts."""
        R = x[self.ROT].reshape(3, 3)
        Q = swing_twist_frame(R)
        Rc = Q.T @ R  # canonical attitude (heading removed)
        phi = jnp.arctan2(Rc[2, 1], Rc[2, 2])
        theta = -jnp.arcsin(jnp.clip(Rc[2, 0], -1.0, 1.0))
        w = x[self.OMEGA]
        yaw_rate = jnp.dot(E3, R @ w)
        v_h = Q.T @ x[self.V]
        ref = jnp.clip(u, -1.0, 1.0) * self.vel_scale
        # [phi, theta, psi(=0, zero gain), p, q, r (yaw-rate error), vx, vy, vz (heading-frame velocity error)]
        err = jnp.array([phi, theta, 0.0, w[0], w[1], yaw_rate - ref[3], v_h[0] - ref[0], v_h[1] - ref[1],
                         v_h[2] - ref[2]])
        f = self.u_eq - self.K_ll @ err
        return jnp.clip(f, 0.0, self._params["motor_f_max"])

    def xdot_single(self, x: State, u: Action, wind: Array) -> State:
        """Continuous closed-loop dynamics of one agent (addendum v2, Section 9.2)."""
        m, g = self._params["m"], self._params["g"]
        v = x[self.V]
        R = x[self.ROT].reshape(3, 3)
        w = x[self.OMEGA]
        wrench = self.mixer @ self.motor_thrusts(x, u)
        T, tau = wrench[0], wrench[1:]
        Jw = self.J * w
        p_dot = v
        v_dot = -g * E3 + (T / m) * R[:, 2] - self.drag * (v - wind) / m
        R_dot = R @ hat(w)
        w_dot = (tau - jnp.cross(w, Jw)) / self.J
        return jnp.concatenate([p_dot, v_dot, R_dot.reshape(-1), w_dot, jnp.zeros(3)])

    def _renormalize(self, x: State) -> State:
        R = gram_schmidt(x[self.ROT].reshape(3, 3))
        return x.at[self.ROT].set(R.reshape(-1))

    def agent_step_single(self, x: State, u: Action, wind: Array) -> State:
        """One policy step: n_substeps RK4 steps of sim_dt with zero-order-hold action."""
        h = self.sim_dt

        def substep(x_, _):
            f = lambda s: self.xdot_single(s, u, wind)
            k1 = f(x_)
            k2 = f(x_ + 0.5 * h * k1)
            k3 = f(x_ + 0.5 * h * k2)
            k4 = f(x_ + h * k3)
            x_new = x_ + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            return self._renormalize(x_new), None

        x_final, _ = lax.scan(substep, x, None, length=self._params["n_substeps"])
        return x_final

    def agent_step(self, agent_states: State, action: Action, wind: Array) -> State:
        return jax.vmap(self.agent_step_single, in_axes=(0, 0, None))(agent_states, action, wind)

    def control_affine_dyn_single(self, x: State) -> Tuple[Array, Array]:
        """f = xdot(x, 0), g = d xdot / du (x, 0) of the closed loop with the LQR (official trick), using the
        agent's wind estimate."""
        fn = lambda u: self.xdot_single(x, u, x[self.W_HAT])
        u0 = jnp.zeros(self.action_dim)
        return fn(u0), jax.jacobian(fn)(u0)

    def control_affine_dyn(self, state: State) -> Tuple[Array, Array]:
        assert state.ndim == 2
        return jax_vmap(self.control_affine_dyn_single)(state)

    def state_lim(self, state: Optional[State] = None) -> Tuple[State, State]:
        return -jnp.inf * jnp.ones(self.state_dim), jnp.inf * jnp.ones(self.state_dim)  # no state clipping

    def action_lim(self) -> Tuple[Action, Action]:
        return -jnp.ones(4), jnp.ones(4)

    # ------------------------------------------------------------------------------------------------------------------
    # nominal controller (Lee geometric, holds the current heading)
    # ------------------------------------------------------------------------------------------------------------------
    def u_ref_single(self, x: State, goal: State) -> Action:
        prm = self._params
        Q = swing_twist_frame(x[self.ROT].reshape(3, 3))
        v_des = prm["k_p"] * (goal[:3] - x[self.P])
        v_des = v_des * jnp.minimum(1.0, prm["v_max"] / safe_norm(v_des))
        v_h = Q.T @ v_des
        u = jnp.concatenate([v_h / self.vel_scale[:3], jnp.zeros(1)])  # hold heading (yaw-rate ref 0)
        return jnp.clip(u, -1.0, 1.0)

    def u_ref(self, graph: GraphsTuple) -> Action:
        n = self.num_agents
        agent = graph.states[:n]
        goal = graph.states[n: 2 * n]
        return jax_vmap(self.u_ref_single)(agent, goal)

    # ------------------------------------------------------------------------------------------------------------------
    # graph construction
    # ------------------------------------------------------------------------------------------------------------------
    def agent_edge_state(self, x: State) -> State:
        """edge_state(agent) = [p, v, b3, b1, R omega, w_hat, gravity dir] (21), all O(1) world-frame 3-vectors."""
        R = x[self.ROT].reshape(3, 3)
        return jnp.concatenate([x[self.P], x[self.V], R[:, 2], R[:, 0], R @ x[self.OMEGA], x[self.W_HAT],
                                self.gravity_dir])

    def edge_state(self, states: State) -> State:
        """Agents (first N nodes): full edge state. Goal / LiDAR / floor / padding: [position, 0, ..., 0]."""
        n = self.num_agents
        agent_es = jax.vmap(self.agent_edge_state)(states[:n])
        other_es = jnp.concatenate([states[n:, :3], jnp.zeros((states.shape[0] - n, self.edge_dim - 3))], axis=1)
        return jnp.concatenate([agent_es, other_es], axis=0)

    def node_frames(self, states: State) -> Array:
        """Canonicalisation frame Q of every node (identity for non-agents; only receivers' frames are used and
        receivers are always agents or the padding node)."""
        n_all = states.shape[0]
        eye = jnp.broadcast_to(jnp.eye(3), (n_all, 3, 3))
        if self.canon == "none":
            return eye
        R = states[: self.num_agents, self.ROT].reshape(-1, 3, 3)
        if self.canon == "yaw":
            Q = jax.vmap(swing_twist_frame)(R)
        else:  # se3
            Q = R
        return eye.at[: self.num_agents].set(Q)

    def canonicalize(self, edge_feats: Array, Q_recv: Array) -> Array:
        """Rotate every 3-vector block of each edge into the receiver frame: x -> Q_recv^T x."""
        if self.canon == "none":
            return edge_feats
        blocks = [jnp.einsum("eji,ej->ei", Q_recv, edge_feats[:, k: k + 3]) for k in range(0, self.edge_dim, 3)]
        return jnp.concatenate(blocks, axis=1)

    def add_edge_feats(self, graph: GraphsTuple, state: State) -> GraphsTuple:
        assert graph.is_single
        assert state.ndim == 2
        es = self.edge_state(state)
        edge_feats = es[graph.receivers] - es[graph.senders]
        # clip the relative-position block to the communication radius (official)
        feats_norm = jnp.sqrt(1e-6 + jnp.sum(edge_feats[:, :3] ** 2, axis=-1, keepdims=True))
        R = self.comm_radius
        coef = jnp.where(feats_norm > R, R / jnp.maximum(feats_norm, R), 1.0)
        edge_feats = edge_feats.at[:, :3].set(edge_feats[:, :3] * coef)
        Q = self.node_frames(state)
        edge_feats = self.canonicalize(edge_feats, Q[graph.receivers])
        return graph._replace(edges=edge_feats, states=state)

    def node_feats_and_types(self) -> Tuple[Array, Array]:
        """Constant node one-hots and types (unpadded). Layout: agents | goals | LiDAR hits | floor points."""
        n, n_hits = self.num_agents, self.num_agents * self.n_rays
        node_feats = jnp.zeros((self.n_nodes, 3))
        node_feats = node_feats.at[:n, 2].set(1)
        node_feats = node_feats.at[n: 2 * n, 1].set(1)
        node_feats = node_feats.at[2 * n:, 0].set(1)
        node_type = jnp.zeros(self.n_nodes, dtype=jnp.int32)
        node_type = node_type.at[n: 2 * n].set(self.GOAL)
        node_type = node_type.at[2 * n: 2 * n + n_hits].set(self.OBS)
        node_type = node_type.at[2 * n + n_hits:].set(self.FLOOR)
        return node_feats, node_type

    def get_lidar_single(self, pos: Pos3d, R: Array, obstacles: Obstacle) -> Pos3d:
        """Official 514-ray grid, rotated by the agent's heading (yaw part of the swing-twist frame)."""
        Q = swing_twist_frame(R)
        dirs = self.ray_dirs @ Q.T
        starts = jnp.broadcast_to(pos, dirs.shape)
        ends = starts + dirs * self.comm_radius
        return raytracing(starts, ends, obstacles, self.n_rays)

    def get_graph(self, state: EnvState, lidar_data: Optional[Pos3d] = None, floor_pts: Optional[Pos3d] = None
                  ) -> GraphsTuple:
        n, n_rays = self.num_agents, self.n_rays
        n_hits = n * n_rays
        agent_pos = state.agent[:, :3]
        if lidar_data is None:
            R_all = state.agent[:, self.ROT].reshape(-1, 3, 3)
            lidar_data = merge01(jax.vmap(self.get_lidar_single, in_axes=(0, 0, None))(
                agent_pos, R_all, state.obstacle))  # (n * n_rays, 3)
        if floor_pts is None:
            floor_pts = agent_pos.at[:, 2].set(0.0)

        node_feats, node_type = self.node_feats_and_types()

        pad = lambda p: jnp.concatenate([p, jnp.zeros((p.shape[0], self.state_dim - 3))], axis=1)
        states = jnp.concatenate([state.agent, pad(state.goal[:, :3]), pad(lidar_data), pad(floor_pts)], axis=0)

        R_c = self.comm_radius
        id_agent = jnp.arange(n)
        zeros = lambda a, b: jnp.zeros((a, b, self.edge_dim))
        # agent - agent
        dist = jnp.linalg.norm(agent_pos[:, None, :] - agent_pos[None, :, :], axis=-1)
        dist = dist + jnp.eye(n) * (R_c + 1)
        blocks = [EdgeBlock(zeros(n, n), dist < R_c, id_agent, id_agent)]
        # agent - goal (always connected)
        blocks.append(EdgeBlock(zeros(n, n), jnp.eye(n, dtype=bool), id_agent, jnp.arange(n, 2 * n)))
        # agent - own LiDAR hits
        for i in range(n):
            id_hits = jnp.arange(2 * n + i * n_rays, 2 * n + (i + 1) * n_rays)
            hit_dist = jnp.linalg.norm(agent_pos[i] - lidar_data[i * n_rays:(i + 1) * n_rays], axis=-1)
            blocks.append(EdgeBlock(zeros(1, n_rays), (hit_dist < R_c - 0.1)[None], id_agent[i][None], id_hits))
        # agent - own floor point
        id_floor = jnp.arange(2 * n + n_hits, 3 * n + n_hits)
        floor_mask = jnp.diag((agent_pos[:, 2] < R_c - 0.1) & self._params["floor"])
        blocks.append(EdgeBlock(zeros(n, n), floor_mask, id_agent, id_floor))

        graph = GetGraph(nodes=node_feats, node_type=node_type, edge_blocks=blocks, env_states=state,
                         states=states).to_padded()
        return self.add_edge_feats(graph, graph.states)

    # ------------------------------------------------------------------------------------------------------------------
    # reset / step
    # ------------------------------------------------------------------------------------------------------------------
    def _sample_points(self, key, n, l, obstacles, min_dist):
        """Sequential rejection sampling of n points in [0,l]^2 x [z_min,l], pairwise > min_dist and outside
        obstacles (+min_dist). If a point cannot be placed in max_iter tries, the whole set is resampled
        (never accepts an invalid sample)."""
        z_min = self._params["z_min"]
        max_iter = 1024
        lo = jnp.array([0.0, 0.0, z_min])
        hi = jnp.array([1.0, 1.0, 1.0]) * l

        def sample(k):
            return lo + jr.uniform(k, (3,)) * (hi - lo)

        def body(carry):
            idx, n_try, k, pts = carry
            k, k_s = jr.split(k)
            cand = sample(k_s)
            d = jnp.linalg.norm(pts - cand, axis=1)
            d = jnp.where(jnp.arange(n) < idx, d, jnp.inf)
            ok = (d.min() > min_dist) & ~inside_obstacles(cand, obstacles, r=min_dist)
            pts = jnp.where(ok, pts.at[idx].set(cand), pts)
            idx = jnp.where(ok, idx + 1, idx)
            n_try = jnp.where(ok, 0, n_try + 1)
            restart = n_try >= max_iter
            idx = jnp.where(restart, 0, idx)
            n_try = jnp.where(restart, 0, n_try)
            return idx, n_try, k, pts

        def cond(carry):
            return carry[0] < n

        _, _, _, pts = lax.while_loop(cond, body, (0, 0, key, jnp.zeros((n, 3))))
        return pts

    def reset(self, key: Array) -> GraphsTuple:
        prm = self._params
        n = self.num_agents
        k_l, k_obs_n, k_obs_p, k_obs_r, k_ag, k_goal, k_yaw, k_w1, k_w2, k_w3, k_west = jr.split(key, 11)

        # area side: fixed (evaluation) or density randomisation (training)
        if self.area_size is None:
            lo, hi = np.log(prm["density_range"][0]), np.log(prm["density_range"][1])
            rho = jnp.exp(jr.uniform(k_l, (), minval=lo, maxval=hi))
            l = (n / rho) ** (1.0 / 3.0)
        else:
            l = jnp.array(self.area_size, dtype=jnp.float32)

        # obstacles at fixed density, inactive ones parked far away
        n_max = prm["n_obs_max"]
        n_obs = jnp.minimum(jnp.round(prm["obs_density"] * l ** 3), n_max)
        obs_pos = jr.uniform(k_obs_p, (n_max, 3)) * l
        obs_r = jr.uniform(k_obs_r, (n_max,), minval=prm["obs_radius_range"][0], maxval=prm["obs_radius_range"][1])
        active = jnp.arange(n_max) < n_obs
        obs_pos = jnp.where(active[:, None], obs_pos, -1e4)
        obstacles = jax.vmap(Sphere.create)(obs_pos, obs_r)

        min_dist = 4 * prm["drone_radius"]
        pos = self._sample_points(k_ag, n, l, obstacles, min_dist)
        goal = self._sample_points(k_goal, n, l, obstacles, min_dist)

        yaw = jr.uniform(k_yaw, (n,), minval=0.0, maxval=2 * np.pi) * float(prm["random_yaw"])
        R0 = jax.vmap(rot_z)(yaw).reshape(n, 9)

        w_dir = jr.uniform(k_w1, (), minval=0.0, maxval=2 * np.pi)
        w_mag = jr.uniform(k_w2, (), minval=0.0, maxval=prm["wind_max"])
        w_z = jr.uniform(k_w3, (), minval=-0.2 * prm["wind_max"], maxval=0.2 * prm["wind_max"])
        wind = jnp.array([w_mag * jnp.cos(w_dir), w_mag * jnp.sin(w_dir), w_z])
        w_hat = wind + prm["wind_sigma"] * jr.normal(k_west, (n, 3))

        agent = jnp.concatenate([pos, jnp.zeros((n, 3)), R0, jnp.zeros((n, 3)), w_hat], axis=1)
        goal_states = jnp.concatenate([goal, jnp.zeros((n, self.state_dim - 3))], axis=1)
        env_state = self.EnvState(agent, goal_states, obstacles, wind, l)
        return self.get_graph(env_state)

    def step(self, graph: EnvGraphsTuple, action: Action, get_eval_info: bool = False
             ) -> Tuple[EnvGraphsTuple, Reward, Cost, Done, Info]:
        env_state = graph.env_states
        agent = env_state.agent
        action = self.clip_action(action)
        assert action.shape == (self.num_agents, self.action_dim)
        next_agent = self.agent_step(agent, action, env_state.wind)

        reward = -(jnp.linalg.norm(action - self.u_ref(graph), axis=1) ** 2).mean()
        cost = self.get_cost(graph)
        done = jnp.array(False)
        info = {}
        if get_eval_info:
            info["inside_obstacles"] = inside_obstacles(agent[:, :3], env_state.obstacle,
                                                        r=self._params["drone_radius"])
        next_state = env_state._replace(agent=next_agent)
        return self.get_graph(next_state), reward, cost, done, info

    def get_cost(self, graph: GraphsTuple) -> Cost:
        return self.collision_mask(graph).mean()

    def forward_graph(self, graph: GraphsTuple, action: Action) -> GraphsTuple:
        """One policy step of the agents; topology, LiDAR and floor node positions kept fixed (official)."""
        n = self.num_agents
        action = self.clip_action(action)
        next_agent = self.agent_step(graph.states[:n], action, graph.env_states.wind)
        next_states = graph.states.at[:n].set(next_agent)
        return self.add_edge_feats(graph, next_states)

    def decompress_graph(self, graph: GraphsTuple) -> GraphsTuple:
        """Inverse of GCBFPlus.compress_rollout for one graph: rebuild full node states (agent rows from env_states,
        other rows = position + zeros, padding row = -1) and the edge features."""
        n = self.num_agents
        pos = graph.states
        other = jnp.concatenate([pos[n:-1], jnp.zeros((pos.shape[0] - n - 1, self.state_dim - 3))], axis=1)
        states = jnp.concatenate([graph.env_states.agent, other, -jnp.ones((1, self.state_dim))], axis=0)
        nodes, node_type = self.node_feats_and_types()  # + padding node, as in GetGraph.to_padded
        nodes = jnp.concatenate([nodes, jnp.zeros((1, nodes.shape[1]))], axis=0)
        node_type = jnp.concatenate([node_type, jnp.full(1, -1, dtype=node_type.dtype)], axis=0)
        graph = GraphsTuple(graph.n_node, graph.n_edge, nodes, jnp.zeros((graph.receivers.shape[0], self.edge_dim)),
                            states, graph.receivers, graph.senders, node_type, graph.env_states, graph.connectivity)
        return self.add_edge_feats(graph, states)

    # ------------------------------------------------------------------------------------------------------------------
    # augmentation / symmetry utilities
    # ------------------------------------------------------------------------------------------------------------------
    def transform_states(self, states: State, Rot: Array, trans: Array) -> State:
        """Apply g = (Rot, trans) to all node states: p -> Rot p + trans; v, w_hat -> Rot (.); R -> Rot R;
        body rates omega unchanged. Non-agent nodes: positions only. Padding node untouched."""
        n = self.num_agents
        agent = states[:n]
        R = agent[:, self.ROT].reshape(-1, 3, 3)
        agent = agent.at[:, self.P].set(agent[:, self.P] @ Rot.T + trans)
        agent = agent.at[:, self.V].set(agent[:, self.V] @ Rot.T)
        agent = agent.at[:, self.ROT].set(jnp.einsum("ij,njk->nik", Rot, R).reshape(-1, 9))
        agent = agent.at[:, self.W_HAT].set(agent[:, self.W_HAT] @ Rot.T)
        other = states[n:-1]
        other = other.at[:, :3].set(other[:, :3] @ Rot.T + trans)
        return jnp.concatenate([agent, other, states[-1:]], axis=0)

    def transform_env_state(self, s: EnvState, Rot: Array, trans: Array) -> EnvState:
        agent = self.transform_states(jnp.concatenate([s.agent, s.agent[:1]], axis=0), Rot, trans)[:-1]
        goal = s.goal.at[:, :3].set(s.goal[:, :3] @ Rot.T + trans)
        obs = s.obstacle._replace(center=s.obstacle.center @ Rot.T + trans)
        return s._replace(agent=agent, goal=goal, obstacle=obs, wind=Rot @ s.wind)

    def transform_graph(self, graph: GraphsTuple, Rot: Array, trans: Array = None) -> GraphsTuple:
        """Transform the whole scene (node states + env state) and rebuild edge features (same topology)."""
        trans = jnp.zeros(3) if trans is None else trans
        states = self.transform_states(graph.states, Rot, trans)
        graph = graph._replace(env_states=self.transform_env_state(graph.env_states, Rot, trans))
        return self.add_edge_feats(graph, states)

    def rotate_graph(self, graph: GraphsTuple, angle: Array) -> GraphsTuple:
        """Yaw rotation of the whole scene about e3 (data-augmentation arm)."""
        return self.transform_graph(graph, rot_z(angle))

    # ------------------------------------------------------------------------------------------------------------------
    # masks
    # ------------------------------------------------------------------------------------------------------------------
    def _agent_dist(self, graph: GraphsTuple) -> Array:
        pos = graph.env_states.agent[:, :3]
        dist = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        return dist + jnp.eye(self.num_agents) * 1e6

    def _mask(self, graph: GraphsTuple, k_agent: float, k_obs: float) -> Array:
        r = self._params["drone_radius"]
        pos = graph.env_states.agent[:, :3]
        agent = (self._agent_dist(graph) < k_agent * r).any(axis=1)
        obs = inside_obstacles(pos, graph.env_states.obstacle, k_obs * r)
        floor = (pos[:, 2] < k_obs * r) & self._params["floor"]
        return agent | obs | floor

    def safe_mask(self, graph: GraphsTuple) -> Array:
        r = self._params["drone_radius"]
        pos = graph.env_states.agent[:, :3]
        agent = (self._agent_dist(graph) > 4 * r).all(axis=1)
        obs = ~inside_obstacles(pos, graph.env_states.obstacle, 2 * r)
        return agent & obs & ((pos[:, 2] > 2 * r) | (not self._params["floor"]))

    def unsafe_mask(self, graph: GraphsTuple) -> Array:
        return self._mask(graph, 2.5, 1.5)

    def collision_mask(self, graph: GraphsTuple) -> Array:
        return self._mask(graph, 2.0, 1.0)

    def finish_mask(self, graph: GraphsTuple) -> Array:
        pos = graph.env_states.agent[:, :3]
        goal = graph.env_states.goal[:, :3]
        return jnp.linalg.norm(pos - goal, axis=1) < self._params["drone_radius"] * 2

    def render_video(self, rollout: RolloutResult, video_path: pathlib.Path, Ta_is_unsafe=None,
                     viz_opts: dict = None, **kwargs) -> None:
        warnings.warn("CrazyflieRM.render_video is not implemented (not needed for the current scope).")
