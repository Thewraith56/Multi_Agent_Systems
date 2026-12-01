"""CrazyflieRMCTBR (interface v1, kept for reproducibility): Crazyflie swarm env with thrust + body-rate actions.

This is the interface under which GCBF+'s CBF-QP teacher was found to be inactive (L_g h ~ 0): see docs/PROJECT_REPORT.md.
The main environment of this repository is `crazyflie_rm.CrazyflieRM` (velocity references, interface v2).


Implements the spec in CLAUDE_CODE_HANDOFF.md, Section 9:
  * rigid body with rotation matrix (no Euler angles), collective thrust + body rates (CTBR) actions,
    onboard-style rate PI controller, first-order actuator lag, linear drag on airspeed, constant wind;
  * Lee geometric nominal controller holding the current heading (yaw-equivariant);
  * swing-twist heading frame, canonicalisation modes {none, yaw, se3};
  * heading-frame LiDAR (official 514-ray grid rotated by the agent's yaw), reserved floor node;
  * density randomisation at reset (N fixed, random area side l), spherical obstacles at fixed density.

State layout per agent (28):
  p(3, world) | v(3, world) | vec(R)(9, row-major) | omega(3, body) | a = (T_act, tau_act)(4, body)
  | xi(3, rate-PI integral) | w_hat(3, world wind estimate)
Non-agent nodes (goal, LiDAR hit, floor point) carry [position, 0, ..., 0].

Action (4, normalised to [-1, 1]): u0 -> collective thrust T_cmd = T_hover + s_T * u0,
u_{1:3} -> desired body rates omega_des = s_omega * u_{1:3}. Body-frame box => invariant under yaw.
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


class CrazyflieRMCTBR(MultiAgentEnv):
    AGENT = 0
    GOAL = 1
    OBS = 2
    FLOOR = 3

    # state slices
    P = slice(0, 3)
    V = slice(3, 6)
    ROT = slice(6, 15)
    OMEGA = slice(15, 18)
    ACT = slice(18, 22)
    XI = slice(22, 25)
    W_HAT = slice(25, 28)

    class EnvState(NamedTuple):
        agent: State  # (N, 28)
        goal: State  # (N, 28) position + zeros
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
        # actuation. Crazyflie 2.x: arm length 46 mm (x-config moment arm = L / sqrt(2)); yaw torque / thrust ratio
        # kappa = CD / CT from the official PARAMS; per-motor thrust limit ~0.15 N (thrust-to-weight ~2).
        "arm_length": 0.046,
        "kappa": 7.9379e-12 / 3.1582e-10,
        "motor_f_max": 0.15,
        "tau_m": 0.03,  # first-order actuator (motor) lag [s]
        "s_T": 0.30,  # thrust half-range [N] around hover
        "s_omega": [4.0, 4.0, 1.0],  # body-rate command range [rad/s]
        "K_P": [17.0, 17.0, 10.0],  # rate-loop P gain [1/s] (desired angular accel = K_P (w_des - w) + K_I xi)
        "K_I": [5.0, 5.0, 2.0],  # rate-loop I gain [1/s^2]
        "tilt_max": np.pi / 4,  # tilt guard 45 deg
        # aerodynamics / wind
        "drag_xy": 0.01,  # linear drag [N s/m] on airspeed, isotropic in xy (needed for exact yaw equivariance)
        "drag_z": 0.015,
        "wind_max": 0.5,  # [m/s]
        "wind_sigma": 0.05,  # std of the per-agent wind estimate error [m/s]
        # nominal Lee controller
        "k_p": 2.0,  # [1/s^2], position error saturated at sat_dist
        "k_v": 2.0,  # [1/s]  => cruise speed k_p * sat_dist / k_v = 1 m/s
        "sat_dist": 1.0,
        "k_R": 6.0,  # attitude gain [1/s]
        # scene
        "density_range": [0.125, 8.0],  # agents per m^3 (log-uniform) for training
        "z_min": 0.2,  # spawn/goal height lower bound
        "obs_density": 0.625,  # obstacles per m^3 (= EGCBF: 5 in 2^3)
        "obs_radius_range": [0.05, 0.3],
        "n_obs_max": 40,
        # simulation
        "n_substeps": 15,  # 15 x 2 ms = 30 ms policy step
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
        self.s_omega = jnp.array(params["s_omega"])
        self.K_P = jnp.array(params["K_P"])
        self.K_I = jnp.array(params["K_I"])
        self.drag = jnp.array([params["drag_xy"], params["drag_xy"], params["drag_z"]])
        # gravity direction ("up") used as an edge-feature block; only rotated in unit tests of the se3 arm.
        self.gravity_dir = E3

        # mixer: [T, tau_x, tau_y, tau_z] = M @ f, motors in x configuration
        l = params["arm_length"] / np.sqrt(2)
        k = params["kappa"]
        self.mixer = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [-l, -l, l, l],
            [-l, l, l, -l],
            [-k, k, -k, k],
        ])
        self.mixer_inv = np.linalg.inv(self.mixer)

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
        return 28

    @property
    def node_dim(self) -> int:
        return 3  # one-hot: agent 001, goal 010, obstacle (LiDAR hit or floor point) 100

    @property
    def edge_dim(self) -> int:
        return 25  # p, v, b3, b1, omega_W, T (scalar), R J^-1 tau, w_hat, gravity dir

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
    def action_to_cmd(self, x: State, u: Action, tilt_guard: bool = True) -> Tuple[Array, Array]:
        """Normalised action -> (T_cmd, omega_des), with the tilt guard (Section 9.3)."""
        T_cmd = self.T_hover + self._params["s_T"] * u[0]
        w_des = self.s_omega * u[1:4]
        if tilt_guard:
            R = x[self.ROT].reshape(3, 3)
            b3 = R[:, 2]
            axis_w = jnp.cross(E3, b3)
            sin_tilt = safe_norm(axis_w)
            cos_tilt = jnp.dot(b3, E3)
            tilt = jnp.arctan2(sin_tilt, cos_tilt)
            n = R.T @ (axis_w / sin_tilt)
            w_proj = jnp.maximum(0.0, jnp.dot(w_des, n)) * n
            w_des = jnp.where(tilt >= self._params["tilt_max"], w_des - w_proj, w_des)
        return T_cmd, w_des

    def clip_motors(self, T: Array, tau: Array) -> Tuple[Array, Array]:
        f = self.mixer_inv @ jnp.concatenate([T[None], tau])
        f = jnp.clip(f, 0.0, self._params["motor_f_max"])
        out = self.mixer @ f
        return out[0], out[1:]

    def xdot_single(self, x: State, u: Action, wind: Array, tilt_guard: bool = True) -> State:
        """Continuous closed-loop dynamics of one agent (Section 9.2)."""
        m, g = self._params["m"], self._params["g"]
        v = x[self.V]
        R = x[self.ROT].reshape(3, 3)
        w = x[self.OMEGA]
        T_act, tau_act = x[18], x[19:22]
        xi = x[self.XI]

        T_cmd, w_des = self.action_to_cmd(x, u, tilt_guard)
        Jw = self.J * w
        tau_cmd = self.J * (self.K_P * (w_des - w) + self.K_I * xi) + jnp.cross(w, Jw)
        T_cmd, tau_cmd = self.clip_motors(T_cmd, tau_cmd)

        p_dot = v
        v_dot = -g * E3 + (T_act / m) * R[:, 2] - self.drag * (v - wind) / m
        R_dot = R @ hat(w)
        w_dot = (tau_act - jnp.cross(w, Jw)) / self.J
        a_dot = (jnp.concatenate([T_cmd[None], tau_cmd]) - jnp.concatenate([T_act[None], tau_act])) / \
            self._params["tau_m"]
        xi_dot = w_des - w
        w_hat_dot = jnp.zeros(3)
        return jnp.concatenate([p_dot, v_dot, R_dot.reshape(-1), w_dot, a_dot, xi_dot, w_hat_dot])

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
        """f = xdot(x, 0), g = d xdot / du (x, 0) of the continuous closed loop, using the agent's wind estimate.
        The tilt guard (non-smooth) is ignored here, as allowed by the spec."""
        wind_hat = x[self.W_HAT]
        fn = lambda u: self.xdot_single(x, u, wind_hat, tilt_guard=False)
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
        m, g = prm["m"], prm["g"]
        R = x[self.ROT].reshape(3, 3)
        e_p = x[self.P] - goal[:3]
        dist = safe_norm(e_p)
        e_p = e_p * jnp.minimum(1.0, prm["sat_dist"] / dist)
        F_des = m * (-prm["k_p"] * e_p - prm["k_v"] * x[self.V] + g * E3)
        F_des = F_des + self.drag * (x[self.V] - x[self.W_HAT])  # drag feed-forward with the wind estimate
        T_nom = jnp.dot(F_des, R[:, 2])

        # desired thrust axis, tilt-clipped to tilt_max
        b3_des = F_des / safe_norm(F_des)
        cos_max = np.cos(prm["tilt_max"])
        horiz = b3_des.at[2].set(0.0)
        h_norm = safe_norm(horiz)
        too_tilted = b3_des[2] < cos_max
        b3_clip = horiz / h_norm * np.sin(prm["tilt_max"]) + cos_max * E3
        b3_des = jnp.where(too_tilted, b3_clip, b3_des)

        b1_c = swing_twist_frame(R)[:, 0]  # current heading
        b2_des = jnp.cross(b3_des, b1_c)
        b2_des = b2_des / safe_norm(b2_des)
        R_des = jnp.stack([jnp.cross(b2_des, b3_des), b2_des, b3_des], axis=1)
        e_R = 0.5 * vee(R_des.T @ R - R.T @ R_des)
        w_nom = -prm["k_R"] * e_R

        u = jnp.concatenate([((T_nom - self.T_hover) / prm["s_T"])[None], w_nom / self.s_omega])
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
        """edge_state(agent) = [p, v, b3, b1, R omega, T/(mg), R J^-1 tau / 50, w_hat, gravity dir] (25).
        Thrust / torque are rescaled by constants (O(1) inputs); rescaling is invariant under all group actions."""
        R = x[self.ROT].reshape(3, 3)
        T_n = x[18:19] / self.T_hover
        tau_n = R @ (x[19:22] / self.J) / 50.0
        return jnp.concatenate([x[self.P], x[self.V], R[:, 2], R[:, 0], R @ x[self.OMEGA], T_n, tau_n,
                                x[self.W_HAT], self.gravity_dir])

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
        """Rotate every 3-vector block of each edge into the receiver frame: x -> Q_recv^T x. Scalar T unchanged."""
        if self.canon == "none":
            return edge_feats
        vec_starts = (0, 3, 6, 9, 12, 16, 19, 22)
        blocks = []
        for s in vec_starts:
            blocks.append(jnp.einsum("eji,ej->ei", Q_recv, edge_feats[:, s: s + 3]))
        out = jnp.concatenate(blocks[:5] + [edge_feats[:, 15:16]] + blocks[5:], axis=1)
        return out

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
        floor_mask = jnp.diag(agent_pos[:, 2] < R_c - 0.1)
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

        yaw = jr.uniform(k_yaw, (n,), minval=0.0, maxval=2 * np.pi)
        R0 = jax.vmap(rot_z)(yaw).reshape(n, 9)

        w_dir = jr.uniform(k_w1, (), minval=0.0, maxval=2 * np.pi)
        w_mag = jr.uniform(k_w2, (), minval=0.0, maxval=prm["wind_max"])
        w_z = jr.uniform(k_w3, (), minval=-0.2 * prm["wind_max"], maxval=0.2 * prm["wind_max"])
        wind = jnp.array([w_mag * jnp.cos(w_dir), w_mag * jnp.sin(w_dir), w_z])
        w_hat = wind + prm["wind_sigma"] * jr.normal(k_west, (n, 3))

        act0 = jnp.concatenate([jnp.full((n, 1), self.T_hover), jnp.zeros((n, 3))], axis=1)
        agent = jnp.concatenate([pos, jnp.zeros((n, 3)), R0, jnp.zeros((n, 3)), act0, jnp.zeros((n, 3)), w_hat],
                                axis=1)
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
        body quantities (omega, a, xi) unchanged. Non-agent nodes: positions only. Padding node untouched."""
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
        floor = pos[:, 2] < k_obs * r
        return agent | obs | floor

    def safe_mask(self, graph: GraphsTuple) -> Array:
        r = self._params["drone_radius"]
        pos = graph.env_states.agent[:, :3]
        agent = (self._agent_dist(graph) > 4 * r).all(axis=1)
        obs = ~inside_obstacles(pos, graph.env_states.obstacle, 2 * r)
        return agent & obs & (pos[:, 2] > 2 * r)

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
        warnings.warn("CrazyflieRMCTBR.render_video is not implemented (not needed for the current scope).")
