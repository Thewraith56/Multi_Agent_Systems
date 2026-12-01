
import os

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("WANDB_MODE", "disabled")

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)  # tight tolerances for the analytic equivariance checks

from gcbfplus.algo import make_algo
from gcbfplus.env import make_env
from gcbfplus.env.crazyflie_rm import heading_angle, rot_z, E3

N = 4


def env_of(canon="none", n=N, area=1.5):
    return make_env("CrazyflieRM", n, area_size=area, extra_params={"canon": canon})


def random_agent_state(env, key, max_tilt=np.pi / 4 * 0.9):
    """Random agent state (21-d, interface v2) with tilt < max_tilt; non-trivial velocity, body rates, wind estimate."""
    ks = jr.split(key, 8)
    yaw = jr.uniform(ks[0], (), minval=0, maxval=2 * np.pi)
    axis = jr.normal(ks[1], (3,)).at[2].set(0.0)
    axis = axis / jnp.linalg.norm(axis)
    tilt = jr.uniform(ks[2], (), minval=0, maxval=max_tilt)
    K = jnp.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R_tilt = jnp.eye(3) + jnp.sin(tilt) * K + (1 - jnp.cos(tilt)) * K @ K
    R = rot_z(yaw) @ R_tilt
    p = jr.uniform(ks[3], (3,), minval=0.2, maxval=1.5)
    v = 0.5 * jr.normal(ks[4], (3,))
    w = jr.normal(ks[5], (3,))
    w_hat = 0.3 * jr.normal(jr.fold_in(key, 2), (3,))
    return jnp.concatenate([p, v, R.reshape(-1), w, w_hat])


def phi_g(env, x, Rot, trans):
    R = x[env.ROT].reshape(3, 3)
    x = x.at[env.P].set(Rot @ x[env.P] + trans)
    x = x.at[env.V].set(Rot @ x[env.V])
    x = x.at[env.ROT].set((Rot @ R).reshape(-1))
    return x.at[env.W_HAT].set(Rot @ x[env.W_HAT])


def dphi_g(env, xdot, Rot):
    """Push-forward of a state derivative: dp, dv, dR, dw_hat rotate; body parts unchanged."""
    return phi_g(env, xdot, Rot, jnp.zeros(3))


# ----------------------------------------------------------------------------------------------------------------------
def test_dynamics_equivariance_with_wind():
    env = env_of()
    for i in range(10):
        k = jr.PRNGKey(i)
        x = random_agent_state(env, k)
        u = jr.uniform(jr.fold_in(k, 5), (4,), minval=-1, maxval=1)
        wind = 0.5 * jr.normal(jr.fold_in(k, 6), (3,))
        Rot = rot_z(jr.uniform(jr.fold_in(k, 7), (), maxval=2 * np.pi))
        trans = jr.normal(jr.fold_in(k, 8), (3,))
        lhs = env.xdot_single(phi_g(env, x, Rot, trans), u, Rot @ wind)
        rhs = dphi_g(env, env.xdot_single(x, u, wind), Rot)
        assert jnp.abs(lhs - rhs).max() < 1e-6
        # also the discrete policy step (RK4 + re-orthonormalisation)
        lhs = env.agent_step_single(phi_g(env, x, Rot, trans), u, Rot @ wind)
        rhs = phi_g(env, env.agent_step_single(x, u, wind), Rot, trans)
        assert jnp.abs(lhs - rhs).max() < 1e-6


def test_lqr_yaw_equivariance():
    """Low-level LQR (heading-frame inputs): identical motor thrusts for x and phi_g x with the same action."""
    env = env_of()
    for i in range(10):
        k = jr.PRNGKey(50 + i)
        x = random_agent_state(env, k)
        u = jr.uniform(jr.fold_in(k, 5), (4,), minval=-1, maxval=1)
        Rot = rot_z(jr.uniform(jr.fold_in(k, 7), (), maxval=2 * np.pi))
        f1 = env.motor_thrusts(x, u)
        f2 = env.motor_thrusts(phi_g(env, x, Rot, jr.normal(jr.fold_in(k, 8), (3,))), u)
        assert jnp.abs(f1 - f2).max() < 1e-9


def test_swing_twist_shift():
    env = env_of()
    for i in range(20):
        x = random_agent_state(env, jr.PRNGKey(100 + i))
        R = x[env.ROT].reshape(3, 3)
        alpha = jr.uniform(jr.PRNGKey(200 + i), (), maxval=2 * np.pi)
        d = heading_angle(rot_z(alpha) @ R) - heading_angle(R) - alpha
        d = (d + np.pi) % (2 * np.pi) - np.pi
        assert abs(float(d)) < 1e-6


def scene_graph(env, key):
    """A reset graph with non-trivial agent states (tilted, moving) and the true wind."""
    g = env.reset(key)
    xs = jax.vmap(lambda k: random_agent_state(env, k))(jr.split(jr.fold_in(key, 9), env.num_agents))
    xs = xs.at[:, :3].set(g.env_states.agent[:, :3])  # keep spawned positions
    st = g.env_states._replace(agent=xs)
    return env.get_graph(st)


def test_nominal_invariance():
    env = env_of()
    for i in range(5):
        g = scene_graph(env, jr.PRNGKey(300 + i))
        Rot = rot_z(jr.uniform(jr.PRNGKey(400 + i), (), maxval=2 * np.pi))
        trans = jr.normal(jr.PRNGKey(500 + i), (3,))
        g2 = env.transform_graph(g, Rot, trans)
        assert jnp.abs(env.u_ref(g) - env.u_ref(g2)).max() < 1e-8


def make_algo_for(env, seed=0):
    return make_algo(algo="gcbf+", env=env, node_dim=env.node_dim, edge_dim=env.edge_dim, state_dim=env.state_dim,
                     action_dim=env.action_dim, n_agents=env.num_agents, gnn_layers=1, batch_size=256,
                     buffer_size=512, seed=seed)


@pytest.mark.parametrize("canon", ["yaw", "se3"])
def test_network_invariance(canon):
    env = env_of(canon)
    algo = make_algo_for(env)
    for i in range(3):
        g = scene_graph(env, jr.PRNGKey(600 + i))
        Rot = rot_z(jr.uniform(jr.PRNGKey(700 + i), (), maxval=2 * np.pi))
        trans = jr.normal(jr.PRNGKey(800 + i), (3,))
        g2 = env.transform_graph(g, Rot, trans)
        assert jnp.abs(algo.get_cbf(g) - algo.get_cbf(g2)).max() < 1e-8
        assert jnp.abs(algo.act(g) - algo.act(g2)).max() < 1e-8
    if canon == "se3":
        # full SO(3) with gravity (edge-feature block), floor points and wind rotated as well
        q = jr.normal(jr.PRNGKey(900), (4,))
        q = q / jnp.linalg.norm(q)
        w_, x_, y_, z_ = q
        Rot = jnp.array([[1 - 2 * (y_ ** 2 + z_ ** 2), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                         [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ ** 2 + z_ ** 2), 2 * (y_ * z_ - x_ * w_)],
                         [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ ** 2 + y_ ** 2)]])
        env_rot = env_of(canon)
        env_rot.gravity_dir = Rot @ E3
        g = scene_graph(env, jr.PRNGKey(901))
        g2 = env_rot.transform_graph(g, Rot, jnp.zeros(3))
        h1 = algo.cbf.get_cbf(algo.cbf_train_state.params, g)
        h2 = algo.cbf.get_cbf(algo.cbf_train_state.params, g2)
        a1 = algo.actor.get_action(algo.actor_params, g)
        a2 = algo.actor.get_action(algo.actor_params, g2)
        assert jnp.abs(h1 - h2).max() < 1e-8
        assert jnp.abs(a1 - a2).max() < 1e-8


def test_network_not_invariant_without_canon():
    """Sanity check that the test above is not vacuous: arm A (no canonicalisation) is not invariant."""
    env = env_of("none")
    algo = make_algo_for(env)
    g = scene_graph(env, jr.PRNGKey(1000))
    g2 = env.rotate_graph(g, 1.0)
    assert jnp.abs(algo.act(g) - algo.act(g2)).max() > 1e-4


def test_qp_invariance():
    env = env_of("yaw")
    algo = make_algo_for(env)
    for i in range(3):
        g = scene_graph(env, jr.PRNGKey(1100 + i))
        Rot = rot_z(jr.uniform(jr.PRNGKey(1200 + i), (), maxval=2 * np.pi))
        g2 = env.transform_graph(g, Rot, jr.normal(jr.PRNGKey(1300 + i), (3,)))
        u1, _ = algo.get_qp_action(g, cbf_params=algo.cbf_train_state.params)
        u2, _ = algo.get_qp_action(g2, cbf_params=algo.cbf_train_state.params)
        assert jnp.abs(u1 - u2).max() < 1e-5


def test_lidar_rotates_with_scene():
    env = env_of(area=3.0)
    for i in range(3):
        g = env.reset(jr.PRNGKey(1400 + i))
        s = g.env_states
        Rot = rot_z(jr.uniform(jr.PRNGKey(1500 + i), (), maxval=2 * np.pi))
        trans = jr.normal(jr.PRNGKey(1600 + i), (3,)).at[2].set(0.0)
        s2 = env.transform_env_state(s, Rot, trans)
        n = env.num_agents
        hits1 = env.get_graph(s).states[2 * n: 2 * n + n * env.n_rays, :3]
        hits2 = env.get_graph(s2).states[2 * n: 2 * n + n * env.n_rays, :3]
        near = jnp.linalg.norm(hits1 - jnp.repeat(s.agent[:, :3], env.n_rays, axis=0), axis=1) < 10.0
        assert near.sum() > 0, "no LiDAR hits in this scene"
        err = jnp.linalg.norm(hits1 @ Rot.T + trans - hits2, axis=1)
        assert jnp.where(near, err, 0.0).max() < 1e-8


def test_compressed_buffer_roundtrip():
    env = env_of("yaw")
    algo = make_algo_for(env)
    g = jax.vmap(env.reset)(jr.split(jr.PRNGKey(1700), 3))
    from gcbfplus.trainer.data import Rollout
    ro = Rollout(g, None, jnp.zeros((3,)), None, None, None, g)
    ro_c = algo.compress_rollout(jax.device_get(ro))
    g_back = algo.decompress_graphs(ro_c.graph)
    assert jnp.abs(g_back.edges - g.edges).max() < 1e-12
    assert jnp.abs(g_back.states - g.states).max() < 1e-12
    assert jnp.abs(g_back.nodes - g.nodes).max() == 0
    assert (g_back.node_type == g.node_type).all()
