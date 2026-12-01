import argparse
import csv
import json
import os
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

from gcbfplus.algo import make_algo
from gcbfplus.env import make_env

from carrot import carrot_action


def load(model_dir, env_id, n, area, obs, max_step, step=None):
    with open(os.path.join(model_dir, "config.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
    env = make_env(env_id=env_id, num_agents=n, num_obs=obs, area_size=area, max_step=max_step,
                   n_rays=cfg.n_rays)
    algo = make_algo(algo=cfg.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
                     state_dim=env.state_dim, action_dim=env.action_dim, n_agents=env.num_agents,
                     gnn_layers=cfg.gnn_layers, batch_size=cfg.batch_size, buffer_size=cfg.buffer_size,
                     horizon=cfg.horizon, lr_actor=cfg.lr_actor, lr_cbf=cfg.lr_cbf, alpha=cfg.alpha,
                     eps=0.02, inner_epoch=8, loss_action_coef=cfg.loss_action_coef,
                     loss_unsafe_coef=cfg.loss_unsafe_coef, loss_safe_coef=cfg.loss_safe_coef,
                     loss_h_dot_coef=cfg.loss_h_dot_coef, max_grad_norm=2.0, seed=cfg.seed)
    mdir = os.path.join(model_dir, "models")
    steps = sorted(int(s) for s in os.listdir(mdir) if s.isdigit())
    algo.load(mdir, step if step is not None else steps[-1])
    return env, algo


def make_rollout(env, algo, L, max_step):
    N = env.num_agents
    r = float(env.params["drone_radius"])

    def rollout(graph0):
        true_goal = graph0.env_states.goal

        def body(c, t):
            es, coll, reach, first, min_d = c
            graph, action = carrot_action(env, algo, es, true_goal, L)
            g_new = env.step(graph, action)[0]
            pos = g_new.env_states.agent[:, :3]
            coll = coll | env.collision_mask(g_new)
            at_goal = jnp.linalg.norm(pos - true_goal[:, :3], axis=-1) < 2 * r
            first = jnp.where(at_goal & ~reach, t + 1, first)
            reach = reach | at_goal
            dd = jnp.linalg.norm(pos[:, None] - pos[None], axis=-1) + jnp.eye(N) * 1e6
            min_d = jnp.minimum(min_d, jnp.where(jnp.isnan(dd), 1e6, dd).min())
            return (g_new.env_states, coll, reach, first, min_d), at_goal

        c0 = (graph0.env_states, jnp.zeros(N, bool), jnp.zeros(N, bool), jnp.zeros(N, jnp.int32) - 1,
              jnp.array(1e6))
        cT, at_goal = jax.lax.scan(body, c0, jnp.arange(max_step))
        return cT, at_goal[-1]

    return jax.jit(rollout)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, help="folder with config.yaml and models/<step>/")
    p.add_argument("--env", default="LinearDrone")
    p.add_argument("-n", type=int, default=64, help="number of agents")
    p.add_argument("--area", type=float, default=8.0, help="side of the cubic arena")
    p.add_argument("--obs", type=int, default=32, help="number of obstacles")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--max-step", type=int, default=4096, help="steps per episode (the paper uses 4096)")
    p.add_argument("--carrot", type=float, nargs="+", default=[0.0, 1.0],
                   help="carrot lengths L to compare; 0 = plain GCBF+")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    p.add_argument("--out", default="results/episodes.csv")
    a = p.parse_args()

    env, algo = load(a.model_dir, a.env, a.n, a.area, a.obs, a.max_step, a.step)
    keys = jr.split(jr.PRNGKey(a.seed), 1000)[:a.episodes]
    rows = []
    for L in a.carrot:
        rollout = make_rollout(env, algo, L, a.max_step)
        for e, key in enumerate(keys):
            t0 = time.time()
            (_, coll, reach, first, min_d), at_end = jax.device_get(rollout(env.reset(key)))
            coll, reach, first, at_end = map(np.asarray, (coll, reach, first, at_end))
            ok = ~coll
            row = dict(env=a.env, n=a.n, area=a.area, obs=a.obs, carrot=L, episode=e,
                       safe=float(ok.mean()), reach=float(reach.mean()), success=float((ok & reach).mean()),
                       reach_end=float(at_end.mean()), success_end=float((ok & at_end).mean()),
                       mean_steps_to_goal=float(first[reach].mean()) if reach.any() else float("nan"),
                       never_reached=int((~reach).sum()), min_sep=float(min_d),
                       seconds=round(time.time() - t0, 1))
            rows.append(row)
            print(json.dumps(row), flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{a.env}, {a.n} agents, area {a.area}, {a.obs} obstacles, {a.episodes} episodes x {a.max_step} steps")
    print(f"{'carrot L':>9} {'safe %':>7} {'reach %':>8} {'success %':>10} {'never reached':>14} {'steps to goal':>14}")
    for L in a.carrot:
        s = [x for x in rows if x["carrot"] == L]
        m = lambda k: np.nanmean([x[k] for x in s])
        name = "off" if L <= 0 else f"{L:g}"
        print(f"{name:>9} {100 * m('safe'):7.1f} {100 * m('reach'):8.1f} {100 * m('success'):10.1f} "
              f"{m('never_reached'):14.1f} {m('mean_steps_to_goal'):14.0f}")
    print(f"per-episode rows: {a.out}")


if __name__ == "__main__":
    main()
