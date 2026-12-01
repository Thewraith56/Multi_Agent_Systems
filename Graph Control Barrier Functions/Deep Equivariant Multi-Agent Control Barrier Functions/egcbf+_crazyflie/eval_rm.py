
import argparse
import csv
import os
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

from gcbfplus.algo import make_algo
from gcbfplus.env import make_env
from gcbfplus.env.utils import inside_obstacles


def load_config(path):
    with open(os.path.join(path, "config.yaml")) as f:
        return yaml.load(f, Loader=yaml.UnsafeLoader)


def build(cfg, n_agents, area, max_step, no_obs=False):
    from train import parse_env_params
    extra = {"canon": cfg.canon, "wind_max": getattr(cfg, "wind_max", None),
             **parse_env_params(getattr(cfg, "env_param", None))}
    if no_obs:
        extra["obs_density"] = 0.0  # obstacle-free scenes (paper Fig. 6 setting); all obstacle slots parked far away
    env = make_env(getattr(cfg, "env", "CrazyflieRM"), num_agents=n_agents, area_size=area, max_step=max_step, n_rays=cfg.n_rays,
                   extra_params=extra)
    algo = make_algo(
        algo=cfg.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim, state_dim=env.state_dim,
        action_dim=env.action_dim, n_agents=env.num_agents, gnn_layers=cfg.gnn_layers, batch_size=256,
        buffer_size=cfg.buffer_size, horizon=cfg.horizon, lr_actor=cfg.lr_actor, lr_cbf=cfg.lr_cbf,
        alpha=cfg.alpha, eps=0.02, inner_epoch=8, loss_action_coef=cfg.loss_action_coef,
        loss_unsafe_coef=cfg.loss_unsafe_coef, loss_safe_coef=cfg.loss_safe_coef,
        loss_h_dot_coef=cfg.loss_h_dot_coef, max_grad_norm=2.0, seed=cfg.seed,
        policy_zero_init=getattr(cfg, "policy_zero_init", False))
    return env, algo


def make_episode_fn(env, algo, alpha, use_nominal=False):
    def episode(key, actor_params, cbf_params):
        graph0 = env.reset(key)

        def body(carry, _):
            graph, ever_col, ever_fin = carry
            action = env.u_ref(graph) if use_nominal else algo.act(graph, actor_params)
            h = algo.get_cbf(graph, cbf_params).squeeze(-1)
            next_graph, _, _, _, _ = env.step(graph, action)
            h_next = algo.get_cbf(next_graph, cbf_params).squeeze(-1)
            viol = ((h_next - h) / env.dt + alpha * h) < 0
            col = env.collision_mask(next_graph)
            fin = env.finish_mask(next_graph)
            # collision type breakdown (same thresholds as env.collision_mask)
            r = env.params["drone_radius"]
            pos = next_graph.env_states.agent[:, :3]
            c_agent = (env._agent_dist(next_graph) < 2 * r).any(axis=1)
            c_obs = inside_obstacles(pos, next_graph.env_states.obstacle, r)
            c_floor = (pos[:, 2] < r) & env.params["floor"]
            tilt = jnp.arccos(jnp.clip(next_graph.env_states.agent[:, 14], -1.0, 1.0))  # angle(b3, e3)
            return (next_graph, ever_col | col, ever_fin | fin), (col, viol, c_agent, c_obs, c_floor, tilt.max())

        init = (graph0, env.collision_mask(graph0), env.finish_mask(graph0))
        (graph_T, ever_col, ever_fin), (T_col, T_viol, T_ca, T_co, T_cf, T_tilt) = jax.lax.scan(
            body, init, None, length=env.max_episode_steps)
        # first collision step per agent (step index k means time (k+1) dt)
        any_col = T_col.any(axis=0)
        first_idx = jnp.argmax(T_col, axis=0)
        first_t = jnp.where(any_col, (first_idx + 1) * env.dt, jnp.nan)
        first_t = jnp.where(env.collision_mask(graph0), 0.0, first_t)
        safe = 1.0 - ever_col.astype(jnp.float32)
        fin = ever_fin.astype(jnp.float32)
        reach_end = env.finish_mask(graph_T).astype(jnp.float32)
        return {
            "safe": safe.mean(),
            "finish": fin.mean(),
            "success": (safe * fin).mean(),
            "reach_end": reach_end.mean(),
            "col_frac": ever_col.mean(),
            "first_col": jnp.nanmean(first_t),
            "cbf_viol": T_viol.mean(),
            # fraction of agents that ever hit another agent / an obstacle / the floor
            "col_agent": T_ca.any(axis=0).mean(),
            "col_obs": T_co.any(axis=0).mean(),
            "col_floor": T_cf.any(axis=0).mean(),
            "max_tilt_deg": jnp.degrees(T_tilt.max()),
        }

    return jax.jit(episode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=str, required=True)
    p.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    p.add_argument("-n", "--num-agents", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512, 1024])
    p.add_argument("--area-size", type=float, default=4.0)
    p.add_argument("--epi", type=int, default=32)
    p.add_argument("--max-step", type=int, default=512)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--nominal", action="store_true", help="evaluate the nominal (Lee) controller instead")
    p.add_argument("--no-obs", action="store_true", help="obstacle-free test scenes (GCBF+ paper Fig. 6 setting)")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        jax.config.update("jax_platform_name", "cpu")

    cfg = load_config(args.path)
    model_dir = os.path.join(args.path, "models")
    step = args.step if args.step is not None else max(int(d) for d in os.listdir(model_dir) if d.isdigit())
    tag = ("_nominal" if args.nominal else "") + ("_noobs" if args.no_obs else "")
    out = args.out or os.path.join(args.path, f"eval_step{step}{tag}.csv")
    train_rho_max = 8.0

    rows = []
    for n in args.num_agents:
        env, algo = build(cfg, n, args.area_size, args.max_step, no_obs=args.no_obs)
        algo.load(model_dir, step)
        fn = make_episode_fn(env, algo, cfg.alpha, use_nominal=args.nominal)
        keys = jr.split(jr.PRNGKey(args.seed), args.epi)
        t0 = time.time()
        res = []
        for i in range(args.epi):
            r = fn(keys[i], algo.actor_params, algo.cbf_train_state.params)
            res.append({k: float(v) for k, v in r.items()})
        dt = time.time() - t0
        rho = n / args.area_size ** 3
        row = {"N": n, "area": args.area_size, "density": rho, "ood": int(rho > train_rho_max), "episodes": args.epi,
               "step": step, "seconds": round(dt, 1),
               "obstacles_present": int(env.params["obs_density"] > 0),
               "env_overrides": " ".join(getattr(cfg, "env_param", None) or [])}
        for k in res[0]:
            vals = np.array([r[k] for r in res])
            row[f"{k}_mean"] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
            row[f"{k}_std"] = float(np.nanstd(vals)) if not np.all(np.isnan(vals)) else float("nan")
        rows.append(row)
        print(f"N={n:5d} rho={rho:6.3f} safe={row['safe_mean']:.3f} finish={row['finish_mean']:.3f} "
              f"success={row['success_mean']:.3f} reach_end={row['reach_end_mean']:.3f} "
              f"cbf_viol={row['cbf_viol_mean']:.4f} | hit agent/obs/floor="
              f"{row['col_agent_mean']:.3f}/{row['col_obs_mean']:.3f}/{row['col_floor_mean']:.3f} ({dt:.0f}s)",
              flush=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"> saved {out}")


if __name__ == "__main__":
    main()
