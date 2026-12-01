import argparse
import datetime
import os
import numpy as np
import wandb
import yaml

from gcbfplus.algo import make_algo
from gcbfplus.env import make_env
from gcbfplus.trainer.trainer import Trainer
from gcbfplus.trainer.utils import is_connected


def train(args):
    print(f"> Running train.py {args}")

    # set up environment variables and seed
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if not args.wandb_online or not is_connected():
        os.environ["WANDB_MODE"] = "offline"
    np.random.seed(args.seed)
    if args.debug:
        os.environ["WANDB_MODE"] = "disabled"
        os.environ["JAX_DISABLE_JIT"] = "True"

    # create environments
    extra_params = None
    if args.env in ("CrazyflieRM", "CrazyflieRMCTBR"):
        extra_params = {"canon": args.canon, "wind_max": args.wind_max,
                        **parse_env_params(getattr(args, "env_param", None))}
    env = make_env(
        env_id=args.env,
        num_agents=args.num_agents,
        num_obs=args.obs,
        n_rays=args.n_rays,
        area_size=args.area_size,
        extra_params=extra_params,
    )
    env_test = make_env(
        env_id=args.env,
        num_agents=args.num_agents,
        num_obs=args.obs,
        n_rays=args.n_rays,
        area_size=args.area_size,
        extra_params=extra_params,
    )

    # create low level controller
    algo = make_algo(
        algo=args.algo,
        env=env,
        node_dim=env.node_dim,
        edge_dim=env.edge_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        n_agents=env.num_agents,
        gnn_layers=args.gnn_layers,
        batch_size=256,
        buffer_size=args.buffer_size,
        horizon=args.horizon,
        lr_actor=args.lr_actor,
        lr_cbf=args.lr_cbf,
        alpha=args.alpha,
        eps=0.02,
        inner_epoch=8,
        loss_action_coef=args.loss_action_coef,
        loss_unsafe_coef=args.loss_unsafe_coef,
        loss_safe_coef=args.loss_safe_coef,
        loss_h_dot_coef=args.loss_h_dot_coef,
        max_grad_norm=2.0,
        seed=args.seed,
        augment=args.augment,
        policy_zero_init=getattr(args, "policy_zero_init", False),
    )

    # set up logger
    if args.resume is not None:
        log_dir = args.resume.rstrip("/\\")
        start_time = os.path.basename(log_dir).split("_")[-1]
    else:
        start_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        tag = args.algo if args.run_tag is None else args.run_tag
        log_dir = os.path.join(args.log_dir, args.env, tag, f"seed{args.seed}_{start_time}")
        os.makedirs(log_dir, exist_ok=True)
    run_name = f"{args.algo}_{args.env}_{start_time}" if args.name is None else args.name

    # get training parameters
    train_params = {
        "run_name": run_name,
        "training_steps": args.steps,
        "eval_interval": args.eval_interval,
        "eval_epi": args.eval_epi,
        "save_interval": args.save_interval,
    }

    # create trainer
    trainer = Trainer(
        env=env,
        env_test=env_test,
        algo=algo,
        log_dir=log_dir,
        n_env_train=args.n_env_train,
        n_env_test=args.n_env_test,
        seed=args.seed,
        params=train_params,
        save_log=not args.debug,
        time_limit_hours=args.time_limit_hours,
        resume=args.resume is not None,
    )

    # save config
    wandb.config.update(args)
    wandb.config.update(algo.config)
    if not args.debug and args.resume is None:
        with open(f"{log_dir}/config.yaml", "w") as f:
            yaml.dump(args, f)
            yaml.dump(algo.config, f)

    # start training
    trainer.train()


# official CrazyFlie hyper-parameters (pretrained/CrazyFlie/gcbf+/config.yaml), used as defaults for CrazyflieRM
CRAZYFLIE_DEFAULTS = dict(lr_actor=1e-5, lr_cbf=1e-4, loss_action_coef=3e-5, loss_h_dot_coef=0.01, n_rays=32)
# Interface v2 (velocity references, addendum v2): official CrazyFlie hyper-parameters again. (The interface-C runs
# used loss_action_coef=0.1 and a zero-init policy; both are still available via --loss-action-coef/--policy-zero-init.)
CRAZYFLIE_RM_DEFAULTS = dict(CRAZYFLIE_DEFAULTS)
# Interface v1 (thrust + body rates): settings of the stable v1 runs (imitation weight 0.1 + zero-initialised policy)
CRAZYFLIE_RM_CTBR_DEFAULTS = dict(CRAZYFLIE_DEFAULTS, loss_action_coef=1e-1)


def parse_env_params(items):
    """--env-param key=value ... -> dict with int/float/bool parsing (for the gated env checks)."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = float(v)
    return out


def main():
    parser = argparse.ArgumentParser()

    # custom arguments
    parser.add_argument("-n", "--num-agents", type=int, default=8)
    parser.add_argument("--algo", type=str, default="gcbf+")
    parser.add_argument("--env", type=str, default="SimpleCar")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="default 1000; on --resume overrides the saved value")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--obs", type=int, default=None)
    parser.add_argument("--n-rays", type=int, default=None)
    parser.add_argument("--area-size", type=float, default=None,
                        help="fixed area side; CrazyflieRM: omit for density randomisation (training default)")

    # gcbf / gcbf+ arguments
    parser.add_argument("--gnn-layers", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--lr-actor", type=float, default=None)
    parser.add_argument("--lr-cbf", type=float, default=None)
    parser.add_argument("--loss-action-coef", type=float, default=None)
    parser.add_argument("--loss-unsafe-coef", type=float, default=1.0)
    parser.add_argument("--loss-safe-coef", type=float, default=1.0)
    parser.add_argument("--loss-h-dot-coef", type=float, default=None)
    parser.add_argument("--buffer-size", type=int, default=512)

    # CrazyflieRM / equivariance arguments
    parser.add_argument("--canon", type=str, default="none", choices=["none", "yaw", "se3"])
    parser.add_argument("--augment", action="store_true", default=False, help="random-yaw data augmentation")
    parser.add_argument("--wind-max", type=float, default=None)
    parser.add_argument("--policy-zero-init", type=lambda v: v.lower() in ("1", "true", "yes"), default=None,
                        help="zero-init the policy output layer so pi starts at u_ref (default: on for CrazyflieRM)")
    parser.add_argument("--run-tag", type=str, default=None, help="sub-folder name under logs/<env>/ (default: algo)")
    parser.add_argument("--env-param", type=str, nargs="*", default=None,
                        help="CrazyflieRM overrides, e.g. wind_max=0 wind_sigma=0 random_yaw=false floor=false "
                             "obs_density=0")

    # run management
    parser.add_argument("--time-limit-hours", type=float, default=None, help="save a full checkpoint and stop")
    parser.add_argument("--resume", type=str, default=None, help="log dir of the run to resume")
    parser.add_argument("--wandb-online", action="store_true", default=False)

    # default arguments
    parser.add_argument("--n-env-train", type=int, default=16)
    parser.add_argument("--n-env-test", type=int, default=32)
    parser.add_argument("--log-dir", type=str, default="./logs")
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--eval-epi", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=10)

    args = parser.parse_args()

    # fill unset hyper-parameters: official CrazyFlie values for CrazyflieRM, original defaults otherwise
    generic = dict(lr_actor=3e-5, lr_cbf=3e-5, loss_action_coef=0.0001, loss_h_dot_coef=0.01, n_rays=32)
    defaults = {"CrazyflieRM": CRAZYFLIE_RM_DEFAULTS, "CrazyflieRMCTBR": CRAZYFLIE_RM_CTBR_DEFAULTS,
                "CrazyFlie": CRAZYFLIE_DEFAULTS}.get(args.env, generic)
    if args.policy_zero_init is None:
        args.policy_zero_init = args.env == "CrazyflieRMCTBR"  # official init for v2; zero-init for v1
    steps_override = args.steps
    if args.steps is None:
        args.steps = 1000
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.env not in ("CrazyflieRM", "CrazyflieRMCTBR") and args.resume is None:
        assert args.area_size is not None, "--area-size is required for the original environments"
        assert args.canon == "none" and not args.augment, "--canon/--augment are only implemented for CrazyflieRM"

    if args.resume is not None:
        # restore the original arguments of the run (only run-management flags may change)
        with open(os.path.join(args.resume, "config.yaml")) as f:
            saved = yaml.load(f, Loader=yaml.UnsafeLoader)
        keep = {"resume": args.resume, "time_limit_hours": args.time_limit_hours, "debug": args.debug,
                "wandb_online": args.wandb_online}
        args = saved
        for k, v in keep.items():
            setattr(args, k, v)
        if steps_override is not None:
            args.steps = steps_override

    train(args)


if __name__ == "__main__":
    main()
