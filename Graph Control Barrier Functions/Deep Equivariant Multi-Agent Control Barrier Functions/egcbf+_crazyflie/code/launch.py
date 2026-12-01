"""Kaggle launcher for the 4-arm pilot (handoff 14.9).

Modes
  timing  : 10-step runs, first one arm alone, then all 4 arms concurrently (2 per T4); prints s/step, GPU/host memory
            and projected wall-clock for 1000 steps. Run this FIRST and look at the numbers before training.
  train   : start the 4 runs (seed 0) with a time limit; they save a full checkpoint and stop cleanly before it.
  resume  : resume the 4 runs from a previous session's logs (attached as a Kaggle dataset) and finish them.
  eval    : evaluate the final checkpoints of the 4 runs (N = 8 ... 1024 at l = 4).

Everything is written under /kaggle/working (kept as the notebook's output).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ARMS = {  # name: extra train.py flags
    "gcbf_plus": ["--canon", "none"],
    "gcbf_plus_aug": ["--canon", "none", "--augment"],
    "egcbf_plus_yaw": ["--canon", "yaw"],
    "egcbf_plus_se3": ["--canon", "se3"],
}
GPU_OF = {"gcbf_plus": "0", "gcbf_plus_aug": "1", "egcbf_plus_yaw": "0", "egcbf_plus_se3": "1"}

WORK = "/kaggle/working"
CODE = os.path.join(WORK, "gcbfplus")


def env_for(arm, n_procs_per_gpu, gpu=None):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = GPU_OF[arm] if gpu is None else gpu
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{0.9 / n_procs_per_gpu:.2f}"
    env["WANDB_MODE"] = "offline"
    env["PYTHONPATH"] = CODE
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch(arm, extra, log_root, n_per_gpu, logfile, gpu=None):
    cmd = [sys.executable, "train.py", "--env", "CrazyflieRM", "--seed", "0", "--run-tag", arm,
           "--log-dir", log_root] + ARMS[arm] + extra
    f = open(logfile, "w")
    print(">", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=CODE, env=env_for(arm, n_per_gpu, gpu), stdout=f, stderr=subprocess.STDOUT)


def run_eval(arm_dirs, ns, epi, max_step, gpus, nominal_dir=None, extra=(), tag=""):
    procs = {}
    for (arm, d), gpu in zip(arm_dirs.items(), gpus):
        cmd = [sys.executable, "eval_rm.py", "--path", d, "--epi", str(epi), "--max-step", str(max_step),
               "-n"] + [str(n) for n in ns] + list(extra)
        f = open(os.path.join(WORK, f"eval_{arm}{tag}.log"), "w")
        print(">", " ".join(cmd), flush=True)
        procs[arm] = subprocess.Popen(cmd, cwd=CODE, env=env_for(arm, 2, gpu), stdout=f, stderr=subprocess.STDOUT)
    if nominal_dir is not None:  # reference: the nominal (Lee) controller alone, no learned safety
        cmd = [sys.executable, "eval_rm.py", "--path", nominal_dir, "--nominal", "--epi", str(epi), "--max-step",
               str(max_step), "-n"] + [str(n) for n in ns] + list(extra)
        f = open(os.path.join(WORK, f"eval_nominal{tag}.log"), "w")
        procs["nominal"] = subprocess.Popen(cmd, cwd=CODE, env=env_for("gcbf_plus", 2, gpus[0]), stdout=f,
                                            stderr=subprocess.STDOUT)
    return procs


def resources():
    out = {}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
        out["gpu"] = q.replace("\n", " | ")
    except Exception:
        pass
    try:
        import psutil
        out["host_ram_used_gb"] = round(psutil.virtual_memory().used / 1e9, 1)
    except Exception:
        pass
    return out


def wait_all(procs, poll=60, max_hours=None):
    t0 = time.time()
    peak = {}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(poll)
        r = resources()
        peak["host_ram_used_gb"] = max(peak.get("host_ram_used_gb", 0), r.get("host_ram_used_gb", 0))
        status = {a: ("running" if p.poll() is None else f"exit {p.returncode}") for a, p in procs.items()}
        print(f"[{(time.time() - t0) / 60:6.1f} min] {status} {r}", flush=True)
        if max_hours is not None and time.time() - t0 > max_hours * 3600:
            for p in procs.values():
                p.terminate()
    return peak


def step_times(log_dir):
    """Seconds per training step from metrics.jsonl (update records), excluding the compile-heavy first step."""
    recs = [json.loads(l) for l in open(os.path.join(log_dir, "metrics.jsonl"))]
    upd = [r for r in recs if "loss/total" in r]
    if len(upd) < 3:
        return None
    return (upd[-1]["time"] - upd[1]["time"]) / (len(upd) - 2), upd[0]["time"]


def run_dirs(log_root):
    return {arm: sorted(glob.glob(os.path.join(log_root, "CrazyflieRM", arm, "seed0_*")))[-1:]
            for arm in ARMS}


def mode_timing(steps):
    root = os.path.join(WORK, "timing")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    extra = ["--steps", str(steps), "--save-interval", "1000"]
    print("=== A: one arm alone on GPU 0 ===", flush=True)
    p = {"egcbf_plus_se3": launch("egcbf_plus_se3", extra, os.path.join(root, "alone"), 1,
                                  os.path.join(root, "alone.log"))}
    peak_a = wait_all(p, poll=20)
    print("=== B: 4 arms concurrently (2 per T4) ===", flush=True)
    procs = {a: launch(a, extra, os.path.join(root, "concurrent"), 2, os.path.join(root, f"{a}.log")) for a in ARMS}
    peak_b = wait_all(procs, poll=20)
    print("\n=== RESULTS ===")
    d = run_dirs(os.path.join(root, "alone"))["egcbf_plus_se3"]
    if d:
        st = step_times(d[0])
        if st:
            print(f"alone : {st[0]:7.1f} s/step (first step incl. compile {st[1]:.0f} s) -> 1000 steps = "
                  f"{st[0] * 1000 / 3600:.1f} h; peak host RAM {peak_a.get('host_ram_used_gb')} GB")
    worst = 0
    for arm, d in run_dirs(os.path.join(root, "concurrent")).items():
        st = step_times(d[0]) if d else None
        if st:
            worst = max(worst, st[0])
            print(f"{arm:16s}: {st[0]:7.1f} s/step concurrent -> 1000 steps = {st[0] * 1000 / 3600:.1f} h")
        else:
            print(f"{arm:16s}: no timing (check {os.path.join(root, arm + '.log')})")
    print(f"peak host RAM (4 runs) {peak_b.get('host_ram_used_gb')} GB")
    if worst:
        total = worst * 1001 / 3600
        print(f"projected wall clock for all 4 runs (concurrent): {total:.1f} h "
              f"(+ eval); Kaggle sessions of 11.5 h needed: {int(total // 11.3) + 1}")
    print("NOTE: buffers fill up over the first ~32 steps, so later steps may be somewhat slower than this estimate.")


def mode_train(hours, steps):
    root = os.path.join(WORK, "logs")
    # eval (logging only, 32 episodes) every 10 steps instead of every step: does not change training
    extra = ["--steps", str(steps), "--time-limit-hours", str(hours), "--eval-interval", "10", "--save-interval", "10"]
    procs = {a: launch(a, extra, root, 2, os.path.join(WORK, f"train_{a}.log")) for a in ARMS}
    wait_all(procs, max_hours=hours + 0.25)


def mode_resume(prev, hours):
    root = os.path.join(WORK, "logs")
    if not os.path.exists(root):
        shutil.copytree(prev, root)  # previous session's /kaggle/working/logs, attached as a dataset (read-only)
    procs = {}
    for arm, d in run_dirs(root).items():
        if not d:
            print(f"no run dir for {arm}")
            continue
        cmd_extra = ["--resume", d[0], "--time-limit-hours", str(hours)]
        cmd = [sys.executable, "train.py"] + cmd_extra
        print(">", " ".join(cmd), flush=True)
        f = open(os.path.join(WORK, f"resume_{arm}.log"), "w")
        procs[arm] = subprocess.Popen(cmd, cwd=CODE, env=env_for(arm, 2), stdout=f, stderr=subprocess.STDOUT)
    wait_all(procs, max_hours=hours + 0.25)


def mode_eval(epi, ns):
    root = os.path.join(WORK, "logs")
    procs = {}
    for arm, d in run_dirs(root).items():
        if not d:
            continue
        cmd = [sys.executable, "eval_rm.py", "--path", d[0], "--epi", str(epi), "-n"] + [str(n) for n in ns]
        f = open(os.path.join(WORK, f"eval_{arm}.log"), "w")
        procs[arm] = subprocess.Popen(cmd, cwd=CODE, env=env_for(arm, 2), stdout=f, stderr=subprocess.STDOUT)
    wait_all(procs)
    for f in sorted(glob.glob(os.path.join(root, "CrazyflieRM", "*", "seed0_*", "eval_*.csv"))):
        print("==", f)
        print(open(f).read())




def mode_pilot(hours, steps, ns, epi, arms=("gcbf_plus", "egcbf_plus_yaw"), eval_hours=2.0):
    """One-night pilot: 2 arms, arm i alone on GPU i, stop at `steps` or `hours`, then plot learning curves and
    evaluate (with obstacles, then obstacle-free) together with the nominal controller as a no-safety reference."""
    arms = list(arms)
    assert len(arms) == 2 and all(a in ARMS for a in arms), f"need 2 arms out of {list(ARMS)}"
    gpus = {a: str(i) for i, a in enumerate(arms)}
    root = os.path.join(WORK, "logs")
    extra = ["--steps", str(steps), "--time-limit-hours", str(hours), "--eval-interval", "10", "--save-interval", "10"]
    procs = {a: launch(a, extra, root, 1, os.path.join(WORK, f"train_{a}.log"), gpu=g) for a, g in gpus.items()}
    wait_all(procs, max_hours=hours + 0.25)
    dirs = {a: d[0] for a, d in run_dirs(root).items() if d and a in gpus}
    report = lambda: subprocess.run([sys.executable, os.path.join(CODE, "kaggle", "report.py"), "--root", root,
                                     "--out", WORK], cwd=CODE, env=env_for("gcbf_plus", 1))
    report()
    # hard caps so the session ends (and saves output) before Kaggle's 12 h
    for extra_eval, tag in [([], ""), (["--no-obs"], "_noobs")]:
        procs = run_eval(dirs, ns, epi, 512, [gpus[a] for a in dirs], nominal_dir=list(dirs.values())[0],
                         extra=extra_eval, tag=tag)
        wait_all(procs, max_hours=eval_hours / 2)
        report()


def mode_evalprev(prev, ns, epi):
    """Eval-only session on a previous run's output (attached as notebook input): copy logs (without the large
    checkpoint.pkl / wandb files), then evaluate the trained models and the nominal controller WITHOUT obstacles
    (GCBF+ paper Fig. 6 setting) and WITH obstacles (re-run, now with the collision-type breakdown)."""
    root = os.path.join(WORK, "logs")
    if prev is None or not os.path.exists(prev):
        hits = glob.glob("/kaggle/input/**/logs/CrazyflieRM", recursive=True)
        assert hits, "attach the previous run's output (Add Input -> Your Work -> the notebook) first"
        prev = os.path.dirname(hits[0])
    print("previous logs:", prev, flush=True)
    if not os.path.exists(root):
        shutil.copytree(prev, root, ignore=shutil.ignore_patterns("checkpoint.pkl", "wandb", "*.tmp"))
    dirs = {a: d[0] for a, d in run_dirs(root).items() if d}
    dirs = dict(list(dirs.items())[:2])  # at most one arm per GPU
    print("runs:", dirs, flush=True)
    for extra, tag in [(["--no-obs"], "_noobs"), ([], "")]:
        procs = run_eval(dirs, ns, epi, 512, [str(i) for i in range(len(dirs))], nominal_dir=list(dirs.values())[0],
                         extra=extra, tag=tag)
        wait_all(procs, max_hours=4.5)
        subprocess.run([sys.executable, os.path.join(CODE, "kaggle", "report.py"), "--root", root, "--out", WORK],
                       cwd=CODE, env=env_for("gcbf_plus", 1))


GATE2_ENV = ["wind_max=0", "wind_sigma=0", "random_yaw=false", "floor=false", "obs_density=0"]


def mode_gates(steps1, steps2):
    """Addendum v2 gate (~1.5 h): run in parallel
       GPU0: gate 1 = official CrazyFlie env + official GCBF+ (pipeline check),
       GPU1: gate 2 = CrazyflieRM arm A in the simplified env (no wind / yaw / obstacles / floor),
    then compare each against its nominal controller and print the QP diagnostics."""
    root = os.path.join(WORK, "gates")
    common = ["--eval-interval", "10", "--save-interval", "10", "--seed", "0"]
    cmd1 = [sys.executable, "train.py", "--env", "CrazyFlie", "--area-size", "2", "--obs", "0", "--steps", str(steps1),
            "--run-tag", "gate1_official", "--log-dir", root] + common
    cmd2 = [sys.executable, "train.py", "--env", "CrazyflieRM", "--canon", "none", "--steps", str(steps2),
            "--run-tag", "gate2_rm_simple", "--log-dir", root, "--env-param"] + GATE2_ENV + common
    procs = {}
    for name, cmd, gpu in [("gate1", cmd1, "0"), ("gate2", cmd2, "1")]:
        print(">", " ".join(cmd), flush=True)
        procs[name] = subprocess.Popen(cmd, cwd=CODE, env=env_for("gcbf_plus", 1, gpu),
                                       stdout=open(os.path.join(WORK, f"{name}_train.log"), "w"), stderr=subprocess.STDOUT)
    wait_all(procs, max_hours=3.0)

    d1 = sorted(glob.glob(os.path.join(root, "CrazyFlie", "gate1_official", "seed0_*")))[-1:]
    d2 = sorted(glob.glob(os.path.join(root, "CrazyflieRM", "gate2_rm_simple", "seed0_*")))[-1:]
    evals = {}
    if d1:  # official test.py: learned vs nominal (--u-ref), at the training density and a denser one
        for n, area in [(8, 2), (32, 2)]:
            for tag, extra in [("learned", []), ("nominal", ["--u-ref", "--env", "CrazyFlie"])]:
                key = f"gate1_{tag}_N{n}"
                cmd = [sys.executable, "test.py", "--path", d1[0], "--epi", "16", "-n", str(n), "--area-size", str(area),
                       "--obs", "0", "--no-video"] + extra
                evals[key] = subprocess.Popen(cmd, cwd=CODE, env=env_for("gcbf_plus", 2, "0"),
                                              stdout=open(os.path.join(WORK, f"{key}.log"), "w"),
                                              stderr=subprocess.STDOUT)
    if d2:
        for tag, extra in [("learned", []), ("nominal", ["--nominal"])]:
            key = f"gate2_{tag}"
            cmd = [sys.executable, "eval_rm.py", "--path", d2[0], "--epi", "16", "--max-step", "256", "--area-size", "2",
                   "-n", "8", "32"] + extra
            evals[key] = subprocess.Popen(cmd, cwd=CODE, env=env_for("gcbf_plus", 2, "1"),
                                          stdout=open(os.path.join(WORK, f"{key}.log"), "w"), stderr=subprocess.STDOUT)
    wait_all(evals, max_hours=1.5)

    print("\n=== GATE RESULTS ===", flush=True)
    for k in sorted(evals):
        lines = [l.strip() for l in open(os.path.join(WORK, f"{k}.log")) if "safe" in l and ("rate" in l or "N=" in l)]
        print(f"{k}:", *lines[-2:], sep="\n  ")
    for name, d in [("gate1", d1), ("gate2", d2)]:
        if not d:
            print(name, "no run dir")
            continue
        recs = [json.loads(l) for l in open(os.path.join(d[0], "metrics.jsonl"))]
        upd = [r for r in recs if "diag/Lgh_norm" in r]
        if upd:
            last = upd[-10:]
            avg = lambda k: sum(r[k] for r in last) / len(last)
            print(f"{name} diagnostics (mean of last {len(last)} steps): |u_QP-u_ref|={avg('diag/uqp_minus_uref'):.4f} "
                  f"(not-safe {avg('diag/uqp_minus_uref_not_safe'):.4f}), slack={avg('diag/qp_slack'):.4f}, "
                  f"|Lg h|={avg('diag/Lgh_norm'):.3f}, CBF acc safe/unsafe={avg('acc/safe'):.3f}/{avg('acc/unsafe'):.3f}")
    subprocess.run([sys.executable, os.path.join(CODE, "kaggle", "report.py"), "--root", root, "--out", WORK],
                   cwd=CODE, env=env_for("gcbf_plus", 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "train", "resume", "eval", "pilot", "evalprev", "gates"])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--hours", type=float, default=11.0, help="per-session time limit for train/resume")
    ap.add_argument("--prev", type=str, default=None, help="resume: path of the previous session's logs folder")
    ap.add_argument("--epi", type=int, default=32)
    ap.add_argument("-n", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512, 1024])
    ap.add_argument("--epi-pilot", type=int, default=16)
    ap.add_argument("--arms", type=str, default="gcbf_plus,egcbf_plus_yaw",
                    help="pilot: two of gcbf_plus, gcbf_plus_aug, egcbf_plus_yaw, egcbf_plus_se3 (GPU0, GPU1)")
    a = ap.parse_args()
    a.n_given = "-n" in sys.argv
    if a.mode == "timing":
        mode_timing(a.steps or 10)
    elif a.mode == "train":
        mode_train(a.hours, a.steps or 1000)
    elif a.mode == "pilot":
        mode_pilot(a.hours, a.steps or 500, a.n if a.n_given else [8, 32, 64, 128, 256], a.epi_pilot,
                   arms=a.arms.split(","))
    elif a.mode == "gates":
        mode_gates(a.steps or 50, 2 * (a.steps or 50))
    elif a.mode == "evalprev":
        mode_evalprev(a.prev, a.n if a.n_given else [8, 32, 64, 128, 256], a.epi_pilot)
    elif a.mode == "resume":
        mode_resume(a.prev, a.hours)
    else:
        mode_eval(a.epi, a.n)
