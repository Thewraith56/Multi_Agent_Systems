"""Learning curves + result tables for the runs under --root (PNG, CSV, Markdown in --out)."""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"gcbf_plus": "GCBF+", "gcbf_plus_aug": "GCBF+ (yaw aug.)", "egcbf_plus_yaw": "EGCBF+ (yaw canon.)",
         "egcbf_plus_se3": "EGCBF+ (SE(3) canon.)"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

runs = {}
for d in sorted(glob.glob(os.path.join(a.root, "CrazyflieRM", "*", "seed0_*"))):
    arm = d.replace("\\", "/").split("/")[-2]
    m = os.path.join(d, "metrics.jsonl")
    if os.path.exists(m):
        runs[arm] = (d, [json.loads(l) for l in open(m)])

# ---- learning curves
panels = [("eval/finish", "goal reached (fraction of agents)"), ("eval/unsafe_frac", "episodes with a collision"),
          ("eval/cost", "colliding agent-steps / episode"), ("acc/safe", "CBF acc. on safe states"),
          ("acc/unsafe", "CBF acc. on unsafe states"), ("acc/h_dot", "CBF-condition satisfaction")]
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
for ax, (k, title) in zip(axs.flat, panels):
    for arm, (_, recs) in runs.items():
        pts = [(r["step"], r[k]) for r in recs if k in r]
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, label=NAMES.get(arm, arm), lw=1.5)
    ax.set_title(title)
    ax.set_xlabel("training step")
    ax.grid(alpha=0.3)
axs.flat[0].legend()
fig.suptitle("Training curves (N = 8, density-randomised test scenes, 1 seed)")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "learning_curves.png"), dpi=130)
print("saved", os.path.join(a.out, "learning_curves.png"))

# ---- evaluation tables
rows = []
for arm, (d, recs) in runs.items():
    for f in glob.glob(os.path.join(d, "eval_*.csv")):
        df = pd.read_csv(f)
        df.insert(0, "method", "Nominal (no safety)" if "nominal" in f else NAMES.get(arm, arm))
        if "obstacles_present" in df.columns:  # written by eval_rm (reflects --no-obs and env overrides)
            df.insert(1, "obstacles", df["obstacles_present"].map({0: "no", 1: "yes"}))
        else:
            df.insert(1, "obstacles", "no" if "noobs" in os.path.basename(f) else "yes")
        rows.append(df)
if rows:
    df = pd.concat(rows).drop_duplicates(subset=["method", "obstacles", "N"], keep="last")
    df.to_csv(os.path.join(a.out, "results.csv"), index=False)
    pct = lambda r, k: f"{100 * r[k]:.1f}" if k in r and pd.notna(r[k]) else "-"
    lines = []
    for obs in ["no", "yes"]:
        sub = df[df["obstacles"] == obs]
        if len(sub) == 0:
            continue
        areas = ", ".join(f"{x:g}" for x in sorted(sub["area"].unique()))
        lines += [f"\n### {'Obstacle-free' if obs == 'no' else 'With obstacles (density 0.625 /m^3)'}"
                  f" — box side l = {areas} m, ± = std over episodes\n",
                  "| method | N | density | trained steps | safe % | reach % | success % | reach-at-end % | "
                  "hit agent % | hit obstacle % | hit floor % | CBF viol. % |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in sub.sort_values(["N", "method"]).iterrows():
            lines.append(f"| {r['method']} | {r['N']} | {r['density']:.3g} | {r['step'] if 'Nominal' not in r['method'] else '-'} "
                         f"| {100 * r['safe_mean']:.1f} ± {100 * r['safe_std']:.1f} | {100 * r['finish_mean']:.1f} "
                         f"| {100 * r['success_mean']:.1f} ± {100 * r['success_std']:.1f} | {100 * r['reach_end_mean']:.1f} "
                         f"| {pct(r, 'col_agent_mean')} | {pct(r, 'col_obs_mean')} | {pct(r, 'col_floor_mean')} "
                         f"| {100 * r['cbf_viol_mean']:.1f} |")
    md = "\n".join(lines)
    open(os.path.join(a.out, "results.md"), "w", encoding="utf-8").write(md + "\n")
    print(md)
