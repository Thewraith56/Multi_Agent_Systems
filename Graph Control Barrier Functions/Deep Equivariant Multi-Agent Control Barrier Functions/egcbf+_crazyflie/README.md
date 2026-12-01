# GCBF+ vs equivariant GCBF+ on a realistic Crazyflie swarm

Code for a study of **GCBF+** (Zhang, So, Garg, Fan, IEEE T-RO 2025) and **equivariant GCBF+ / EGCBF+**
(Bousias, Lindemann, Pappas, IROS 2025) on a realistic Crazyflie quadrotor swarm simulator, comparing four ways of
handling rotation symmetry under identical code and settings, and two control interfaces.

**Findings (1 seed, ~500 training steps per model):**
* With realistic **thrust + body-rate** control, GCBF+'s CBF-QP teacher becomes inactive and the
  learned policy collapses to the nominal controller.
* With **velocity-reference** control, GCBF+ learns genuine collision avoidance (2-6× fewer inter-drone collisions at
  moderate density) but degrades at high density.
* In a controlled four-way comparison, none of the symmetry variants (yaw augmentation, heading-frame
  canonicalisation, full body-frame canonicalisation) beat plain GCBF+.

## Provenance
This repository is a fork of the official GCBF+ code, **MIT-REALM/gcbfplus** (commit `fb44990`, license in
`LICENSE`): the GCBF+ algorithm, GNN, trainer, replay buffer, graph utilities, environment base class, obstacle/LiDAR
utilities, the official `CrazyFlie` environment (also used for its low-level LQR gains), `test.py` and the pretrained
CrazyFlie model are theirs. The QP solver is **jaxproxqp** (Oswin So). Unrelated official environments
(single/double integrator, Dubins car) and baselines (hand-crafted CBF-QPs) were removed; `linear_drone.py` stays only
because the official CrazyFlie env imports it. Original README: `docs/README_GCBFPLUS_ORIGINAL.md`.

Added in this project: `gcbfplus/env/crazyflie_rm.py` (v2), `gcbfplus/env/crazyflie_rm_ctbr.py` (v1),
`gcbfplus/trainer/checkpoint.py`, changes in `gcbfplus/algo/gcbf_plus.py` (augmentation, memory-saving replay storage,
bounded QP chunking, QP-teacher diagnostics, optional zero-init policy), `gcbfplus/algo/module/policy.py` (zero-init
option), `gcbfplus/trainer/trainer.py` (resume, time limit, local metrics), `train.py` options, `eval_rm.py`,
`tests/`, `kaggle/`.

## Environments
| name | interface | notes |
|---|---|---|
| `CrazyflieRM` (main) | velocity reference in the drone's heading frame + yaw rate, tracked by the official LQR gains fed with heading-frame inputs | 21-d state, rotation-matrix dynamics, drag, wind (+ noisy estimate), floor, sphere obstacles, density-randomised scenes, exact yaw equivariance |
| `CrazyflieRMCTBR` | collective thrust + body rates, rate PI loop, actuator lag, tilt guard | 28-d state; the interface where the QP teacher is inactive |
| `CrazyFlie` | official GCBF+ env | pipeline check |

Symmetry arms (`train.py` flags): `--canon none` (GCBF+), `--canon none --augment` (yaw augmentation),
`--canon yaw` (heading-frame canonicalisation, EGCBF+-style), `--canon se3` (full body frame + gravity input).

## Install
```
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Reproduce
```
python -m pytest tests -q                                   # equivariance / dynamics / buffer unit tests (CPU)
python train.py --env CrazyflieRM --canon yaw --steps 500 --run-tag egcbf_plus_yaw
python train.py --env CrazyflieRMCTBR --canon none --steps 500 --run-tag ctbr_gcbf_plus
python eval_rm.py --path logs/CrazyflieRM/<tag>/seed0_<time> -n 8 32 64 128 256 --epi 16          # with obstacles
python eval_rm.py --path logs/CrazyflieRM/<tag>/seed0_<time> -n 8 32 64 128 256 --epi 16 --no-obs # obstacle-free
python eval_rm.py --path <same> --nominal                     # nominal controller (no learned safety) reference
python test.py --path pretrained/CrazyFlie/gcbf+ --epi 1 -n 8 --area-size 2 --obs 0 --no-video --cpu   # official sanity check
```
Training logs QP-teacher diagnostics every step (`diag/uqp_minus_uref`, `diag/qp_slack`, `diag/Lgh_norm` in
`metrics.jsonl`). `--env-param key=value ...` overrides environment parameters (e.g. `wind_max=0 floor=false
obs_density=0 random_yaw=false`). `--resume <run dir>` continues a run bit-exactly; `--time-limit-hours` stops cleanly.

Kaggle (2 × T4): build a code zip with `python kaggle/make_zip.py`, upload it as a dataset, and run
`kaggle/egcbf_kaggle_AB.ipynb` (GCBF+ vs heading-frame) or `kaggle/egcbf_kaggle_AugC.ipynb` (augmentation vs
SE(3)); each trains two arms in parallel for up to 500 steps / 9.3 h and evaluates them.
