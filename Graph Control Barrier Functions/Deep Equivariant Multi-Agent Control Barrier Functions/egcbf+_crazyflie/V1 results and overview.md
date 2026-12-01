# Equivariant GCBF+ for realistic Crazyflie swarms and V1 Results



## 1. Goal and research question

**Goal.** Build a distributed, learned multi-agent safety controller for a *realistic* Crazyflie quadrotor swarm with
obstacles, derived from

* **GCBF+** — Zhang, So, Garg, Fan, *"GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe
  Multi-Agent Control"*, IEEE T-RO vol. 41, 2025 — a graph-neural control barrier function (CBF) $h$ and a graph-neural
  policy $\pi$, trained centrally and executed decentrally;
* **EGCBF** — Bousias, Lindemann, Pappas, *"Deep Equivariant Multi-Agent Control Barrier Functions"*, IROS 2025 —
  making GCBF+'s networks symmetry-equivariant by *group canonicalisation* (expressing each agent's inputs in its own
  frame),

**Research question.** Does exact symmetry handling (canonicalisation) give a real safety/liveness benefit over plain
GCBF+, and is any benefit due to equivariance itself rather than to seeing more orientations (data augmentation)?

**The four planned arms** (identical except for symmetry handling):

| Arm | Name | Symmetry handling |
|---|---|---|
| A | GCBF+ | none (world-frame features) |
| A-aug | GCBF+ + yaw augmentation | each training minibatch scene randomly rotated about the vertical axis |
| B | EGCBF+-$\bar G$ ("yaw") | every edge feature expressed in the receiving agent's swing–twist heading frame (exact yaw + translation equivariance) |
| C | EGCBF+-SE(3) | every edge feature expressed in the receiving agent's full body frame, with gravity as an explicit input |




**Main critiques of EGCBF identified before the project (and what we did about them):**

| # | Critique | Action in this project |
|---|---|---|
| 1 | Group action on the quadrotor state/inputs inconsistent with the dynamics as written | Group actions defined consistently for our interface; checked numerically by unit tests | |
| 2 | A global continuous yaw does not exist; Euler yaw fails at vertical | Swing–twist yaw + tilt guard (arm B); full-pose frame + gravity input (arm C) |
| 3 | Nominal controller (LQR at one heading) is not equivariant | Equivariant nominal controller (Lee geometric controller in v1; heading-frame P-controller in v2) |
| 4 | Wind breaks yaw symmetry | Wind estimate fed as an equivariant input; wind randomised |



---

## Results v1 (collective thrust + angular rates)

Training was stable , but the learned controllers behaved **like the nominal controller**.

With obstacles (4 m box, 16 episodes; ± = std over episodes):

| N | Nominal safe | GCBF+ safe | EGCBF+ yaw safe | GCBF+ reach | EGCBF+ reach | EGCBF+ reach-at-end |
|---|---|---|---|---|---|---|
| 8 | 82.0 ± 8.8 | 81.2 ± 10.8 | 78.9 ± 14.5 | 100 | 100 | 99.2 |
| 32 | 76.0 ± 8.1 | 75.2 ± 11.2 | 75.8 ± 7.9 | 100 | 99.4 | 98.2 |
| 64 | 68.8 ± 7.1 | 70.0 ± 7.1 | 68.9 ± 5.9 | 100 | 98.4 | 96.3 |
| 128 | 56.6 ± 5.3 | 58.8 ± 5.0 | 58.0 ± 3.8 | 99.9 | 98.5 | 96.0 |
| 256 | 43.3 ± 4.8 | 43.0 ± 5.9 | 40.8 ± 3.5 | 99.8 | 97.1 | 92.2 |



| N | Nominal | GCBF+ | EGCBF+ yaw | GCBF+ paper (read off Fig. 6, approx.) |
|---|---|---|---|---|
| 8 | 100.0 | 100.0 | 96.9 | ~100 |
| 32 | 93.2 | 94.1 | 91.0 | ~100 |
| 64 | 84.4 | 85.9 | 82.9 | ~100 |
| 128 | 73.7 | 73.2 | 72.1 | ~100 |
| 256 | 54.3 | 54.5 | 54.4 | ~97 |





**V1 : inference** With thrust/body-rate inputs and actuator lag, the one-step CBF
   condition cannot see the effect of a command  the QP teacher equals the nominal controller and
   the learned policy collapses to nominal . Switching to velocity references (as the official code does) restores
   a working teacher (v2 diagnostics) and genuine collision avoidance (v2 arm A). GCBF+ as published implicitly relies
   on a low-relative-degree action interface.

