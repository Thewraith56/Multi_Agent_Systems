# Carrot-goal guidance for GCBF+
Each drone follows a nearby moving waypoint (a "carrot") toward its goal instead of the distant goal itself. On a LinearDrone model when we trained with the authors' code, this raised success from 61.7% to 98.4% in small-scale tests, with no retraining and no change to the networks.

## The problem

In large arenas, GCBF+ LinearDrone agents whose goal starts far away never arrive. They don't collide and they aren't blocked; the learned policy steers them away from their goal.

| LinearDrone, 256 agents, area 8 (paper Fig. 7 setting) | Safety | Reach | Success |
| --- | --- | --- | --- |
| Paper (read off the plot) | ~100% | ~100% | ~99% |
| Authors' released model, 32 obstacles, 16 episodes | 99.6% | 66.3% | 65.9% |
| Our model (trained with the authors' code, step 700), 0 / 32 / 128 obstacles, 16 episodes each | 99.8 to 100% | 59.8 to 60.8% | 59.8 to 60.6% |



Every step, agent i at position p_i with real goal g_i is shown a carrot c_i instead of g_i:

```
c_i = p_i + min(1, L / |g_i - p_i|) * (g_i - p_i)          (L = 1)
u_i = 2 * pi(G_i(x, c)) + u_ref(x_i, c_i)                    (was: G_i(x, g), u_ref(x_i, g_i))
```

The carrot is fed to both places where GCBF+ reads the goal: the agent-to-goal edge of the graph, and the nominal controller. It keeps every goal edge inside the range the network was trained on, and it keeps the braking term at full strength. Reaching and collisions are still scored against the real goal. Carrot following is an old guidance idea; what is new here is the diagnosis of why GCBF+ needs it.

## Results

Our LinearDrone model (step 700 of 1000, trained on a Kaggle T4 with the authors' code), 64 agents, area 8, 32 obstacles, 4 episodes of 4096 steps. Both rows use the same 4 episodes. 64 agents in area 8 gives the same far goals as the 256-agent paper setting at a size a CPU can run.

| Method | Safety | Reach | Success | Agents never reaching (of 64) | Closest approach |
| --- | --- | --- | --- | --- | --- |
| GCBF+ | 100% | 61.7% | 61.7% | 24.5 | 0.249 |
| GCBF+ with carrot (L = 1) | 98.4% | 100% | 98.4% | 0 | 0.140 |

Success improved in all 4 episodes (baseline per episode: 54.7%, 59.4%, 59.4%, 73.4%). The cost is safety: in one episode 4 of 64 agents collided, where the baseline had none. A likely reason is that LinearDrone's learned barrier function also reads the goal edge, so moving the goal changes it; when only the goal is moved, h changes by up to 1.24 on a -1 to 1 scale.

.



## Usage

```
./setup.sh                       # Python 3.11 env, pinned JAX 0.4.30, authors' repo at the tested commit
.venv/bin/python evaluate.py --model-dir checkpoints/LinearDrone_step700 --env LinearDrone \
    -n 64 --area 8 --obs 32 --episodes 4 --carrot 0 1
```

`--carrot 0 1` runs plain GCBF+ and carrot L = 1 on the same episodes and prints a summary table; per-episode rows go to `results/episodes.csv`. On a 4-core CPU one 64-agent episode takes about 3 minutes. Any GCBF+ checkpoint folder (with `config.yaml` and `models/<step>/`) works with `--model-dir`, including the authors' released ones in `gcbfplus/pretrained/`.

To use the carrot in your own rollout loop, call `carrot_action(env, algo, env_state, true_goal, L=1.0)` from `carrot.py` in place of `env.get_graph(...)` and `algo.act(...)`.

## Files

| File | What it is |
| --- | --- |
| `carrot.py` | The carrot goal and the wrapped GCBF+ action |
| `evaluate.py` | Runs plain GCBF+ and the carrot on identical episodes and reports safety, reach and success |
| `checkpoints/LinearDrone_step700/` | Our LinearDrone GCBF+ model: authors' code, seed 0, 8 agents, area 2, 8 obstacles, stopped at step 700 |
| `setup.sh`, `requirements.txt` | Environment setup with pinned versions |

## Credits

GCBF+ (method, networks, environments, training code) is by Songyuan Zhang, Oswin So, Kunal Garg and Chuchu Fan, released under the MIT License at [MIT-REALM/gcbfplus](https://github.com/MIT-REALM/gcbfplus). It is used here unmodified, as a dependency. The QP solver dependency is [jaxproxqp](https://github.com/oswinso/jaxproxqp). The carrot wrapper, the evaluation script and the diagnosis of the clipping bug are this project's own work.
