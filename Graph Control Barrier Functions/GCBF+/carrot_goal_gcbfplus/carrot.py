"""Carrot-goal guidance for GCBF+.

Each step, every agent's goal is replaced by a "carrot": a point at most L away from the
agent, on the straight line to its real goal. Agents already within L of their goal see the
real goal. The carrot is fed to both places where GCBF+ reads the goal:

  * the agent-to-goal edge of the GNN graph (input to the policy and the CBF), and
  * the nominal controller u_ref,

so the applied action becomes  u = 2 * pi(G(x, c)) + u_ref(x, c)  instead of  u = 2 * pi(G(x, g)) + u_ref(x, g).

Nothing else changes: no retraining, no change to the networks or their weights, and reaching
and collisions are still measured against the real goal.

Why it helps: in the public GCBF+ code the goal-edge length cap is applied along the wrong array
axis, so only the first few agents get a capped goal edge. Every other agent feeds the network
its raw distance to the goal. Training uses a 2 x 2 x 2 area (goals at most ~3.5 away), so in
larger arenas the network sees goal edges far outside its training range and steers far agents
away from their goals. Keeping the goal at most L = 1 away keeps every goal edge inside that range.
"""
import jax.numpy as jnp


def carrot_goal(agent_states, goal_states, L=1.0):
    """Return goal states with each position moved to at most L from its agent.

    agent_states, goal_states: (N, state_dim) arrays whose first 3 entries are x, y, z.
    Only the position part of the goal is changed; the rest (target velocity etc.) is kept.
    """
    d = goal_states[:, :3] - agent_states[:, :3]
    dist = jnp.linalg.norm(d, axis=-1, keepdims=True)
    near = jnp.where(dist > L, agent_states[:, :3] + d / jnp.maximum(dist, 1e-6) * L, goal_states[:, :3])
    return goal_states.at[:, :3].set(near)


def carrot_action(env, algo, env_state, true_goal, L=1.0):
    """GCBF+ action with carrot guidance. Returns (graph used for acting, action).

    L <= 0 gives the unmodified GCBF+ action, which is how the baseline is run.
    """
    goal = carrot_goal(env_state.agent, true_goal, L) if L > 0 else true_goal
    graph = env.get_graph(env_state._replace(goal=goal))
    return graph, algo.act(graph)
