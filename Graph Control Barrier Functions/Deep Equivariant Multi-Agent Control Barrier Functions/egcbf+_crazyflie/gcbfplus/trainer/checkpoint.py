"""Full training checkpoints (handoff 14.4): everything needed to resume a run bit-for-bit.

Pytrees are stored as (treedef, numpy leaves): GraphsTuple itself is not picklable, but its treedef is.
"""
import os
import pickle

import jax
import jax.tree_util as jtu
import numpy as np


def pack(tree):
    leaves, treedef = jtu.tree_flatten(tree)
    return treedef, [np.asarray(jax.device_get(x)) for x in leaves]


def unpack(packed):
    treedef, leaves = packed
    return jtu.tree_unflatten(treedef, leaves)


def _buffer_state(buf):
    return {k: (None if getattr(buf, k) is None else pack(getattr(buf, k)))
            for k in ("_buffer", "_safe_mask", "_unsafe_mask")}


def _load_buffer_state(buf, state):
    for k, v in state.items():
        setattr(buf, k, None if v is None else unpack(v))


def algo_state(algo) -> dict:
    ts = lambda s: pack((s.step, s.params, s.opt_state))
    return {
        "cbf": ts(algo.cbf_train_state),
        "actor": ts(algo.actor_train_state),
        "cbf_tgt": pack(algo.cbf_tgt.params),
        "key": np.asarray(algo.key),
        "rng": algo.rng.bit_generator.state,
        "buffer": _buffer_state(algo.buffer),
        "unsafe_buffer": _buffer_state(algo.unsafe_buffer),
    }


def load_algo_state(algo, st: dict):
    def restore(train_state, packed):
        step, params, opt_state = unpack(packed)
        # keep pytree containers of the freshly created state, values from the checkpoint
        new = (train_state.step, train_state.params, train_state.opt_state)
        leaves = jtu.tree_leaves((step, params, opt_state))
        new = jtu.tree_unflatten(jtu.tree_structure(new), [jax.numpy.asarray(x) for x in leaves])
        return train_state.replace(step=new[0], params=new[1], opt_state=new[2])

    algo.cbf_train_state = restore(algo.cbf_train_state, st["cbf"])
    algo.actor_train_state = restore(algo.actor_train_state, st["actor"])
    algo.cbf_tgt = algo.cbf_tgt.replace(params=jtu.tree_map(jax.numpy.asarray, unpack(st["cbf_tgt"])))
    algo.key = jax.numpy.asarray(st["key"])
    algo.rng.bit_generator.state = st["rng"]
    _load_buffer_state(algo.buffer, st["buffer"])
    _load_buffer_state(algo.unsafe_buffer, st["unsafe_buffer"])


def save_checkpoint(path: str, trainer_state: dict, algo) -> None:
    data = {"trainer": trainer_state, "algo": algo_state(algo), "np_random": np.random.get_state()}
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)  # atomic: a crash during saving never corrupts the previous checkpoint


def load_checkpoint(path: str, algo) -> dict:
    with open(path, "rb") as f:
        data = pickle.load(f)
    load_algo_state(algo, data["algo"])
    np.random.set_state(data["np_random"])
    return data["trainer"]
