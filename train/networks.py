"""Policy/value MLPs and checkpoint I/O (plain jax, no NN library)."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sim.env import ACT_DIM, OBS_DIM

HIDDEN = (256, 256)
# action noise is kept between std ~0.05 and ~0.6 (actions span -1..1): without a floor
# self-play collapsed to near-deterministic play (v1); an entropy bonus without a ceiling
# drove it to near-random play (v2)
LOG_STD_MIN = -3.0
LOG_STD_MAX = -0.5


def _init_mlp(key, sizes, last_scale):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = last_scale if i == len(sizes) - 2 else 1.0
        w = jax.random.normal(k, (a, b)) * scale / jnp.sqrt(a)
        params.append({"w": w, "b": jnp.zeros(b)})
    return params


def mlp(params, x):
    for layer in params[:-1]:
        x = jnp.tanh(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def obs_dim(sports):
    """Env observation plus a sport one-hot when one policy plays several sports."""
    return OBS_DIM + (len(sports) if len(sports) > 1 else 0)


def sport_features(sports, sport):
    if len(sports) == 1:
        return jnp.zeros(0)
    return jax.nn.one_hot(sports.index(sport), len(sports))


def meta_sports(meta):
    """Sports a checkpoint can play (older checkpoints only record "sport")."""
    return meta.get("sports", [meta["sport"]])


def init_params(key, in_dim=OBS_DIM, act_dim=ACT_DIM):
    k1, k2 = jax.random.split(key)
    return {
        "pi": _init_mlp(k1, (in_dim, *HIDDEN, act_dim), 0.01),
        "v": _init_mlp(k2, (in_dim, *HIDDEN, 1), 1.0),
        "log_std": jnp.full(act_dim, -0.5),
    }


def policy_mean(params, obs):
    return mlp(params["pi"], obs)


def value(params, obs):
    return mlp(params["v"], obs)[..., 0]


def log_std(params):
    return jnp.clip(params["log_std"], LOG_STD_MIN, LOG_STD_MAX)


def sample_action(params, obs, key, stochastic=True):
    mean = policy_mean(params, obs)
    if not stochastic:
        return mean
    return mean + jnp.exp(log_std(params)) * jax.random.normal(key, mean.shape)


def log_prob(params, obs, act):
    mean = policy_mean(params, obs)
    ls = log_std(params)
    z = (act - mean) / jnp.exp(ls)
    return jnp.sum(-0.5 * z**2 - ls - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def entropy(params):
    return jnp.sum(log_std(params) + 0.5 * jnp.log(2 * jnp.pi * jnp.e))


# ---------------------------------------------------------------------------
# checkpoints: flat npz + json metadata

def save(path, params, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree_util.tree_leaves(params)
    np.savez(path, *[np.asarray(x) for x in leaves])
    path.with_suffix(".json").write_text(json.dumps(meta))


def load(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    template = init_params(jax.random.PRNGKey(0), meta.get("obs_dim", OBS_DIM))
    treedef = jax.tree_util.tree_structure(template)
    with np.load(path) as f:
        leaves = [jnp.asarray(f[f"arr_{i}"]) for i in range(len(f.files))]
    return jax.tree_util.tree_unflatten(treedef, leaves), meta
