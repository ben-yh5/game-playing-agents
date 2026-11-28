"""Warm start: a policy network that imitates the scripted bot (behaviour cloning).

Scripted players with random human bodies (height, reach, hand, reaction, misread) play
each other; we record what each one perceives (the observation with traits) and what the
bot did, and fit the policy's mean action to it. RL then starts from a player that can
already rally, instead of from random flailing.

Run:  uv run python -m train.bc --sport badminton --out runs/bc-badminton.npz
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted, traits as tr
from sim.sports import SPORTS
from train import networks as nets
from train.ppo import adam_init, adam_step, env_step, reset_envs


def human_envs(sp, key, n, rng):
    """n envs with random human bodies on both sides."""
    st = reset_envs(sp, key, n)
    st = st._replace(body=jnp.asarray(tr.sample(rng, 2 * n).reshape(n, 2, tr.DIM)))
    return jax.vmap(lambda s: env.next_point(sp, s._replace(point_idx=s.point_idx - 1)))(st)


def collect(sp, n_envs, steps, seed=0):
    """(obs, actions) from scripted-vs-scripted play, both players' points of view."""
    rng = np.random.default_rng(seed)
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp, traits=True))
    bot = jax.vmap(lambda s, k: jnp.stack([scripted.action(sp, s, 0, k), scripted.action(sp, s, 1, k)]))

    @jax.jit
    def run(st, key):
        def body(c, _):
            st, key = c
            key, k = jax.random.split(key)
            o = obs_v(st)
            a = jnp.clip(bot(st, jax.random.split(k, n_envs)), -1.0, 1.0)
            st, _, info = step_v(st, a)
            return (st, key), (o, a, info["hits"].sum(), info["point_end"].sum())

        (st, _), (o, a, hits, pts) = jax.lax.scan(body, (st, key), None, length=steps)
        return st, o.reshape(-1, o.shape[-1]), a.reshape(-1, a.shape[-1]), hits.sum(), pts.sum()

    st = human_envs(sp, jax.random.PRNGKey(seed), n_envs, rng)
    _, o, a, hits, pts = run(st, jax.random.PRNGKey(seed + 1))
    return np.asarray(o), np.asarray(a), float(hits) / max(float(pts), 1.0)


def collect_dagger(sp, params, n_envs, steps, seed):
    """The clone plays the bot; the bot labels what the clone should have done where it went."""
    rng = np.random.default_rng(seed)
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp, traits=True))
    bot = jax.vmap(lambda s, k: jnp.stack([scripted.action(sp, s, 0, k), scripted.action(sp, s, 1, k)]))

    @jax.jit
    def run(st, key):
        def body(c, _):
            st, key = c
            key, k = jax.random.split(key)
            o = obs_v(st)
            label = jnp.clip(bot(st, jax.random.split(k, n_envs)), -1.0, 1.0)
            a0 = nets.policy_mean(params, o[:, 0])
            st, _, _ = step_v(st, jnp.stack([a0, label[:, 1]], axis=1))
            return (st, key), (o, label)

        _, (o, a) = jax.lax.scan(body, (st, key), None, length=steps)
        return o.reshape(-1, o.shape[-1]), a.reshape(-1, a.shape[-1])

    o, a = run(human_envs(sp, jax.random.PRNGKey(seed), n_envs, rng), jax.random.PRNGKey(seed + 1))
    return np.asarray(o), np.asarray(a)


def fit(obs, act, steps=20000, batch=4096, lr=1e-3, seed=0, log=print, params=None):
    key = jax.random.PRNGKey(seed)
    if params is None:
        params = nets.init_params(key, obs.shape[1])
        params["log_std"] = jnp.full(env.ACT_DIM, -2.0)
    opt = adam_init(params)
    obs_j, act_j = jnp.asarray(obs), jnp.asarray(act)

    def loss_fn(p, o, a):
        return jnp.mean((nets.policy_mean(p, o) - a) ** 2)

    @jax.jit
    def train_chunk(p, opt, key):
        def body(c, k):
            p, opt = c
            idx = jax.random.randint(k, (batch,), 0, obs_j.shape[0])
            l, g = jax.value_and_grad(loss_fn)(p, obs_j[idx], act_j[idx])
            g["v"] = jax.tree_util.tree_map(jnp.zeros_like, g["v"])
            g["log_std"] = jnp.zeros_like(g["log_std"])
            p, opt, _ = adam_step(p, g, opt, lr, 1.0)
            return (p, opt), l
        (p, opt), ls = jax.lax.scan(body, (p, opt), jax.random.split(key, 1000))
        return p, opt, ls.mean()

    for i in range(steps // 1000):
        key, k = jax.random.split(key)
        params, opt, l = train_chunk(params, opt, k)
        log(f"[bc {i + 1}k] mse {float(l):.4f}")
    return params


def evaluate(sp, params, n_envs=256, steps=1200, seed=7):
    """The cloned policy (its mean action) as player 0 vs the scripted bot, both human bodies."""
    rng = np.random.default_rng(seed)
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp, traits=True))
    bot = jax.vmap(lambda s, k: scripted.action(sp, s, 1, k))

    @jax.jit
    def run(st, key):
        def body(c, _):
            st, key = c
            key, k = jax.random.split(key)
            a0 = nets.policy_mean(params, obs_v(st)[:, 0])
            st, _, info = step_v(st, jnp.stack([a0, bot(st, jax.random.split(k, n_envs))], axis=1))
            draw = info["reason"][:, env.R_TIMEOUT] > 0
            return (st, key), (info["won"].sum(), (info["point_end"] & ~info["won"] & ~draw).sum(), info["hits"].sum(),
                               info["point_end"].sum())

        _, (w, l, h, p) = jax.lax.scan(body, (st, key), None, length=steps)
        return w.sum(), l.sum(), h.sum(), p.sum()

    w, l, h, p = (float(x) for x in run(human_envs(sp, jax.random.PRNGKey(seed), n_envs, rng), jax.random.PRNGKey(seed)))
    return {"win": w / max(w + l, 1), "points": w + l, "hits_per_point": h / max(p, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", default="badminton")
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--fit-steps", type=int, default=20000)
    ap.add_argument("--dagger", type=int, default=4, help="rounds of DAgger after the first fit")
    a = ap.parse_args()
    sp = SPORTS[a.sport]
    t0 = time.time()
    obs, act, rally = collect(sp, a.envs, a.steps)
    print(f"collected {len(obs)} samples in {time.time() - t0:.0f}s; scripted rallies {rally:.1f} hits/pt")
    params = fit(obs, act, a.fit_steps)
    res = evaluate(sp, params)
    print("cloned policy vs scripted bot:", json.dumps(res))
    for r in range(a.dagger):
        o2, a2 = collect_dagger(sp, params, a.envs, a.steps, seed=100 + r)
        obs, act = np.concatenate([obs, o2]), np.concatenate([act, a2])
        params = fit(obs, act, a.fit_steps // 2, seed=r + 1, params=params, log=lambda *_: None)
        res = evaluate(sp, params)
        print(f"dagger round {r + 1}: {len(obs)} samples; vs scripted bot: {json.dumps(res)}")
    nets.save(Path(a.out), params, {"sport": a.sport, "sports": [a.sport], "obs_dim": int(obs.shape[1]),
                                    "traits": True, "kind": "bc", "eval": res})
    print(f"saved {a.out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
