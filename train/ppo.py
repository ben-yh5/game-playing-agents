"""PPO self-play against a pool of past selves.

The learner always plays as player 0 (the sim is rotation-symmetric and serves
alternate, so nothing is lost). Player 1 is the current policy or a past snapshot;
envs are split into groups that each face one opponent per update.

Run:  uv run python -m train.ppo --sport tennis --name tennis-v1
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted
from sim.sports import SPORTS
from train import networks as nets

RUNS = Path(__file__).resolve().parent.parent / "runs"


@dataclass
class Config:
    sport: str = "tennis"
    name: str = ""
    seed: int = 0
    num_envs: int = 1024
    rollout_len: int = 128
    updates: int = 3000
    lr: float = 3e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 8
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    # reward for a clean net crossing, fading linearly to 0 (pure win/loss) by shaping_until
    shaping: float = 0.1
    shaping_until: int = 1000
    groups: int = 8
    latest_prob: float = 0.5        # chance a group faces the current policy
    snapshot_every: int = 10
    eval_every: int = 25
    eval_envs: int = 128
    eval_steps: int = 400


# ---------------------------------------------------------------------------
# env helpers

def env_step(sp, st, act):
    st2, ev, _ = env.step(sp, st, act)
    r = env.rewards(st2, ev)
    info = {
        "point_end": ev.point_end,
        "won": ev.point_end & (st2.winner == 0),
        "reason": jax.nn.one_hot(st2.reason, len(env.REASONS)) * ev.point_end,
        "point_t": jnp.where(ev.point_end, st2.t, 0.0),
        "hits": ev.hit.sum(),
        "clean": ev.clean_cross[0].astype(jnp.float32),
    }
    st3 = jax.lax.cond(ev.point_end, lambda s: env.next_point(sp, s), lambda s: s, st2)
    return st3, r[0], info


def reset_envs(sp, key, n):
    keys = jax.random.split(key, n)
    st = jax.vmap(lambda k: env.init_state(sp, k))(keys)
    # stagger the serve schedule so batches mix serving and receiving
    st = st._replace(point_idx=jnp.arange(n, dtype=jnp.int32) % 4)
    st = jax.vmap(lambda s: env.next_point(sp, s._replace(point_idx=s.point_idx - 1)))(st)
    return st


# ---------------------------------------------------------------------------
# rollout

def make_rollout(sp, cfg: Config):
    G, N, T = cfg.groups, cfg.num_envs, cfg.rollout_len
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp))
    opp_act = jax.vmap(nets.sample_action)          # over groups

    @jax.jit
    def rollout(learner, opps, st, key, shaping):
        def body(c, _):
            st, key = c
            key, k0, k1 = jax.random.split(key, 3)
            obs = obs_v(st)
            o0 = obs[:, 0]
            a0 = nets.sample_action(learner, o0, k0)
            o1 = obs[:, 1].reshape(G, N // G, -1)
            a1 = opp_act(opps, o1, jax.random.split(k1, G)).reshape(N, -1)
            st2, r, info = step_v(st, jnp.stack([a0, a1], axis=1))
            tr = {
                "obs": o0, "act": a0, "logp": nets.log_prob(learner, o0, a0),
                "val": nets.value(learner, o0), "rew": r + shaping * info["clean"],
                "done": info["point_end"].astype(jnp.float32), "info": info,
            }
            return (st2, key), tr

        (st, key), traj = jax.lax.scan(body, (st, key), None, length=T)
        last_v = nets.value(learner, obs_v(st)[:, 0])
        return st, traj, last_v

    return rollout


def gae(traj, last_v, gamma, lam):
    def body(carry, x):
        adv, next_v = carry
        r, v, d = x
        nonterm = 1.0 - d
        delta = r + gamma * next_v * nonterm - v
        adv = delta + gamma * lam * nonterm * adv
        return (adv, v), adv

    _, adv = jax.lax.scan(body, (jnp.zeros_like(last_v), last_v),
                          (traj["rew"], traj["val"], traj["done"]), reverse=True)
    return adv, adv + traj["val"]


# ---------------------------------------------------------------------------
# optimisation (Adam with global-norm clipping)

def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": z, "v": z, "t": jnp.zeros((), jnp.int32)}


def adam_step(params, grads, opt, lr, max_norm, b1=0.9, b2=0.999, eps=1e-8):
    gnorm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)))
    scale = jnp.minimum(1.0, max_norm / (gnorm + 1e-6))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    t = opt["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, opt["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g**2, opt["v"], grads)
    mhat = jax.tree_util.tree_map(lambda m: m / (1 - b1**t), m)
    vhat = jax.tree_util.tree_map(lambda v: v / (1 - b2**t), v)
    params = jax.tree_util.tree_map(lambda p, a, b: p - lr * a / (jnp.sqrt(b) + eps), params, mhat, vhat)
    return params, {"m": m, "v": v, "t": t}, gnorm


def make_update(cfg: Config):
    def loss_fn(params, mb):
        logp = nets.log_prob(params, mb["obs"], mb["act"])
        ratio = jnp.exp(logp - mb["logp"])
        adv = mb["adv"]
        pg = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv))
        vf = 0.5 * jnp.mean((nets.value(params, mb["obs"]) - mb["ret"]) ** 2)
        ent = nets.entropy(params)
        return pg + cfg.vf_coef * vf - cfg.ent_coef * ent, (pg, vf, ent)

    @jax.jit
    def update(params, opt, traj, last_v, key):
        adv, ret = gae(traj, last_v, cfg.gamma, cfg.lam)
        flat = {k: traj[k].reshape(-1, *traj[k].shape[2:]) for k in ("obs", "act", "logp")}
        flat["adv"] = adv.reshape(-1)
        flat["ret"] = ret.reshape(-1)
        n = flat["adv"].shape[0]
        mb_size = n // cfg.minibatches

        def epoch(c, k):
            params, opt = c
            perm = jax.random.permutation(k, n)

            def mb_step(c, idx):
                params, opt = c
                mb = {kk: v[idx] for kk, v in flat.items()}
                mb["adv"] = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
                params, opt, gn = adam_step(params, grads, opt, cfg.lr, cfg.max_grad_norm)
                return (params, opt), (*aux, gn)

            idxs = perm[: mb_size * cfg.minibatches].reshape(cfg.minibatches, mb_size)
            return jax.lax.scan(mb_step, (params, opt), idxs)

        (params, opt), stats = jax.lax.scan(epoch, (params, opt), jax.random.split(key, cfg.epochs))
        pg, vf, ent, gn = (s.mean() for s in stats)
        return params, opt, {"pi_loss": pg, "vf_loss": vf, "entropy": ent, "grad_norm": gn}

    return update


# ---------------------------------------------------------------------------
# evaluation against the scripted bot

def make_eval(sp, cfg: Config):
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp))
    bot = jax.vmap(lambda s, k: scripted.action(sp, s, 1, k))

    @jax.jit
    def evaluate(params, key):
        st = reset_envs(sp, key, cfg.eval_envs)

        def body(c, _):
            st, key = c
            key, k0, k1 = jax.random.split(key, 3)
            a0 = nets.sample_action(params, obs_v(st)[:, 0], k0)
            a1 = bot(st, jax.random.split(k1, cfg.eval_envs))
            st, _, info = step_v(st, jnp.stack([a0, a1], axis=1))
            return (st, key), (info["won"].sum(), info["point_end"].sum())

        _, (won, pts) = jax.lax.scan(body, (st, key), None, length=cfg.eval_steps)
        return won.sum() / jnp.maximum(pts.sum(), 1)

    return evaluate


# ---------------------------------------------------------------------------

def stack_trees(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def summarize(traj):
    info = traj["info"]
    pts = float(info["point_end"].sum())
    reasons = np.asarray(info["reason"].sum((0, 1)))
    out = {
        "points": pts,
        "win_rate": float(info["won"].sum()) / max(pts, 1.0),
        "hits_per_point": float(info["hits"].sum()) / max(pts, 1.0),
        "point_len": float(info["point_t"].sum()) / max(pts, 1.0),
        "reasons": {name: float(reasons[i]) / max(pts, 1.0) for i, name in enumerate(env.REASONS) if i},
    }
    return out


def train(cfg: Config, run_dir: Path | None = None, log=print):
    sp = SPORTS[cfg.sport]
    run_dir = run_dir or RUNS / (cfg.name or f"{cfg.sport}-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    key = jax.random.PRNGKey(cfg.seed)
    key, k_init, k_env = jax.random.split(key, 3)
    params = nets.init_params(k_init)
    opt = adam_init(params)
    st = reset_envs(sp, k_env, cfg.num_envs)
    rollout, update, evaluate = make_rollout(sp, cfg), make_update(cfg), make_eval(sp, cfg)
    rng = np.random.default_rng(cfg.seed)

    pool = [params]
    steps, t0 = 0, time.time()
    for u in range(1, cfg.updates + 1):
        opps = [params if rng.random() < cfg.latest_prob or len(pool) == 1 else pool[rng.integers(len(pool) - 1)]
                for _ in range(cfg.groups)]
        shaping = cfg.shaping * max(0.0, 1.0 - (u - 1) / max(cfg.shaping_until, 1))
        key, k_roll, k_upd, k_eval = jax.random.split(key, 4)
        t_u = time.time()
        st, traj, last_v = rollout(params, stack_trees(opps), st, k_roll, shaping)
        params, opt, stats = update(params, opt, traj, last_v, k_upd)
        jax.block_until_ready(stats)        # jax dispatches async; sync so sps is real
        steps += cfg.num_envs * cfg.rollout_len

        row = {"update": u, "steps": steps, "wall": round(time.time() - t0, 1),
               "sps": round(cfg.num_envs * cfg.rollout_len / (time.time() - t_u)),
               "shaping": shaping, "pool_size": len(pool), "win_rate_scripted": None,
               **summarize(traj), **{k: float(v) for k, v in stats.items()}}

        if u % cfg.snapshot_every == 0:
            pool.append(params)
            nets.save(run_dir / f"ckpt_{u:06d}.npz", params, {"sport": cfg.sport, "update": u, "steps": steps})
        if cfg.eval_every and u % cfg.eval_every == 0:
            row["win_rate_scripted"] = float(evaluate(params, k_eval))

        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"[{u}] steps={steps} sps={row['sps']} win={row['win_rate']:.2f} "
            f"hits/pt={row['hits_per_point']:.1f} vs_bot={row['win_rate_scripted']}")
    return params, run_dir


def main():
    p = argparse.ArgumentParser()
    for f, v in asdict(Config()).items():
        p.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    cfg = Config(**vars(p.parse_args()))
    train(cfg)


if __name__ == "__main__":
    main()
