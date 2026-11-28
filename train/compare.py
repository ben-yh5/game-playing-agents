"""Specialist vs multi-sport comparison, run after training.

For each sport: head-to-head between the specialist's and the multi-sport policy's
final checkpoints, each against the scripted bot, and learning curves vs the bot
(by steps of that sport). Writes runs/compare-<name>.json for the viewer.

Run:  uv run python -m train.compare --specialists tennis=tennis-v1,badminton=badminton-v1 --multi multi-v1
"""
import argparse
import json
import math
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted
from sim.sports import SPORTS
from train import networks as nets
from train.ppo import RUNS, env_step, reset_envs, with_sport


def latest_ckpt(run):
    return sorted((RUNS / run).glob("ckpt_*.npz"))[-1]


def load_policy(run, sport):
    params, meta = nets.load(latest_ckpt(run))
    return params, nets.sport_features(nets.meta_sports(meta), sport), meta


def make_match(sp, kinds, n_envs, n_steps):
    """Jitted match between two actors; kinds are "policy" or "scripted"."""
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp))

    def act(kind, i, params, extra, st, obs, key):
        if kind == "scripted":
            return jax.vmap(lambda s, k: scripted.action(sp, s, i, k))(st, jax.random.split(key, n_envs))
        return nets.sample_action(params, with_sport(obs[:, i], extra), key)

    @jax.jit
    def run(p0, e0, p1, e1, key):
        st = reset_envs(sp, key, n_envs)

        def body(c, _):
            st, key = c
            key, k0, k1 = jax.random.split(key, 3)
            obs = obs_v(st)
            a = jnp.stack([act(kinds[0], 0, p0, e0, st, obs, k0), act(kinds[1], 1, p1, e1, st, obs, k1)], axis=1)
            st, _, info = step_v(st, a)
            draw = info["reason"][:, env.R_TIMEOUT] > 0
            return (st, key), (info["won"].sum(), (info["point_end"] & ~info["won"] & ~draw).sum())

        _, (won, lost) = jax.lax.scan(body, (st, key), None, length=n_steps)
        return won.sum(), lost.sum()

    return run


def rate(won, lost):
    n = int(won + lost)
    p = float(won) / max(n, 1)
    return {"win": p, "ci95": 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / max(n, 1)), "points": n}


def curve(run, sport):
    rows = [json.loads(l) for l in (RUNS / run / "metrics.jsonl").read_text().splitlines()]
    out = []
    for r in rows:
        m = r.get("per_sport", {}).get(sport, r)      # older runs log single-sport metrics at top level
        if m.get("win_rate_scripted") is not None:
            out.append([r["steps"], m["win_rate_scripted"]])
    return out


def steps_to(points, level):
    ys = np.array([p[1] for p in points])
    for i in range(len(points)):
        if ys[max(0, i - 2): i + 1].mean() >= level:      # 3-eval rolling mean
            return points[i][0]
    return None


def compare(specialists, multi, name, n_envs=256, n_steps=1200, seed=0):
    key = jax.random.PRNGKey(seed)
    report = {"name": name, "created": time.strftime("%Y-%m-%d %H:%M"), "multi": multi, "sports": {}}
    for sport, spec_run in specialists.items():
        sp = SPORTS[sport]
        ps, es, _ = load_policy(spec_run, sport)
        pm, em, _ = load_policy(multi, sport)
        none = jnp.zeros(0)
        h2h = make_match(sp, ("policy", "policy"), n_envs, n_steps)
        vs_bot = make_match(sp, ("policy", "scripted"), n_envs, n_steps)
        k1, k2, k3, key = jax.random.split(key, 4)
        cs, cm = curve(spec_run, sport), curve(multi, sport)
        report["sports"][sport] = {
            "specialist": spec_run,
            "head_to_head": rate(*h2h(ps, es, pm, em, k1)),        # specialist's win rate
            "vs_scripted": {"specialist": rate(*vs_bot(ps, es, None, none, k2)),
                            "multi": rate(*vs_bot(pm, em, None, none, k3))},
            "curves": {"specialist": cs, "multi": cm},
            "steps_to": {str(lvl): {"specialist": steps_to(cs, lvl), "multi": steps_to(cm, lvl)} for lvl in (0.5, 0.8)},
        }
    out = RUNS / f"compare-{name}.json"
    out.write_text(json.dumps(report, indent=1))
    return report, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specialists", required=True, help="sport=run,sport=run")
    p.add_argument("--multi", required=True)
    p.add_argument("--name", default="v1")
    a = p.parse_args()
    specialists = dict(kv.split("=") for kv in a.specialists.split(","))
    report, out = compare(specialists, a.multi, a.name)
    for sport, r in report["sports"].items():
        h = r["head_to_head"]
        print(f"{sport}: specialist beats multi {h['win']:.3f} ± {h['ci95']:.3f} over {h['points']} points; "
              f"vs bot specialist {r['vs_scripted']['specialist']['win']:.3f}, multi {r['vs_scripted']['multi']['win']:.3f}; "
              f"steps to 0.5 vs bot {r['steps_to']['0.5']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
