"""Evolution in seasons.

Each season every player plays a Swiss-system tournament (rounds of matches against
players on a similar score). The standings are the fitness. In the off-season the
bottom half retires, the top half returns unchanged, mutated children of the top
half fill most of the gap, and a share of every rookie class is brand-new random
players so new styles keep appearing.

Players are small deterministic networks (the sim already adds execution noise).
Progress across seasons is measured against things that don't evolve: the scripted
bot and a hall of fame of past champions.

Run:  uv run python -m train.evolve --sport table_tennis --name tt-evo-v1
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
from train.ppo import RUNS, env_step, reset_envs


@dataclass
class EvoConfig:
    sport: str = "table_tennis"
    name: str = ""
    seed: int = 0
    pop: int = 1000
    rounds: int = 8              # Swiss rounds per season
    points: int = 11             # a match is first to this many points
    max_steps: int = 4000        # decision steps (20 per second) before a match is cut short
    seasons: int = 200
    survive: float = 0.5         # top share that returns next season unchanged
    newcomers: float = 0.10      # share of each season's players that are brand new
    sigma: float = 0.03          # mutation size (per child it is scaled by a lognormal factor)
    crossover: float = 0.3       # chance a child mixes two parents (whole neurons at a time)
    hidden: int = 32
    hof_size: int = 10           # past champions the champion is measured against
    eval_points: int = 64        # points per champion evaluation match
    eval_envs: int = 64


# ---------------------------------------------------------------------------
# genomes: a population is a list of {"w": (P, a, b), "b": (P, b)} layers

def layer_sizes(cfg: EvoConfig):
    return (env.OBS_DIM, cfg.hidden, cfg.hidden, env.ACT_DIM)


def random_genomes(rng: np.random.Generator, n: int, cfg: EvoConfig):
    sizes = layer_sizes(cfg)
    return [{"w": (rng.standard_normal((n, a, b)) / np.sqrt(a)).astype(np.float32),
             "b": np.zeros((n, b), np.float32)} for a, b in zip(sizes[:-1], sizes[1:])]


def take(pop, idx):
    return [{"w": l["w"][idx], "b": l["b"][idx]} for l in pop]


def concat(*pops):
    return [{"w": np.concatenate([p[i]["w"] for p in pops]), "b": np.concatenate([p[i]["b"] for p in pops])}
            for i in range(len(pops[0]))]


def act(genome, obs):
    """Deterministic action in [-1, 1] for one player."""
    return jnp.tanh(nets.mlp(genome, obs))


def breed(rng: np.random.Generator, parents, rank_of, n: int, cfg: EvoConfig):
    """n children: rank-biased parent choice (best of 3), optional neuron crossover, gaussian mutation."""
    m = len(rank_of)

    def pick():
        c = rng.integers(m, size=3)
        return c[np.argmin(rank_of[c])]

    p1 = np.array([pick() for _ in range(n)])
    p2 = np.array([pick() for _ in range(n)])
    cross = rng.random(n) < cfg.crossover
    scale = cfg.sigma * np.exp(0.5 * rng.standard_normal(n)).astype(np.float32)
    kids = []
    for layer in parents:
        w1, w2 = layer["w"][p1], layer["w"][p2]
        b1, b2 = layer["b"][p1], layer["b"][p2]
        # crossover swaps whole output neurons (a column of w and its bias)
        mask = (rng.random(b1.shape) < 0.5) & cross[:, None]
        w = np.where(mask[:, None, :], w2, w1)
        b = np.where(mask, b2, b1)
        w = w + rng.standard_normal(w.shape).astype(np.float32) * scale[:, None, None]
        b = b + rng.standard_normal(b.shape).astype(np.float32) * scale[:, None]
        kids.append({"w": w.astype(np.float32), "b": b.astype(np.float32)})
    return kids, p1, np.where(cross, p2, -1)


# ---------------------------------------------------------------------------
# matches

def make_runner(sp, n_envs: int, cfg: EvoConfig, vs_bot=False):
    """Jitted batch of matches, first to cfg.points; player B may be the scripted bot."""
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp))
    act_v = jax.vmap(act)
    bot = jax.vmap(lambda s, k: scripted.action(sp, s, 1, k))
    chunk = 50

    @jax.jit
    def run(pa, pb, key):
        k_env, key = jax.random.split(key)
        st = reset_envs(sp, k_env, n_envs)
        zeros = jnp.zeros(n_envs)
        stats0 = {"points": zeros, "hits": zeros, "reasons": jnp.zeros((n_envs, len(env.REASONS)))}

        def body(c, _):
            st, score, stats, key = c
            key, kb = jax.random.split(key)
            obs = obs_v(st)
            a0 = act_v(pa, obs[:, 0])
            a1 = bot(st, jax.random.split(kb, n_envs)) if vs_bot else act_v(pb, obs[:, 1])
            st, _, info = step_v(st, jnp.stack([a0, a1], axis=1))
            live = score.max(1) < cfg.points
            draw = info["reason"][:, env.R_TIMEOUT] > 0
            won = info["won"] & live
            lost = info["point_end"] & ~info["won"] & ~draw & live
            score = score + jnp.stack([won, lost], 1).astype(jnp.float32)
            stats = {
                "points": stats["points"] + (info["point_end"] & live),
                "hits": stats["hits"] + info["hits"] * live,
                "reasons": stats["reasons"] + info["reason"] * live[:, None],
            }
            return (st, score, stats, key), None

        def chunk_fn(c):
            st, score, stats, key, t = c
            (st, score, stats, key), _ = jax.lax.scan(body, (st, score, stats, key), None, length=chunk)
            return st, score, stats, key, t + chunk

        cond = lambda c: (c[4] < cfg.max_steps) & (c[1].max(1) < cfg.points).any()
        init = (st, jnp.zeros((n_envs, 2)), stats0, key, 0)
        _, score, stats, _, _ = jax.lax.while_loop(cond, chunk_fn, init)
        return score, stats

    return run


def swiss_pairs(rng: np.random.Generator, score):
    """Pair neighbours in the standings (random order within equal scores)."""
    order = np.lexsort((rng.random(len(score)), -score))
    return order[0::2], order[1::2]


# ---------------------------------------------------------------------------
# names, so players are easy to follow on the site

_ON = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "kr", "st"]
_NU = ["a", "e", "i", "o", "u", "ai", "ei", "ou"]
_CO = ["", "n", "r", "s", "l", "x", "th"]


def player_name(pid: int):
    r = np.random.default_rng(pid + 7919)
    syl = lambda: _ON[r.integers(len(_ON))] + _NU[r.integers(len(_NU))] + _CO[r.integers(len(_CO))]
    return (syl() + syl()).capitalize() + " " + (syl() + _ON[r.integers(len(_ON))] + _NU[r.integers(len(_NU))]).capitalize()


# ---------------------------------------------------------------------------

def evolve(cfg: EvoConfig, run_dir: Path | None = None, log=print):
    assert cfg.pop % 2 == 0
    sp = SPORTS[cfg.sport]
    run_dir = run_dir or RUNS / (cfg.name or f"{cfg.sport}-evo-{time.strftime('%Y%m%d-%H%M%S')}")
    (run_dir / "seasons").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "kind": "evolution"}, indent=2))

    rng = np.random.default_rng(cfg.seed)
    key = jax.random.PRNGKey(cfg.seed)
    pop = random_genomes(rng, cfg.pop, cfg)
    ids = np.arange(cfg.pop)
    next_id = cfg.pop
    born = np.zeros(cfg.pop, int)
    parents = [[-1, -1] for _ in range(cfg.pop)]
    roots = ids.copy()                           # bloodline: the founder or newcomer a player descends from
    season1 = None                               # fixed sample of season-1 players, the population yardstick
    hof = []                                     # (season, id, genome)
    match = make_runner(sp, cfg.pop // 2, cfg)
    vs_bot = make_runner(sp, cfg.eval_envs, cfg, vs_bot=True)
    vs_champ = make_runner(sp, cfg.eval_envs, cfg)
    t0 = time.time()

    for season in range(1, cfg.seasons + 1):
        score = np.zeros(cfg.pop)
        diff = np.zeros(cfg.pop)
        totals = {"points": 0.0, "hits": 0.0, "reasons": np.zeros(len(env.REASONS))}
        for _ in range(cfg.rounds):
            a, b = swiss_pairs(rng, score)
            key, k = jax.random.split(key)
            sc, stats = jax.tree_util.tree_map(np.asarray, match(take(pop, a), take(pop, b), k))
            res = np.sign(sc[:, 0] - sc[:, 1])
            score[a] += (res > 0) + 0.5 * (res == 0)
            score[b] += (res < 0) + 0.5 * (res == 0)
            diff[a] += sc[:, 0] - sc[:, 1]
            diff[b] += sc[:, 1] - sc[:, 0]
            totals["points"] += stats["points"].sum()
            totals["hits"] += stats["hits"].sum()
            totals["reasons"] += stats["reasons"].sum(0)
        rank = np.lexsort((-diff, -score))           # best first
        rank_of = np.empty(cfg.pop, int)
        rank_of[rank] = np.arange(cfg.pop)
        champ = rank[0]

        # yardsticks that don't evolve: the scripted bot and past champions
        def tile(g):
            return [{"w": np.repeat(l["w"][None], cfg.eval_envs, 0), "b": np.repeat(l["b"][None], cfg.eval_envs, 0)}
                    for l in g]
        champ_g = take(pop, np.array([champ]))
        champ_one = [{"w": l["w"][0], "b": l["b"][0]} for l in champ_g]
        key, k1 = jax.random.split(key)
        sc_bot, _ = vs_bot(tile(champ_one), None, k1)
        sc_bot = np.asarray(sc_bot)
        bot_rate = float(sc_bot[:, 0].sum() / max(sc_bot.sum(), 1))
        vs_hof = []
        for s_old, pid_old, g_old in hof[-cfg.hof_size:]:
            key, k2 = jax.random.split(key)
            sc_h = np.asarray(vs_champ(tile(champ_one), tile(g_old), k2)[0])
            vs_hof.append({"season": s_old, "id": int(pid_old), "win": float(sc_h[:, 0].sum() / max(sc_h.sum(), 1))})
        hof.append((season, int(ids[champ]), champ_one))

        # population-level yardsticks (less noisy than one champion):
        # a random sample of today's players vs a fixed sample of season-1 players,
        # and the top 10% vs the scripted bot
        n_e = cfg.eval_envs
        if season1 is None:
            season1 = take(pop, rng.choice(cfg.pop, n_e, replace=cfg.pop < n_e))
        key, k3, k4 = jax.random.split(key, 3)
        sc_s1 = np.asarray(vs_champ(take(pop, rng.choice(cfg.pop, n_e, replace=cfg.pop < n_e)), season1, k3)[0])
        top = np.resize(rank[:max(1, cfg.pop // 10)], n_e)
        sc_top = np.asarray(vs_bot(take(pop, top), None, k4)[0])
        shares = {}
        for r in roots:
            shares[int(r)] = shares.get(int(r), 0) + 1 / cfg.pop

        flat = np.concatenate([l["w"].reshape(cfg.pop, -1) for l in pop], 1)
        pts = float(max(totals["points"], 1.0))
        row = {
            "season": season, "wall": round(time.time() - t0, 1),
            "champion": {"id": int(ids[champ]), "name": player_name(int(ids[champ])),
                         "age": int(season - born[champ]), "score": float(score[champ])},
            "champ_vs_bot": bot_rate,
            "champ_vs_hof": float(np.mean([h["win"] for h in vs_hof])) if vs_hof else None,
            "hits_per_point": float(totals["hits"] / pts),
            "reasons": {n: float(totals["reasons"][i] / pts) for i, n in enumerate(env.REASONS) if i},
            "diversity": float(flat.std(0).mean()),
            "mean_age": float((season - born).mean()),
            "best_newcomer_rank": int(rank_of[born == season - 1].min()) + 1 if (born == season - 1).any() and season > 1 else None,
            "pop_vs_season1": float(sc_s1[:, 0].sum() / max(sc_s1.sum(), 1)),
            "top10_vs_bot": float(sc_top[:, 0].sum() / max(sc_top.sum(), 1)),
            "lineages": {str(r): round(v, 4) for r, v in sorted(shares.items(), key=lambda x: -x[1])[:8]},
            "lineage_names": {str(r): player_name(r) for r, _ in sorted(shares.items(), key=lambda x: -x[1])[:8]},
        }
        players = [{"id": int(ids[i]), "name": player_name(int(ids[i])), "rank": int(rank_of[i]) + 1,
                    "score": float(score[i]), "diff": float(diff[i]), "born": int(born[i]),
                    "parents": parents[i], "lineage": int(roots[i])} for i in range(cfg.pop)]
        np.savez(run_dir / "seasons" / f"season_{season:04d}.npz",
                 **{f"{k}{j}": l[k] for j, l in enumerate(pop) for k in ("w", "b")})
        (run_dir / "seasons" / f"season_{season:04d}.json").write_text(json.dumps(
            {**row, "vs_hof": vs_hof, "pop_order": [int(x) for x in ids],
             "players": sorted(players, key=lambda p: p["rank"])}))
        with open(run_dir / "evolution.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"[season {season}] champion {row['champion']['name']} vs_bot={bot_rate:.2f} "
            f"vs_hof={row['champ_vs_hof']} hits/pt={row['hits_per_point']:.1f} diversity={row['diversity']:.3f}")

        # ---- off-season
        n_surv = int(round(cfg.survive * cfg.pop))
        n_new = int(round(cfg.newcomers * cfg.pop))
        n_kids = cfg.pop - n_surv - n_new
        keep = rank[:n_surv]
        survivors = take(pop, keep)
        kids, p1, p2 = breed(rng, survivors, np.arange(n_surv), n_kids, cfg)
        fresh = random_genomes(rng, n_new, cfg)
        new_ids = np.arange(next_id, next_id + n_kids + n_new)
        next_id += n_kids + n_new
        kid_parents = [[int(ids[keep[a]]), int(ids[keep[b]]) if b >= 0 else -1] for a, b in zip(p1, p2)]
        pop = concat(survivors, kids, fresh)
        parents = [parents[i] for i in keep] + kid_parents + [[-1, -1]] * n_new
        born = np.concatenate([born[keep], np.full(n_kids + n_new, season)])
        roots = np.concatenate([roots[keep], roots[keep][p1], new_ids[n_kids:]])
        ids = np.concatenate([ids[keep], new_ids])
    return run_dir


def load_player(run_dir: Path, season: int, pid: int):
    """Genome of one player from a saved season (for the viewer)."""
    meta = json.loads((run_dir / "seasons" / f"season_{season:04d}.json").read_text())
    i = meta["pop_order"].index(pid)
    with np.load(run_dir / "seasons" / f"season_{season:04d}.npz") as f:
        n = len([k for k in f.files if k.startswith("w")])
        return [{"w": jnp.asarray(f[f"w{j}"][i]), "b": jnp.asarray(f[f"b{j}"][i])} for j in range(n)]


def main():
    p = argparse.ArgumentParser()
    for f, v in asdict(EvoConfig()).items():
        p.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    evolve(EvoConfig(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
