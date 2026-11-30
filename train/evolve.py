"""Evolution as open-ended tournaments.

A tournament is a population that plays one season after another. Each season every
player (or team, in team sports) plays a Swiss-system tournament; the standings are the
fitness. Before the next season the bottom of the table retires, the top returns
unchanged, mutated children of the top fill most of the gap, and a share of every rookie
class is brand-new random players.

With engine "style" the players are the hand-written ones and what evolves is their style
(aggression, power, ... a few numbers in [0, 1], see sim/scripted.py and sim/team_scripted.py);
with engine "net" it is the weights of a small neural network.

Tournaments never "finish": run some seasons, look at the results, change the settings
(mutation size, newcomers, players, rounds...) and run more. Each run continues from the
last completed season.

Run:  uv run python -m train.evolve --sport table_tennis --name tt-1 --seasons 50
      uv run python -m train.evolve --name tt-1 --seasons 50 --sigma 0.01    # continue
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted, team_env, team_scripted, traits as tr
from sim.sports import SPORTS
from sim.team_sports import TEAM_SPORTS
from train import networks as nets, tactics as tac
from train.ppo import env_step, reset_envs

RUNS = Path(__file__).resolve().parent.parent / "runs"


@dataclass
class EvoConfig:
    sport: str = "table_tennis"
    name: str = ""
    seed: int = 0
    engine: str = "net"          # "net": evolve network weights; "style": evolve scripted players' styles
    hidden: int = 32             # neurons per hidden layer (fixed for a tournament)
    pop: int = 256               # players (or teams) per season; must be even
    rounds: int = 8              # Swiss rounds per season
    points: int = 0              # a match is first to this many points/goals (0 = sport default)
    max_steps: int = 0           # decision steps (20 per second) before a match is cut short (0 = default)
    survive: float = 0.5         # top share that returns next season unchanged
    newcomers: float = 0.10      # share of each season's players that are brand new
    sigma: float = 0.03          # mutation size ("temperature")
    sigma_spread: float = 0.5    # per-child spread of the mutation size (lognormal)
    crossover: float = 0.3       # chance a child mixes two parents (whole neurons at a time)
    hof_size: int = 10           # past champions the champion is measured against
    traits: bool = True          # players have human bodies (height, arm span, hand) and see them
    eval_envs: int = 64


# settings that can't change once a tournament has started
FIXED = ("sport", "name", "seed", "hidden", "traits", "engine")
STYLE_SIGMA = 0.08               # default mutation size for styles (a style is in [0, 1])
DEFAULTS = {"soccer": (5, 3600), "volleyball": (11, 6000), "basketball": (21, 12000), "racket": (11, 4000)}


def kind_of(sport):
    return TEAM_SPORTS[sport].kind if sport in TEAM_SPORTS else "racket"


def with_defaults(cfg: EvoConfig):
    p, m = DEFAULTS[kind_of(cfg.sport)]
    return EvoConfig(**{**asdict(cfg), "points": cfg.points or p, "max_steps": cfg.max_steps or m})


# ---------------------------------------------------------------------------
# genomes: a population is a list of {"w": (P, a, b), "b": (P, b)} layers

def obs_dim(sport, traits=False):
    if sport in TEAM_SPORTS:
        sp = TEAM_SPORTS[sport]
        return team_env.obs_dim(sp, traits) if hasattr(team_env, "OBS_TRAITS") else team_env.obs_dim(sp)
    return env.OBS_DIM_TRAITS if traits else env.OBS_DIM


def per_side(sport):
    return TEAM_SPORTS[sport].n if sport in TEAM_SPORTS else 1


def style_names(sport):
    if sport in TEAM_SPORTS:
        return team_scripted.STYLES[TEAM_SPORTS[sport].kind]
    return scripted.STYLE


def layer_sizes(cfg: EvoConfig):
    return (obs_dim(cfg.sport, cfg.traits), cfg.hidden, cfg.hidden, env.ACT_DIM)


def random_genomes(rng: np.random.Generator, n: int, cfg: EvoConfig):
    if cfg.engine == "style":
        return {"s": rng.random((n, len(style_names(cfg.sport)))).astype(np.float32)}
    sizes = layer_sizes(cfg)
    return [{"w": (rng.standard_normal((n, a, b)) / np.sqrt(a)).astype(np.float32),
             "b": np.zeros((n, b), np.float32)} for a, b in zip(sizes[:-1], sizes[1:])]


def take(pop, idx):
    return jax.tree_util.tree_map(lambda x: x[idx], pop)


def concat(*pops):
    pops = [p for p in pops if len(jax.tree_util.tree_leaves(p)[0])]
    return jax.tree_util.tree_map(lambda *x: np.concatenate(x), *pops)


def flat(pop):
    """(P, everything) view of a population, for its diversity."""
    return np.concatenate([np.asarray(l).reshape(len(l), -1) for l in jax.tree_util.tree_leaves(pop)], 1)


def act(genome, obs):
    """Deterministic action in [-1, 1] for one player."""
    return jnp.tanh(nets.mlp(genome, obs))


def breed(rng: np.random.Generator, parents, rank_of, n: int, cfg: EvoConfig):
    """n children: rank-biased parent choice (best of 3), optional neuron crossover, gaussian mutation."""
    m = len(rank_of)

    def pick():
        c = rng.integers(m, size=3)
        return c[np.argmin(rank_of[c])]

    p1 = np.array([pick() for _ in range(n)], int)
    p2 = np.array([pick() for _ in range(n)], int)
    cross = rng.random(n) < cfg.crossover
    scale = (cfg.sigma * np.exp(cfg.sigma_spread * rng.standard_normal(n))).astype(np.float32)
    if isinstance(parents, dict):
        # styles: crossover takes each trait from either parent; mutation stays inside [0, 1]
        s1, s2 = parents["s"][p1], parents["s"][p2]
        mask = (rng.random(s1.shape) < 0.5) & cross[:, None]
        kid = np.where(mask, s2, s1) + rng.standard_normal(s1.shape) * scale[:, None]
        return {"s": np.clip(kid, 0.0, 1.0).astype(np.float32)}, p1, np.where(cross, p2, -1)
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
# matches: batches of games, first to cfg.points (a basketball 2-pointer counts 2); side B may
# be the scripted bot

def _racket_parts(sp, n_envs, traits, actor=None, style=False, tactics=False):
    step_v = jax.vmap(partial(env_step, sp))
    obs_v = jax.vmap(partial(env.observe, sp, traits=traits))
    replace_serve = jax.vmap(lambda s: env.next_point(sp, s._replace(point_idx=s.point_idx - 1)))

    def reset(key, n, ba, bb):
        st = reset_envs(sp, key, n)
        # each side's body (k = 1 per side); re-place the serve for the server's height
        return replace_serve(st._replace(body=jnp.stack([ba[:, 0], bb[:, 0]], axis=1)))
    act_v = jax.vmap(actor or act)
    bot = jax.vmap(lambda s, k: scripted.action(sp, s, 1, k))
    styled = [jax.vmap(lambda g, s, k, i=i: scripted.action(sp, s, i, k, g["s"])) for i in (0, 1)]

    tobs_v = jax.vmap(partial(tac.observe, sp))
    tplay_v = [jax.vmap(lambda s, k, b=b: tac.play(sp, s, k, bot=(False, b))) for b in (False, True)]

    def actions(pa, pb, st, key, vs_bot):
        """Both players' env actions, and the state (tactics players' plans are kept in it)."""
        if tactics:            # actor(params, obs, key) -> plan
            obs, dec = tobs_v(st), jax.vmap(tac.deciding)(st)
            ka, kb, kc = jax.random.split(key, 3)
            p0 = jax.vmap(actor)(pa, obs[:, 0], jax.random.split(ka, n_envs))
            p1 = p0 if vs_bot else jax.vmap(actor)(pb, obs[:, 1], jax.random.split(kb, n_envs))
            st = jax.vmap(tac.hold)(st, jnp.stack([p0, p1], 1), dec)
            return tplay_v[vs_bot](st, jax.random.split(kc, n_envs)), st
        if style:
            ka, kb = jax.random.split(key)
            a1 = bot(st, jax.random.split(kb, n_envs)) if vs_bot else styled[1](pb, st, jax.random.split(kb, n_envs))
            return jnp.stack([styled[0](pa, st, jax.random.split(ka, n_envs)), a1], axis=1), st
        obs = obs_v(st)
        a1 = bot(st, jax.random.split(key, n_envs)) if vs_bot else act_v(pb, obs[:, 1])
        return jnp.stack([act_v(pa, obs[:, 0]), a1], axis=1), st

    def step(st, a):
        st, _, info = step_v(st, a)
        draw = info["reason"][:, env.R_TIMEOUT] > 0          # a rally that times out counts for nobody
        winner = jnp.where(info["won"], 0, jnp.where(info["point_end"] & ~draw, 1, -1))
        return st, info["point_end"], winner, info["reason"], info["hits"], jnp.ones(n_envs)

    return reset, actions, step, env.R_TIMEOUT


def _team_parts(sp, n_envs, traits, style=False):
    N = sp.n

    def team_step(st, a):
        st2, ev, _ = team_env.step(sp, st, a)
        st3 = jax.lax.cond(ev.point_end, lambda s: team_env.next_point(sp, s), lambda s: s, st2)
        reason = jax.nn.one_hot(st2.reason, len(team_env.REASONS)) * ev.point_end
        return (st3, ev.point_end, jnp.where(ev.point_end, st2.winner, -1), reason, ev.touch.sum(),
                team_env.point_value(sp, st2))

    step_v = jax.vmap(team_step)
    obs_v = jax.vmap(partial(team_env.observe, sp, traits=traits) if hasattr(team_env, "OBS_TRAITS")
                     else partial(team_env.observe, sp))
    side = jax.vmap(lambda g, o: jax.vmap(lambda x: act(g, x))(o))      # one genome drives a team
    bot = jax.vmap(lambda s, k: team_scripted.team_action(sp, s, 1, k))
    styled = [jax.vmap(lambda g, s, k, t=t: team_scripted.team_action(sp, s, t, k, g["s"])) for t in (0, 1)]

    def reset(key, n, ba, bb):
        keys = jax.random.split(key, n)
        st = jax.vmap(lambda k, t: team_env.init_state(sp, k, t))(keys, jnp.arange(n) % 2)
        if hasattr(team_env, "with_bodies"):          # bodies of team 0's then team 1's players
            st = jax.vmap(lambda s, b: team_env.with_bodies(sp, s, b))(st, jnp.concatenate([ba, bb], axis=1))
        return st

    def actions(pa, pb, st, key, vs_bot):
        if style:
            ka, kb = jax.random.split(key)
            b = bot(st, jax.random.split(kb, n_envs)) if vs_bot else styled[1](pb, st, jax.random.split(kb, n_envs))
            return jnp.concatenate([styled[0](pa, st, jax.random.split(ka, n_envs)), b], axis=1), st
        obs = obs_v(st)
        b = bot(st, jax.random.split(key, n_envs)) if vs_bot else side(pb, obs[:, N:])
        return jnp.concatenate([side(pa, obs[:, :N]), b], axis=1), st

    return reset, actions, step_v, -1           # a "draw" (half/full time) is winner 2, not a reason


def make_runner(sport: str, n_envs: int, cfg: EvoConfig, vs_bot=False, actor=None, tactics=False):
    team = sport in TEAM_SPORTS
    sp = TEAM_SPORTS[sport] if team else SPORTS[sport]
    style = cfg.engine == "style"
    parts = (lambda *a: _team_parts(*a, style=style)) if team else (lambda *a: _racket_parts(*a, actor=actor, style=style, tactics=tactics))
    reset, actions, step, _ = parts(sp, n_envs, cfg.traits)
    n_reasons = len(team_env.REASONS if team else env.REASONS)
    chunk = 50

    @jax.jit
    def run(pa, pb, ba, bb, key):
        """pa/pb: genomes per match; ba/bb: (n_envs, players per side, 3) bodies."""
        k_env, key = jax.random.split(key)
        st = reset(k_env, n_envs, ba, bb)
        zeros = jnp.zeros(n_envs)
        stats0 = {"points": zeros, "hits": zeros, "reasons": jnp.zeros((n_envs, n_reasons))}

        def body(c, _):
            st, score, stats, key = c
            key, kb = jax.random.split(key)
            a, st = actions(pa, pb, st, kb, vs_bot)
            st, end, winner, reason, hits, value = step(st, a)
            live = score.max(1) < cfg.points
            won = (winner == 0) & live
            lost = (winner == 1) & live
            score = score + jnp.stack([won, lost], 1).astype(jnp.float32) * value[:, None]
            stats = {
                "points": stats["points"] + (end & live),
                "hits": stats["hits"] + hits * live,
                "reasons": stats["reasons"] + reason * live[:, None],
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


def code_version():
    """The deployed code's version (CODE_VERSION, written by deploy.sh), so a tournament shows when
    the game changed under it."""
    f = Path(__file__).resolve().parent.parent / "CODE_VERSION"
    return f.read_text().strip() if f.exists() else None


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
# saving and resuming

def season_path(run_dir: Path, season: int, ext: str):
    return run_dir / "seasons" / f"season_{season:04d}.{ext}"


def save_population(path: Path, pop):
    if isinstance(pop, dict):
        np.savez(path, **pop)
    else:
        np.savez(path, **{f"{k}{j}": l[k] for j, l in enumerate(pop) for k in ("w", "b")})


def read_population(path: Path):
    with np.load(path) as f:
        if "s" in f.files:
            return {"s": f["s"]}
        n = len([k for k in f.files if k.startswith("w")])
        return [{"w": f[f"w{j}"], "b": f[f"b{j}"]} for j in range(n)]


def load_population(run_dir: Path, season: int):
    return read_population(season_path(run_dir, season, "npz"))


def load_player(run_dir: Path, season: int, pid: int):
    """Genome (network or style) of one player from a saved season (for the viewer)."""
    meta = json.loads(season_path(run_dir, season, "json").read_text())
    i = meta["pop_order"].index(pid)
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x[i]), load_population(run_dir, season))


def load_body(run_dir: Path, season: int, pid: int, k: int = 1):
    """(k, 3) body of a saved player (the default body for tournaments without bodies)."""
    meta = json.loads(season_path(run_dir, season, "json").read_text())
    p = next(p for p in meta["players"] if p["id"] == pid)
    return tr.pad(p.get("body", [tr.DEFAULT.tolist()] * k))


def new_bodies(rng, n, cfg):
    k = per_side(cfg.sport)
    if not cfg.traits:
        return np.tile(tr.DEFAULT, (n, k, 1)).astype(np.float32)
    return tr.sample(rng, n * k).reshape(n, k, tr.DIM)


class Tournament:
    """Population state between seasons (everything needed to continue)."""

    def __init__(self, cfg: EvoConfig, run_dir: Path):
        self.cfg, self.dir = cfg, run_dir
        state = run_dir / "state.json"
        if state.exists():
            s = json.loads(state.read_text())
            self.season = s["season"]
            self.next_id = s["next_id"]
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = s["rng"]
            self.key = jnp.asarray(s["key"], dtype=jnp.uint32)
            self.hof = [tuple(h) for h in s["hof"]]                     # (season, id)
            meta = json.loads(season_path(run_dir, self.season, "json").read_text())
            self.pop = load_population(run_dir, self.season)
            order = meta["pop_order"]
            by_id = {p["id"]: p for p in meta["players"]}
            self.ids = np.array(order)
            self.born = np.array([by_id[i]["born"] for i in order])
            self.parents = [by_id[i]["parents"] for i in order]
            self.roots = np.array([by_id[i]["lineage"] for i in order])
            k = per_side(cfg.sport)
            self.bodies = tr.pad([by_id[i].get("body", [tr.DEFAULT.tolist()] * k) for i in order])
            self.rank = np.argsort([by_id[i]["rank"] for i in order])      # best first, population order
            self.season1 = read_population(run_dir / "season1_sample.npz")
            b1 = run_dir / "season1_bodies.npy"
            self.season1_bodies = tr.pad(np.load(b1)) if b1.exists() else np.tile(tr.DEFAULT, (cfg.eval_envs, per_side(cfg.sport), 1))
        else:
            self.season, self.next_id = 0, cfg.pop
            self.rng = np.random.default_rng(cfg.seed)
            self.key = jax.random.PRNGKey(cfg.seed)
            self.pop = random_genomes(self.rng, cfg.pop, cfg)
            self.ids = np.arange(cfg.pop)
            self.born = np.zeros(cfg.pop, int)
            self.parents = [[-1, -1] for _ in range(cfg.pop)]
            self.roots = self.ids.copy()
            self.bodies = new_bodies(self.rng, cfg.pop, cfg)
            self.rank = None
            self.hof = []
            self.season1 = None
            self.season1_bodies = None

    def split(self, n=1):
        self.key, *ks = jax.random.split(self.key, n + 1)
        return ks[0] if n == 1 else ks

    def off_season(self):
        """Retire the bottom, keep the top, breed rookies, add newcomers (sized by the current settings)."""
        cfg, rng = self.cfg, self.rng
        n_new = int(round(cfg.newcomers * cfg.pop))
        n_surv = min(int(round(cfg.survive * cfg.pop)), len(self.ids), cfg.pop - n_new)
        n_kids = cfg.pop - n_surv - n_new
        keep = self.rank[:n_surv]
        survivors = take(self.pop, keep)
        kids, p1, p2 = breed(rng, survivors, np.arange(n_surv), n_kids, cfg)
        fresh = random_genomes(rng, n_new, cfg)
        new_ids = np.arange(self.next_id, self.next_id + n_kids + n_new)
        self.next_id += n_kids + n_new
        kid_parents = [[int(self.ids[keep[a]]), int(self.ids[keep[b]]) if b >= 0 else -1] for a, b in zip(p1, p2)]
        self.pop = concat(survivors, kids, fresh)
        self.parents = [self.parents[i] for i in keep] + kid_parents + [[-1, -1]] * n_new
        self.born = np.concatenate([self.born[keep], np.full(n_kids + n_new, self.season)])
        self.roots = np.concatenate([self.roots[keep], self.roots[keep][p1], new_ids[n_kids:]])
        kb = self.bodies[keep]
        if cfg.traits:      # children inherit their parents' bodies, with a little variation
            k = kb.shape[1]
            a = kb[p1].reshape(-1, tr.DIM)
            b = kb[np.where(p2 >= 0, p2, p1)].reshape(-1, tr.DIM)
            kid_bodies = tr.inherit(rng, a, b).reshape(n_kids, k, tr.DIM)
        else:
            kid_bodies = kb[p1]
        self.bodies = np.concatenate([kb, kid_bodies, new_bodies(rng, n_new, cfg)]).astype(np.float32)
        self.ids = np.concatenate([self.ids[keep], new_ids])

    def save_state(self):
        (self.dir / "state.json").write_text(json.dumps({
            "season": self.season, "next_id": int(self.next_id), "rng": self.rng.bit_generator.state,
            "key": [int(x) for x in np.asarray(self.key)], "hof": self.hof}))


def play_seasons(cfg: EvoConfig, run_dir: Path, seasons: int, log=print):
    """Play `seasons` more seasons of the tournament in run_dir (starting it if new)."""
    cfg = with_defaults(cfg)
    assert cfg.pop % 2 == 0, "players must be an even number"
    (run_dir / "seasons").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "kind": "evolution"}, indent=2))
    t = Tournament(cfg, run_dir)
    with open(run_dir / "segments.jsonl", "a") as f:
        f.write(json.dumps({"from": t.season + 1, "to": t.season + seasons, "config": asdict(cfg),
                            "started": time.strftime("%Y-%m-%d %H:%M"), "code": code_version()}) + "\n")
    team = cfg.sport in TEAM_SPORTS
    reasons = team_env.REASONS if team else env.REASONS
    # yardstick games run as two wide batches (a GPU plays many games for about the price of one):
    # the champion and the top 10% vs the bot; the champion vs each past champion, and today's
    # players vs season 1's
    vs_bot = make_runner(cfg.sport, 2 * cfg.eval_envs, cfg, vs_bot=True)
    vs_pop = make_runner(cfg.sport, (cfg.hof_size + 1) * cfg.eval_envs, cfg)
    match = make_runner(cfg.sport, cfg.pop // 2, cfg)
    wall0 = json.loads(season_path(run_dir, t.season, "json").read_text())["wall"] if t.season else 0.0
    t0 = time.time()
    n_e = cfg.eval_envs

    def tile(g):
        return jax.tree_util.tree_map(lambda x: np.repeat(np.asarray(x)[None], n_e, 0), g)

    def share(sc):
        sc = np.asarray(sc)
        return float(sc[:, 0].sum() / max(sc.sum(), 1))

    for _ in range(seasons):
        if t.season > 0:
            t.off_season()
        t.season += 1
        season, P = t.season, len(t.ids)
        score, diff = np.zeros(P), np.zeros(P)
        totals = {"points": 0.0, "hits": 0.0, "reasons": np.zeros(len(reasons))}
        for _ in range(cfg.rounds):
            a, b = swiss_pairs(t.rng, score)
            sc, stats = jax.tree_util.tree_map(np.asarray, match(take(t.pop, a), take(t.pop, b), t.bodies[a],
                                                                 t.bodies[b], t.split()))
            res = np.sign(sc[:, 0] - sc[:, 1])
            score[a] += (res > 0) + 0.5 * (res == 0)
            score[b] += (res < 0) + 0.5 * (res == 0)
            diff[a] += sc[:, 0] - sc[:, 1]
            diff[b] += sc[:, 1] - sc[:, 0]
            totals["points"] += stats["points"].sum()
            totals["hits"] += stats["hits"].sum()
            totals["reasons"] += stats["reasons"].sum(0)
        t.rank = np.lexsort((-diff, -score))
        rank_of = np.empty(P, int)
        rank_of[t.rank] = np.arange(P)
        champ = t.rank[0]
        champ_one = take(t.pop, champ)
        k = per_side(cfg.sport)
        champ_body = np.repeat(t.bodies[champ][None], n_e, 0)
        bot_body = np.tile(tr.DEFAULT, (2 * n_e, k, 1)).astype(np.float32)    # the bot always has the default body

        # yardsticks that don't evolve: the scripted bot, past champions, the season-1 players
        top = np.resize(t.rank[:max(1, P // 10)], n_e)
        sc = np.asarray(vs_bot(concat(tile(champ_one), take(t.pop, top)), None,
                               np.concatenate([champ_body, t.bodies[top]]), bot_body, t.split())[0])
        bot_rate, top10 = share(sc[:n_e]), share(sc[n_e:])
        if t.season1 is None:
            pick = t.rng.choice(P, n_e, replace=P < n_e)
            t.season1, t.season1_bodies = take(t.pop, pick), t.bodies[pick]
            save_population(run_dir / "season1_sample.npz", t.season1)
            np.save(run_dir / "season1_bodies.npy", t.season1_bodies)
        now = t.rng.choice(P, n_e, replace=P < n_e)
        hof = t.hof[-cfg.hof_size:] if cfg.hof_size else []
        olds = [(load_player(run_dir, s_old, pid_old), load_body(run_dir, s_old, pid_old, k)) for s_old, pid_old in hof]
        # blocks of n_e games: champion vs each past champion (unused slots: champion vs itself), then today vs season 1
        fill = [(champ_one, t.bodies[champ])] * (cfg.hof_size - len(olds))
        side_a = [tile(champ_one)] * cfg.hof_size + [take(t.pop, now)]
        side_b = [tile(g) for g, _ in olds + fill] + [t.season1]
        body_a = [champ_body] * cfg.hof_size + [t.bodies[now]]
        body_b = [np.repeat(np.asarray(b)[None], n_e, 0) for _, b in olds + fill] + [t.season1_bodies]
        sc = np.asarray(vs_pop(concat(*side_a), concat(*side_b), np.concatenate(body_a), np.concatenate(body_b),
                               t.split())[0])
        vs_hof = [{"season": s_old, "id": int(pid_old), "win": share(sc[j * n_e:(j + 1) * n_e])}
                  for j, (s_old, pid_old) in enumerate(hof)]
        pop_s1 = share(sc[cfg.hof_size * n_e:])
        shares = {}
        for r in t.roots:
            shares[int(r)] = shares.get(int(r), 0) + 1 / P
        biggest = sorted(shares.items(), key=lambda x: -x[1])[:8]

        genes = flat(t.pop)
        styled = cfg.engine == "style"
        names = style_names(cfg.sport) if styled else ()
        top_n = max(1, P // 10)
        pts = float(max(totals["points"], 1.0))
        newcomers = t.born == season - 1
        row = {
            "season": season, "wall": round(wall0 + time.time() - t0, 1),
            "champion": {"id": int(t.ids[champ]), "name": player_name(int(t.ids[champ])),
                         "age": int(season - t.born[champ]), "score": float(score[champ]),
                         "body": [[round(float(x), 4) for x in b] for b in t.bodies[champ]]},
            "champ_vs_bot": bot_rate,
            "champ_vs_hof": float(np.mean([h["win"] for h in vs_hof])) if vs_hof else None,
            "pop_vs_season1": pop_s1,
            "top10_vs_bot": top10,
            "hits_per_point": float(totals["hits"] / pts),
            "reasons": {n: float(totals["reasons"][i] / pts) for i, n in enumerate(reasons) if i},
            "diversity": float(genes.std(0).mean()),
            "mean_age": float((season - t.born).mean()),
            "best_newcomer_rank": int(rank_of[newcomers].min()) + 1 if newcomers.any() and season > 1 else None,
            "lineages": {str(r): round(v, 4) for r, v in biggest},
            # body types across the population (and the champion's), to watch e.g. height being selected
            "mean_height": float(t.bodies[:, :, 0].mean()) if cfg.traits else None,
            "left_share": float((t.bodies[:, :, 2] < 0).mean()) if cfg.traits else None,
            "mean_reaction": float(t.bodies[:, :, 3].mean()) if cfg.traits else None,
            "top10_height": float(t.bodies[t.rank[:max(1, P // 10)], :, 0].mean()) if cfg.traits else None,
            "lineage_names": {str(r): player_name(r) for r, _ in biggest},
            # styles: the population's average, the top 10%'s, and the champion's (which types win)
            **({"style_names": list(names),
                "mean_style": [round(float(x), 3) for x in t.pop["s"].mean(0)],
                "top10_style": [round(float(x), 3) for x in t.pop["s"][t.rank[:top_n]].mean(0)],
                "champion_style": [round(float(x), 3) for x in t.pop["s"][champ]],
                "mean_fatigue": float(t.bodies[:, :, 5].mean()) if cfg.traits else None} if styled else {}),
            "cfg": {k: getattr(cfg, k) for k in ("pop", "rounds", "points", "survive", "newcomers",
                                                 "sigma", "sigma_spread", "crossover")},
        }
        players = [{"id": int(t.ids[i]), "name": player_name(int(t.ids[i])), "rank": int(rank_of[i]) + 1,
                    "score": float(score[i]), "diff": float(diff[i]), "born": int(t.born[i]),
                    "parents": t.parents[i], "lineage": int(t.roots[i]),
                    "body": [[round(float(x), 4) for x in b] for b in t.bodies[i]],
                    **({"style": [round(float(x), 3) for x in t.pop["s"][i]]} if styled else {})} for i in range(P)]
        save_population(season_path(run_dir, season, "npz"), t.pop)
        season_path(run_dir, season, "json").write_text(json.dumps(
            {**row, "vs_hof": vs_hof, "pop_order": [int(x) for x in t.ids],
             "players": sorted(players, key=lambda p: p["rank"])}))
        with open(run_dir / "evolution.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        t.hof.append((season, int(t.ids[champ])))
        t.save_state()
        log(f"[season {season}] champion {row['champion']['name']} vs_bot={bot_rate:.2f} "
            f"pop_vs_s1={pop_s1:.2f} hits/pt={row['hits_per_point']:.1f} diversity={row['diversity']:.3f}")
    return run_dir


def resolve_config(name: str, overrides: dict) -> EvoConfig:
    """New tournament: defaults + overrides. Existing one: its config + allowed overrides."""
    path = RUNS / name / "config.json"
    if path.exists():
        cur = {k: v for k, v in json.loads(path.read_text()).items() if k in {f.name for f in fields(EvoConfig)}}
        cur.setdefault("traits", False)        # tournaments from before bodies existed
        cur.setdefault("engine", "net")
        for k, v in overrides.items():
            if k in FIXED and v != cur[k]:
                raise ValueError(f"{k} can't change once a tournament has started")
        return EvoConfig(**{**cur, **overrides})
    cfg = {**asdict(EvoConfig()), **overrides, "name": name}
    if cfg["engine"] == "style" and "sigma" not in overrides:
        cfg["sigma"] = STYLE_SIGMA
    return EvoConfig(**cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", type=int, required=True, help="how many more seasons to play")
    for f in fields(EvoConfig):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=None)
    a = vars(p.parse_args())
    seasons = a.pop("seasons")
    overrides = {k: v for k, v in a.items() if v is not None}
    cfg = resolve_config(overrides["name"], overrides)
    play_seasons(cfg, RUNS / cfg.name, seasons)


if __name__ == "__main__":
    main()
