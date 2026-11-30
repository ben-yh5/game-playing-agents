"""RL tournaments: a population of players who learn with PPO between seasons.

Each player has its own policy network, optimizer, learning rate and human body. A season:
  1. training: every player plays `updates` rounds of PPO self-play at once (vmapped on the
     GPU), each against other players of the population or past champions;
  2. a round-robin tournament between all players (their best moves, no exploration noise),
     plus checks against the scripted bot and past champions;
  3. the off-season: the bottom of the table is replaced by copies of the top (network,
     optimizer and all), with a nudged learning rate and an inherited, slightly varied body.

Everything is saved in the same season format as `train.evolve`, so the Train and Watch
pages show it unchanged (config kind "evolution", engine "rl"). Tournaments are open-ended:
run more seasons whenever you like.

With --tactics (tennis, table tennis) players are tactics players (train.tactics): the network only plans
each shot and the hand-written body plays it.

Run:  uv run python -m train.league --name bad-league-1 --sport badminton --init runs/rl/bc-badminton.npz --seasons 50
      uv run python -m train.league --name tennis-rl-1 --sport tennis --tactics true --seasons 50
"""
import argparse
import json
import pickle
import time
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted, traits as tr
from sim.sports import SPORTS
from train import evolve, networks as nets, tactics as tac
from train.ppo import Config as PPOConfig, adam_init, make_rollout, make_update, reset_envs, stack_trees, summarize

RUNS = Path(__file__).resolve().parent.parent / "runs"


@dataclass
class LeagueConfig:
    sport: str = "badminton"
    name: str = ""
    seed: int = 0
    init: str = ""                 # warm-start policy (train.bc); empty = random networks
    pop: int = 16                  # players
    envs: int = 512                # training games per player at once
    rollout_len: int = 128
    updates: int = 40              # PPO updates per player per season
    lr: float = 1e-4               # starting learning rate (each player's drifts)
    groups: int = 4                # opponents per player per update
    hof_prob: float = 0.3          # chance an opponent is a past champion
    hof_size: int = 10
    shaping: float = 0.05          # bonus for a clean crossing of the net, fading out ...
    shaping_seasons: int = 5       # ... over the first seasons
    timeout_penalty: float = 0.3   # both players lose this much when a rally hits the time limit
    pg_warmup: int = 10            # value-only updates at the very start
    exploit: float = 0.25          # bottom share replaced by copies of the top share
    points: int = 11               # tournament matches: first to this many points
    max_steps: int = 4000
    eval_envs: int = 64
    tactics: bool = False          # tactics players: the network plans shots, the scripted body plays


FIXED = ("sport", "name", "seed", "init", "tactics")


def ppo_cfg(cfg: LeagueConfig):
    return PPOConfig(sport=cfg.sport, num_envs=cfg.envs, rollout_len=cfg.rollout_len, groups=cfg.groups,
                     lr=cfg.lr, traits=True, timeout_penalty=cfg.timeout_penalty)


def policy(params, obs):
    """A player's move in tournaments and the viewer: its mean action, no exploration noise."""
    return jnp.clip(nets.policy_mean(params, obs), -1.0, 1.0)


def load_player(run_dir: Path, season: int, pid: int):
    """Policy params of one saved player (for the viewer)."""
    meta = json.loads(evolve.season_path(run_dir, season, "json").read_text())
    i = meta["pop_order"].index(pid)
    with open(evolve.season_path(run_dir, season, "pkl"), "rb") as f:
        pop = pickle.load(f)
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x[i]), pop)


def take(tree, idx):
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def put(tree, idx, sub):
    return jax.tree_util.tree_map(lambda x, y: x.at[idx].set(y), tree, sub)


class League:
    def __init__(self, cfg: LeagueConfig, run_dir: Path):
        self.cfg, self.dir = cfg, run_dir
        state = run_dir / "state.pkl"
        if state.exists():
            with open(state, "rb") as f:
                s = pickle.load(f)
            self.__dict__.update({k: v for k, v in s.items() if k not in ("cfg", "dir")})
            self.params = jax.tree_util.tree_map(jnp.asarray, self.params)
            self.opt = jax.tree_util.tree_map(jnp.asarray, self.opt)
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = s["rng_state"]
            return
        rng = np.random.default_rng(cfg.seed)
        P = cfg.pop
        if cfg.tactics:
            base = nets.init_params(jax.random.PRNGKey(cfg.seed), tac.OBS_DIM, env.TACTIC_DIM)
        else:
            base = nets.load(cfg.init)[0] if cfg.init else nets.init_params(jax.random.PRNGKey(cfg.seed),
                                                                            env.OBS_DIM_TRAITS)
        self.params = stack_trees([base] * P)
        self.opt = stack_trees([adam_init(base)] * P)
        self.lr = np.full(P, cfg.lr, np.float32)
        self.bodies = tr.sample(rng, P)
        self.ids = np.arange(P)
        self.next_id = P
        self.born = np.zeros(P, int)
        self.parents = [[-1, -1] for _ in range(P)]
        self.roots = self.ids.copy()
        self.season = 0
        self.updates_done = 0
        self.hof = []                     # (season, id, params, body)
        self.rank = None
        self.rng = rng
        self.key = jax.random.PRNGKey(cfg.seed)

    def save(self):
        s = {k: v for k, v in self.__dict__.items() if k not in ("cfg", "dir", "rng")}
        s["params"] = jax.tree_util.tree_map(np.asarray, self.params)
        s["opt"] = jax.tree_util.tree_map(np.asarray, self.opt)
        s["key"] = np.asarray(self.key)
        s["hof"] = [(a, b, jax.tree_util.tree_map(np.asarray, p), body) for a, b, p, body in self.hof]
        s["rng_state"] = self.rng.bit_generator.state
        with open(self.dir / "state.pkl.tmp", "wb") as f:
            pickle.dump(s, f)
        (self.dir / "state.pkl.tmp").replace(self.dir / "state.pkl")

    def split(self):
        self.key, k = jax.random.split(self.key)
        return k


def play_seasons(cfg: LeagueConfig, run_dir: Path, seasons: int, log=print):
    sp = SPORTS[cfg.sport]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "seasons").mkdir(exist_ok=True)
    # shown by the site like an evolution tournament
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "kind": "evolution",
                                                     "engine": "tactics" if cfg.tactics else "rl",
                                                     "traits": True, "hidden": nets.HIDDEN[0]}, indent=2))
    L = League(cfg, run_dir)
    with open(run_dir / "segments.jsonl", "a") as f:
        f.write(json.dumps({"from": L.season + 1, "to": L.season + seasons, "config": asdict(cfg),
                            "started": time.strftime("%Y-%m-%d %H:%M"), "code": evolve.code_version()}) + "\n")
    P, E, G = cfg.pop, cfg.envs, cfg.groups
    pc = ppo_cfg(cfg)
    rollout = jax.jit(jax.vmap(tac.make_rollout(sp, pc) if cfg.tactics else make_rollout(sp, pc, jnp.zeros(0)),
                               in_axes=(0, 0, 0, 0, None)))
    update = jax.jit(jax.vmap(make_update(pc), in_axes=(0, 0, 0, 0, 0, None, 0)))
    set_bodies = jax.jit(jax.vmap(lambda st, b: st._replace(body=b)))
    ev = evolve.EvoConfig(sport=cfg.sport, points=cfg.points, max_steps=cfg.max_steps, traits=True)
    n_pairs = P * (P - 1) // 2
    actor = partial(tac.choose, noise=tac.NOISE[cfg.sport]) if cfg.tactics else policy
    match = evolve.make_runner(cfg.sport, n_pairs, ev, actor=actor, tactics=cfg.tactics)
    vs_bot = evolve.make_runner(cfg.sport, cfg.eval_envs, ev, vs_bot=True, actor=actor, tactics=cfg.tactics)
    vs_one = evolve.make_runner(cfg.sport, cfg.eval_envs, ev, actor=actor, tactics=cfg.tactics)
    wall0 = json.loads(evolve.season_path(run_dir, L.season, "json").read_text())["wall"] if L.season else 0.0
    t0 = time.time()

    # training states: per player E envs (bodies are set every update to who is playing)
    keys = jax.random.split(L.split(), P)
    states = jax.vmap(lambda k: reset_envs(sp, k, E))(keys)

    def env_bodies(opp_bodies):
        """(P, E, 2, DIM): each player's own body vs its opponents' (one per group)."""
        own = np.repeat(L.bodies[:, None, :], E, 1)
        opp = np.repeat(opp_bodies, E // G, 1)
        return jnp.asarray(np.stack([own, opp], 2))

    def tile(p, n):
        return jax.tree_util.tree_map(lambda x: jnp.repeat(x[None], n, 0), p)

    def share(sc):
        sc = np.asarray(sc)
        return float(sc[:, 0].sum() / max(sc.sum(), 1))

    for _ in range(seasons):
        if L.season > 0:
            off_season(L)
        L.season += 1
        season = L.season
        t_season = time.time()
        shaping = cfg.shaping * max(0.0, 1.0 - (season - 1) / max(cfg.shaping_seasons, 1))
        stats = []
        # ---- 1. training
        for u in range(cfg.updates):
            # opponents: other current players, sometimes a past champion
            pool_params, pool_bodies = [L.params], [L.bodies]
            hof = L.hof[-cfg.hof_size:]
            if hof:
                pool_params.append(stack_trees([jax.tree_util.tree_map(jnp.asarray, h[2]) for h in hof]))
                pool_bodies.append(np.stack([h[3] for h in hof]))
            pool = jax.tree_util.tree_map(lambda *x: jnp.concatenate(x), *pool_params)
            pbodies = np.concatenate(pool_bodies)
            opp = np.zeros((P, G), int)
            for i in range(P):
                for g in range(G):
                    if hof and L.rng.random() < cfg.hof_prob:
                        opp[i, g] = P + L.rng.integers(len(hof))
                    else:
                        j = L.rng.integers(P - 1)
                        opp[i, g] = j + (j >= i)
            opps = take(pool, jnp.asarray(opp))                       # (P, G, ...)
            states = set_bodies(states, env_bodies(pbodies[opp]))
            states, traj, last_v = rollout(L.params, opps, states, jax.random.split(L.split(), P), shaping)
            pg = 0.0 if L.updates_done < cfg.pg_warmup else 1.0
            L.params, L.opt, st = update(L.params, L.opt, traj, last_v, jax.random.split(L.split(), P), pg,
                                         jnp.asarray(L.lr))
            L.updates_done += 1
            if u == cfg.updates - 1:
                stats = [summarize({"info": jax.tree_util.tree_map(lambda x: x[i], traj["info"])}) for i in range(P)]
        jax.block_until_ready(L.params)
        t_train = time.time()

        # ---- 2. round-robin tournament (best moves, no noise)
        a, b = np.triu_indices(P, 1)
        sc, mstats = jax.tree_util.tree_map(np.asarray, match(take(L.params, a), take(L.params, b),
                                                              L.bodies[a][:, None], L.bodies[b][:, None], L.split()))
        wins, diff = np.zeros(P), np.zeros(P)
        res = np.sign(sc[:, 0] - sc[:, 1])
        np.add.at(wins, a, (res > 0) + 0.5 * (res == 0))
        np.add.at(wins, b, (res < 0) + 0.5 * (res == 0))
        np.add.at(diff, a, sc[:, 0] - sc[:, 1])
        np.add.at(diff, b, sc[:, 1] - sc[:, 0])
        L.rank = np.lexsort((-diff, -wins))
        rank_of = np.empty(P, int)
        rank_of[L.rank] = np.arange(P)
        champ = L.rank[0]
        champ_p = take(L.params, champ)
        n_e = cfg.eval_envs
        bot_body = tr.sample(np.random.default_rng(season), n_e)[:, None]     # the bot plays with human bodies too
        bot_rate = share(vs_bot(tile(champ_p, n_e), None, np.repeat(L.bodies[champ][None, None], n_e, 0), bot_body,
                                L.split())[0])
        top = L.rank[:max(1, P // 4)]
        topi = np.resize(top, n_e)
        top_rate = share(vs_bot(take(L.params, topi), None, L.bodies[topi][:, None], bot_body, L.split())[0])
        vs_hof = []
        for s_old, pid_old, p_old, b_old in L.hof[-cfg.hof_size:]:
            p_old = jax.tree_util.tree_map(jnp.asarray, p_old)
            vs_hof.append({"season": s_old, "id": int(pid_old),
                           "win": share(vs_one(tile(champ_p, n_e), tile(p_old, n_e),
                                               np.repeat(L.bodies[champ][None, None], n_e, 0),
                                               np.repeat(b_old[None, None], n_e, 0), L.split())[0])})
        L.hof.append((season, int(L.ids[champ]), jax.tree_util.tree_map(np.asarray, champ_p), L.bodies[champ].copy()))

        pts = float(max(mstats["points"].sum(), 1))
        shares = {}
        for r in L.roots:
            shares[int(r)] = shares.get(int(r), 0) + 1 / P
        biggest = sorted(shares.items(), key=lambda x: -x[1])[:8]
        tr_hits = float(np.mean([s["hits_per_point"] for s in stats])) if stats else 0.0
        row = {
            "season": season, "wall": round(wall0 + time.time() - t0, 1),
            "champion": {"id": int(L.ids[champ]), "name": evolve.player_name(int(L.ids[champ])),
                         "age": int(season - L.born[champ]), "score": float(wins[champ]),
                         "body": [[round(float(x), 4) for x in L.bodies[champ]]]},
            "champ_vs_bot": bot_rate,
            "champ_vs_hof": float(np.mean([h["win"] for h in vs_hof])) if vs_hof else None,
            "pop_vs_season1": None,
            "top10_vs_bot": top_rate,
            "hits_per_point": float(mstats["hits"].sum() / pts),
            "reasons": {n: float(mstats["reasons"].sum(0)[i] / pts) for i, n in enumerate(env.REASONS) if i},
            "diversity": float(np.std(np.concatenate([np.asarray(l).reshape(P, -1) for l in
                                                      jax.tree_util.tree_leaves(L.params["pi"])], 1), 0).mean()),
            "mean_age": float((season - L.born).mean()),
            "best_newcomer_rank": None,
            "lineages": {str(r): round(v, 4) for r, v in biggest},
            "lineage_names": {str(r): evolve.player_name(r) for r, _ in biggest},
            "cfg": {"pop": P, "rounds": P - 1, "points": cfg.points, "survive": 1 - cfg.exploit,
                    "newcomers": 0.0, "sigma": float(np.mean(L.lr)), "sigma_spread": 0.0, "crossover": 0.0},
            "mean_height": float(L.bodies[:, 0].mean()),
            "left_share": float((L.bodies[:, 2] < 0).mean()),
            "mean_reaction": float(L.bodies[:, 3].mean()),
            "top10_height": float(L.bodies[L.rank[:max(1, P // 4)], 0].mean()),
            "train_hits_per_point": tr_hits,
            "train_timeouts": float(np.mean([s["reasons"].get("timeout", 0) for s in stats])) if stats else None,
            "updates": L.updates_done,
            "mean_lr": float(np.mean(L.lr)),
        }
        players = [{"id": int(L.ids[i]), "name": evolve.player_name(int(L.ids[i])), "rank": int(rank_of[i]) + 1,
                    "score": float(wins[i]), "diff": float(diff[i]), "born": int(L.born[i]),
                    "parents": L.parents[i], "lineage": int(L.roots[i]), "lr": float(L.lr[i]),
                    "body": [[round(float(x), 4) for x in L.bodies[i]]]} for i in range(P)]
        with open(evolve.season_path(run_dir, season, "pkl"), "wb") as f:
            pickle.dump(jax.tree_util.tree_map(np.asarray, L.params), f)
        evolve.season_path(run_dir, season, "json").write_text(json.dumps(
            {**row, "vs_hof": vs_hof, "pop_order": [int(x) for x in L.ids],
             "players": sorted(players, key=lambda p: p["rank"])}))
        with open(run_dir / "evolution.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        L.save()
        log(f"[season {season}] champion {row['champion']['name']} vs_bot={bot_rate:.2f} top_vs_bot={top_rate:.2f} "
            f"hits/pt={row['hits_per_point']:.1f} train_timeouts={row['train_timeouts']} "
            f"train {t_train - t_season:.0f}s, tournament {time.time() - t_train:.0f}s")
    return run_dir


def off_season(L: League):
    """Bottom players are replaced by copies of top players with a nudged learning rate."""
    cfg, P = L.cfg, L.cfg.pop
    n = max(1, int(round(cfg.exploit * P)))
    top, bottom = L.rank[:n], L.rank[-n:]
    parents = L.rng.choice(top, n)
    L.params = put(L.params, jnp.asarray(bottom), take(L.params, jnp.asarray(parents)))
    L.opt = put(L.opt, jnp.asarray(bottom), take(L.opt, jnp.asarray(parents)))
    L.lr[bottom] = np.clip(L.lr[parents] * L.rng.choice([0.8, 1.25], n), 1e-5, 1e-3)
    L.bodies[bottom] = tr.inherit(L.rng, L.bodies[parents])
    new_ids = np.arange(L.next_id, L.next_id + n)
    L.next_id += n
    for k, (b, p) in enumerate(zip(bottom, parents)):
        L.parents[b] = [int(L.ids[p]), -1]
        L.roots[b] = L.roots[p]
        L.born[b] = L.season
        L.ids[b] = new_ids[k]


def resolve_config(name: str, overrides: dict) -> LeagueConfig:
    path = RUNS / name / "config.json"
    names = {f.name for f in fields(LeagueConfig)}
    if path.exists():
        cur = {k: v for k, v in json.loads(path.read_text()).items() if k in names}
        for k, v in overrides.items():
            if k in FIXED and v != cur.get(k):
                raise ValueError(f"{k} can't change once a tournament has started")
        return LeagueConfig(**{**cur, **overrides})
    return LeagueConfig(**{**asdict(LeagueConfig()), **overrides, "name": name})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", type=int, required=True)
    for f in fields(LeagueConfig):
        kind = (lambda x: x.lower() in ("1", "true", "yes")) if isinstance(f.default, bool) else type(f.default)
        p.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=None)
    a = vars(p.parse_args())
    seasons = a.pop("seasons")
    overrides = {k: v for k, v in a.items() if v is not None}
    cfg = resolve_config(overrides["name"], overrides)
    play_seasons(cfg, RUNS / cfg.name, seasons)


if __name__ == "__main__":
    main()
