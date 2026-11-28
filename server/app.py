"""Live match server: runs the JAX sim and streams 60 Hz frames to the viewer.

Run:  uv run python -m server.app        (ws://localhost:8777)

Protocol (JSON messages):
  server -> hello   {sports: {name: constants}, agents: {sport: [ids]}, frame_dt}
  client -> match   {sport, agents: [id, id]}         start a new match
  client -> pull    {n}                               ask for the next n frames
  server -> frames  {frames: [...], events: [...]}
  client -> runs    {}                                training runs + metrics
  server -> runs    {runs: [{name, sport, meta, metrics: [...]}]}

A frame is {t, b: ball xyz, bv: ball velocity, bs: spin, ph: phase,
            p: [[x, y, z, vx, vy, swing], [...]]} in the sim frame (z up, net at x=0).
  client -> watch_runs {}                             follow runs: runs_delta every 2 s
  client -> start_run  {spec: {name, sport, seasons, settings...}} new tournament
  client -> continue_run {spec: {name, seasons, settings...}} / stop_run {name}
  client -> season {name, season}                     one season's standings and stats
  client -> delete_run {name}                         delete a paused tournament for good

Agent ids: "scripted", "random", "idle", "<run>/<checkpoint>" from runs/, or
"evo/<run>/<season>/<player id>" for an evolved player.

Team sports (soccer_3v3, volleyball, basketball; their constants carry "kind" and "n"):
the match agents are one id per team, the match message adds bodies ([[height, span, hand],
...] for all 2N players, team 0 first), frames list all 2N players (team 0 first) and add
hold (keeper holding the ball, or the basketball handler; -1 none), clk (match clock; soccer
and basketball) and, for basketball, sc (shot clock) and dr (the handler is dribbling). Hit
events add team and a kind used for labels and animation; extra events: tackle, post, wall
(soccer; basketball: rim and backboard), bounce (volleyball, basketball), net (basketball:
through the net).
"""
import asyncio
import json
from functools import partial
from pathlib import Path

import jax

# the viewer's single live match is fastest on the CPU; it leaves any GPU to the tournaments
jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp
import numpy as np
import websockets

from sim import env, scripted, traits, team_env, team_scripted
from sim.scoring import make_score
from sim.sports import SPORTS
from server import runs as runlib
from sim.team_sports import TEAM_SPORTS
from train import evolve, league, networks

RUNS = Path(__file__).resolve().parent.parent / "runs"
POST_POINT = 1.6      # seconds to keep simulating after a point before the next serve
POST_MATCH = 4.0
BUILTIN = ["scripted", "random", "idle"]


def list_agents():
    """Agent ids per sport, plus display labels for evolved players."""
    out = {name: list(BUILTIN) for name in {**SPORTS, **TEAM_SPORTS}}
    labels = {}
    for ck in sorted(RUNS.glob("*/ckpt_*.npz")):
        meta = json.loads(ck.with_suffix(".json").read_text())
        for sport in networks.meta_sports(meta):
            if sport in out:
                out[sport].append(f"{ck.parent.name}/{ck.stem}")
    # evolution: the latest season's top 5 and recent champions (id = evo/<run>/<season>/<player id>)
    for d, meta in runlib.evo_runs():
        seasons = runlib.evo_seasons(d)
        if not seasons:
            continue
        latest = runlib.evo_season(d, seasons[-1])
        picks = [(seasons[-1], p) for p in latest["players"][:5]]
        for s in reversed(seasons[-20:-1]):
            c = runlib.evo_season(d, s)["players"][0]
            picks.append((s, c))
        for s, p in picks:
            aid = f"evo/{d.name}/{s}/{p['id']}"
            out[meta["sport"]].append(aid)
            labels[aid] = f"{d.name} · season {s} #{p['rank']} {p['name']}"
    return out, labels


# how a style reads in words: (low end, high end) per trait; others read "low/high <trait>"
STYLE_WORDS = {
    "aggression": ("patient", "aggressive"), "power": ("soft hands", "big hitter"),
    "margin": ("paints the lines", "safe margins"), "touch": ("deep game", "touch player"),
    "width": ("down the middle", "wide angles"), "position": ("baseliner", "net rusher"),
}


def style_words(names, style, k=3):
    """The k most distinctive traits of a style, in words ('aggressive, net rusher')."""
    style = [float(x) for x in style]
    order = sorted(range(len(names)), key=lambda j: -abs(style[j] - 0.5))
    words = []
    for j in order[:k]:
        if abs(style[j] - 0.5) >= 0.15:
            lo, hi = STYLE_WORDS.get(names[j], (f"low {names[j].replace('_', ' ')}", f"high {names[j].replace('_', ' ')}"))
            words.append(hi if style[j] > 0.5 else lo)
    return ", ".join(words) or "all-rounder"


class SportSim:
    """Jitted sim functions for one sport (compiled on first use)."""

    def __init__(self, sp):
        self.sp = sp
        self.step = jax.jit(partial(env.step, sp, collect_frames=True))
        self.observe = jax.jit(partial(env.observe, sp))
        self.observe_traits = jax.jit(partial(env.observe, sp, traits=True))
        self.start = jax.jit(lambda st, server, side: env._update_pred(sp, env.start_point(sp, st, server, side)))
        self.scripted = [jax.jit(partial(scripted.action, sp, i=i)) for i in (0, 1)]
        self.styled = [jax.jit(lambda st, key, style, i=i: scripted.action(sp, st, i, key, style)) for i in (0, 1)]
        self.policy = jax.jit(lambda p, o, k: networks.sample_action(p, o, k))
        self.evo = jax.jit(evolve.act)
        self.rl = jax.jit(league.policy)
        self.predict = jax.jit(partial(env.predict_landing, sp))


_sims = {}


def get_sim(name):
    if name not in _sims:
        _sims[name] = SportSim(SPORTS[name])
    return _sims[name]


def classify(sp, i, contact, vel, spin, landing, serve, volley):
    """A human-readable label for a shot (for display only)."""
    m = 1.0 if i == 0 else -1.0
    speed = float(np.linalg.norm(vel))
    elev = float(np.degrees(np.arctan2(vel[2], np.hypot(vel[0], vel[1]))))
    depth = float(landing[0] * m)          # distance past the net
    near_net = abs(contact[0]) < 2.5
    if sp.name == "badminton":
        if serve:
            return "short serve" if depth < 3.5 else "long serve"
        if elev < -5:
            return "net kill" if near_net else ("smash" if speed > 35 else "drive")
        if depth < 2.8:
            return "net shot" if near_net else "drop"
        if elev > 25 and depth > 4.5:
            return "clear" if contact[2] > 1.7 else "lift"
        return "drive"
    if sp.name == "table_tennis":
        w = float(np.dot(spin, np.array([-vel[1], vel[0], 0.0]) / (np.hypot(vel[0], vel[1]) + 1e-9)))
        if serve:
            return "backspin serve" if w < -100 else ("topspin serve" if w > 100 else "serve")
        if volley:
            return "volley"                # struck before the bounce: obstruction, a lost point
        h = contact[2] - sp.table_z
        back = abs(contact[0]) - sp.half   # how far behind the end line it was met
        if speed > 16 and h > 0.3 and elev < 10:
            return "smash"
        if elev > 30 and back > 1.0:
            return "lob"
        if w < -150 and back > 0.8:
            return "chop"
        if w < -100:
            return "push"
        if w > 100 and back < -0.3 and speed < 12:
            return "flick"                 # attacked over the table
        if w > 450:
            return "loop"
        if w > 150:
            return "topspin"
        return "block" if back < 0.5 and speed < 12 else "drive"
    if serve:
        return "serve"
    if sp.name == "pickleball":
        soft = depth < sp.kitchen + 1.0 and speed < 12
        if volley:
            if contact[2] > 1.4 and elev < 0:
                return "smash"
            return "dink volley" if soft else "volley"
        if elev > 30 and depth > 4.0:
            return "lob"
        if soft:
            return "dink" if abs(contact[0]) < sp.kitchen + 1.0 else "drop"
        return "drive"
    w = float(np.dot(spin, np.array([-vel[1], vel[0], 0.0]) / (np.hypot(vel[0], vel[1]) + 1e-9)))
    base = "volley" if volley else ("lob" if elev > 22 else ("drop shot" if depth < 4.5 and speed < 22 else
                                    ("topspin" if w > 120 else ("slice" if w < -30 else "flat"))))
    return base


def _r(a, n=4):
    return [round(float(x), n) for x in np.asarray(a).ravel()]


class Session:
    def __init__(self, sport, agent_ids, seed=0):
        self.sim = get_sim(sport)
        self.sp = self.sim.sp
        self.key = jax.random.PRNGKey(seed)
        self.agent_ids = agent_ids
        self.rng = np.random.default_rng()
        self.agents = [self._load(a) for a in agent_ids]
        self.bodies = [a[4] for a in self.agents]
        self.styles = [style_words(scripted.STYLE, a[1]) if a[0] == "style" else None for a in self.agents]
        self.clock = 0.0
        self._new_match()

    def _load(self, aid):
        """(kind, params, extra inputs, sees its body, body)."""
        if aid in BUILTIN:
            # built-in players get a random human body
            return (aid, None, None, False, traits.sample(self.rng, 1)[0].tolist())
        if aid.startswith("evo/"):
            _, run, season, pid = aid.split("/")
            cfg = json.loads((RUNS / run / "config.json").read_text())
            if cfg["sport"] != self.sp.name:
                raise ValueError(f"{aid} plays a different sport")
            body = evolve.load_body(RUNS / run, int(season), int(pid))[0].tolist()
            if cfg.get("engine") == "style":
                return ("style", evolve.load_player(RUNS / run, int(season), int(pid))["s"], None, False, body)
            if cfg.get("engine") == "rl":
                return ("rl", league.load_player(RUNS / run, int(season), int(pid)), None, True, body)
            return ("evo", evolve.load_player(RUNS / run, int(season), int(pid)), None, cfg.get("traits", False), body)
        params, meta = networks.load(RUNS / f"{aid}.npz")
        sports = networks.meta_sports(meta)
        if self.sp.name not in sports:
            raise ValueError(f"{aid} was trained on {', '.join(sports)}")
        return ("policy", params, networks.sport_features(sports, self.sp.name), False, traits.DEFAULT.tolist())

    def _new_match(self):
        self.score = make_score(self.sp.name)
        self.key, k = jax.random.split(self.key)
        self.st = env.init_state(self.sp, k, server=self.score.server, side=self.score.side)
        self.st = env.with_bodies(self.st, self.bodies)
        self.st = self.sim.start(self.st, self.score.server, self.score.side)
        self.wait = 0.0
        self.bounced = False
        self.pending = [self._serve_event()]

    def _serve_event(self):
        return {"type": "serve", "t": self.clock, "server": int(self.st.server),
                "side": int(self.st.side), "attempt": int(self.st.attempt)}

    def _actions(self):
        self.key, k = jax.random.split(self.key)
        over = int(self.st.phase) == env.OVER
        acts = []
        obs = obs_t = None
        for i, (kind, params, extra, sees_body, _) in enumerate(self.agents):
            ki = jax.random.fold_in(k, i)
            if over or kind == "idle":
                a = jnp.zeros(env.ACT_DIM).at[3].set(-1.0)
            elif kind == "scripted":
                a = self.sim.scripted[i](self.st, key=ki)
            elif kind == "random":
                a = scripted.random_action(ki)
            elif kind == "style":
                a = self.sim.styled[i](self.st, ki, params)
            elif kind == "rl":
                obs_t = self.sim.observe_traits(self.st) if obs_t is None else obs_t
                a = self.sim.rl(params, obs_t[i])
            elif kind == "evo" and sees_body:
                obs_t = self.sim.observe_traits(self.st) if obs_t is None else obs_t
                a = self.sim.evo(params, obs_t[i])
            elif kind == "evo":
                obs = self.sim.observe(self.st) if obs is None else obs
                a = self.sim.evo(params, obs[i])
            else:
                obs = self.sim.observe(self.st) if obs is None else obs
                a = self.sim.policy(params, jnp.concatenate([obs[i], extra]), ki)
            acts.append(a)
        return jnp.stack(acts)

    def advance(self, n):
        frames, events = [], self.pending
        self.pending = []
        while len(frames) < n:
            if int(self.st.phase) == env.OVER:
                self.wait += env.DECISION_DT
                limit = POST_MATCH if self.score.winner is not None else POST_POINT
                if self.wait >= limit:
                    if self.score.winner is not None:
                        self._new_match()
                    else:
                        self.st = self.sim.start(self.st, self.score.server, self.score.side)
                        self.wait = 0.0
                        self.bounced = False
                    events.append(self._serve_event() if not self.pending else self.pending.pop())
            prev_phase = int(self.st.phase)
            self.st, _, (fr, evs) = self.sim.step(self.st, self._actions())
            fr = jax.tree_util.tree_map(np.asarray, fr)
            evs = jax.tree_util.tree_map(np.asarray, evs)
            pred = np.asarray(self.st.pred)
            for k in range(env.SUBSTEPS):
                self.clock += env.DT
                t = round(self.clock, 5)
                bp, bv, bs, pp, pv, pz, sw, ph = (x[k] for x in fr)
                for i in (0, 1):
                    if evs.hit[k][i]:
                        serve = bool(evs.serve[k])
                        x, y, _, _ = (np.asarray(v) for v in self.sim.predict(bp, bv, bs))
                        events.append({
                            "type": "hit", "t": t, "player": i, "serve": serve,
                            "speed": round(float(evs.launch_speed[k]), 2), "pos": _r(bp, 3),
                            "landing": _r([x, y], 3),
                            "kind": classify(self.sp, i, bp, bv, bs, (x, y), serve,
                                             volley=not serve and not self.bounced and not self.sp.floor_stops),
                        })
                        self.bounced = False
                if evs.bounce[k]:
                    self.bounced = True
                    inside = abs(bp[0]) <= self.sp.half and abs(bp[1]) <= self.sp.hw and bp[2] > self.sp.table_z
                    events.append({"type": "bounce", "t": t, "pos": _r(bp, 3), "in": bool(inside)})
                for name in ("net", "cord", "fault", "let"):
                    if getattr(evs, name)[k]:
                        events.append({"type": name, "t": t, "pos": _r(bp, 3)})
                if evs.point_end[k]:
                    w = int(self.st.winner)
                    self.score.point(w)
                    events.append({"type": "point", "t": t, "winner": w,
                                   "reason": env.REASONS[int(self.st.reason)],
                                   "score": self.score.display()})
                    if self.score.winner is not None:
                        events.append({"type": "match_over", "t": t, "winner": self.score.winner})
                    self.wait = 0.0
                if (k + 1) % env.FRAME_EVERY == 0:
                    frames.append({
                        "t": t, "b": _r(bp), "bv": _r(bv, 3), "bs": _r(bs, 2), "ph": int(ph),
                        "p": [_r([pp[i][0], pp[i][1], pz[i], pv[i][0], pv[i][1], sw[i]]) for i in (0, 1)],
                        "pred": _r(pred, 3),
                    })
            if prev_phase == env.PAUSE and int(self.st.phase) == env.SERVE:
                events.append(self._serve_event())
        return frames, events


class TeamSim:
    """Jitted team-sport functions (compiled on first use)."""

    def __init__(self, sp):
        self.sp = sp
        self.step = jax.jit(partial(team_env.step, sp, collect_frames=True))
        self.init = jax.jit(lambda k: team_env.init_state(sp, k))
        self.next = jax.jit(partial(team_env.next_point, sp))
        self.start = jax.jit(partial(team_env.start_point, sp))
        self.scripted = [jax.jit(partial(team_scripted.team_action, sp, team=t)) for t in (0, 1)]
        self.styled = [jax.jit(lambda st, key, style, t=t: team_scripted.team_action(sp, st, t, key, style))
                       for t in (0, 1)]
        self.observe = jax.jit(partial(team_env.observe, sp), static_argnames="traits")
        self.bodies = jax.jit(partial(team_env.with_bodies, sp))
        # an evolved team: one genome drives every player of the team
        self.evo = jax.jit(jax.vmap(evolve.act, in_axes=(None, 0)))


_team_sims = {}


def get_team_sim(name):
    if name not in _team_sims:
        _team_sims[name] = TeamSim(TEAM_SPORTS[name])
    return _team_sims[name]


def classify_team(sp, team, contact, vel, pz, n_touch, incoming, ev):
    """A label for a team-sport contact; the viewer also picks the animation from it."""
    speed = float(np.linalg.norm(vel))
    m = 1.0 if team == 0 else -1.0
    if sp.kind == "basketball":
        if ev["steal"]:
            return "steal"
        if ev["block"]:
            return "block"
        if ev["shot"]:
            if np.hypot(contact[0] - sp.basket_x, contact[1]) < 1.8:
                return "layup"
            return "jump shot" if pz > 0.1 else "set shot"
        if ev["catch"]:
            return ev["after"]
        elev = np.degrees(np.arctan2(vel[2], np.hypot(vel[0], vel[1])))
        return "bounce pass" if elev < -8 else ("lob pass" if elev > 25 else "pass")
    if sp.kind == "soccer":
        if ev["catch"]:
            return "save" if incoming > 8 else "catch"
        if ev["release"]:
            return "throw"
        if ev["tackle"]:
            return "tackle"
        if contact[2] > 1.2:
            return "header"
        if speed < 4.5:
            return "touch"
        vx, vy = vel[0] * m, vel[1] * m
        x, y = contact[0] * m, contact[1] * m
        if vx > 1 and speed > 12 and abs(y + vy * (sp.half - x) / vx) < sp.goal_w / 2 + 0.5:
            return "shot"
        elev = np.degrees(np.arctan2(vel[2], np.hypot(vel[0], vel[1])))
        return "chip" if elev > 20 else ("clearance" if speed > 17 else "pass")
    if ev["serve"]:
        return "jump serve" if pz > 0.1 else "float serve"
    if ev["block"]:
        return "block"
    air = pz > 0.05
    if n_touch == 3 or air:
        return ("spike" if speed > 13 else "shot") if air else "free ball"
    if n_touch == 2:
        return "set" if contact[2] > 1.8 else "bump set"
    return "dig" if incoming > 12 else "pass"


class TeamSession:
    def __init__(self, sport, agent_ids, seed=0):
        self.sim = get_team_sim(sport)
        self.sp = self.sim.sp
        self.key = jax.random.PRNGKey(seed)
        self.agent_ids = agent_ids
        self.genomes = {}
        self.styles = {}            # style-tournament team -> its style
        self.traits = {}            # evolved team -> whether its tournament's players see bodies
        # every player has a body: an evolved team's from its season file, the others sampled
        # from the adult population with this match's seed (team 0's players first)
        rng = np.random.default_rng(seed)
        team_bodies = []
        for t, a in enumerate(agent_ids):
            if a.startswith("evo/"):
                _, run, season, pid = a.split("/")
                cfg = json.loads((RUNS / run / "config.json").read_text())
                if cfg["sport"] != sport:
                    raise ValueError(f"{a} plays a different sport")
                g = evolve.load_player(RUNS / run, int(season), int(pid))
                if cfg.get("engine") == "style":
                    self.styles[t] = g["s"]
                else:
                    self.genomes[t] = g
                self.traits[t] = bool(cfg.get("traits", False))
                team_bodies.append(evolve.load_body(RUNS / run, int(season), int(pid), self.sp.n))
            elif a not in BUILTIN:
                raise ValueError(f"unknown agent {a}")
            else:
                team_bodies.append(traits.sample(rng, self.sp.n))
        self.body = np.concatenate(team_bodies).astype(np.float32)
        names = team_scripted.STYLES[self.sp.kind] if self.styles else ()
        self.style_text = [style_words(names, self.styles[t]) if t in self.styles else None for t in (0, 1)]
        self.bodies = [_r(b) for b in self.body]
        self.clock = 0.0
        self._new_match()

    def _new_match(self):
        self.score = make_score(self.sp.name)
        self.key, k = jax.random.split(self.key)
        self.st = self.sim.bodies(self.sim.init(k), self.body)
        self.wait = 0.0
        self._rally_reset()
        self.pending = [self._serve_event()]

    def _rally_reset(self):
        self.seq = (-1, 0)          # (team of the last touch, its consecutive touches)
        self.bv_prev = np.zeros(3)
        self.lunge = {}             # player -> time its tackle started
        self.thrown = (None, -1)    # basketball: the last shot or pass in the air ("shot"/"pass", team)

    def _serve_event(self):
        return {"type": "serve", "t": self.clock, "server": int(self.st.kick_team),
                "player": int(self.st.server), "side": 1, "attempt": 0}

    def _actions(self):
        self.key, k = jax.random.split(self.key)
        out = []
        for t, aid in enumerate(self.agent_ids):
            kt = jax.random.fold_in(k, t)
            if aid == "scripted" and int(self.st.phase) != team_env.OVER:
                out.append(self.sim.scripted[t](self.st, key=kt))
            elif aid == "random":
                out.append(team_scripted.random_action(self.sp, kt))
            elif t in self.styles and int(self.st.phase) != team_env.OVER:
                out.append(self.sim.styled[t](self.st, kt, self.styles[t]))
            elif t in self.genomes and int(self.st.phase) != team_env.OVER:
                N = self.sp.n
                obs = self.sim.observe(self.st, traits=self.traits[t])
                out.append(self.sim.evo(self.genomes[t], obs[t * N:(t + 1) * N]))
            else:
                out.append(team_scripted.idle_action(self.sp))
        return jnp.concatenate(out)

    def advance(self, n):
        sp = self.sp
        N, P = sp.n, 2 * sp.n
        frames, events = [], self.pending
        self.pending = []
        while len(frames) < n:
            if int(self.st.phase) == team_env.OVER:
                self.wait += env.DECISION_DT
                limit = POST_MATCH if self.score.winner is not None else POST_POINT
                if self.wait >= limit:
                    if self.score.winner is not None:
                        self._new_match()
                        events.append(self.pending.pop())
                    else:
                        new_set = getattr(self.score, "new_set", False)
                        self.st = self.sim.start(self.st, self.score.set_first) if new_set else self.sim.next(self.st)
                        self.wait = 0.0
                        self._rally_reset()
                        events.append(self._serve_event())
            holder_before = int(self.st.holder)
            self.st, _, (fr, evs) = self.sim.step(self.st, self._actions())
            fr = jax.tree_util.tree_map(np.asarray, fr)
            evs = jax.tree_util.tree_map(np.asarray, evs)
            pred = np.asarray(self.st.pred)
            for k in range(env.SUBSTEPS):
                self.clock += env.DT
                t = round(self.clock, 5)
                bp, bv, pp, pv, pz, ptouch, ph, hold = (x[k] for x in fr)
                for i in np.flatnonzero(evs.tackle[k]):
                    self.lunge[int(i)] = t
                    events.append({"type": "tackle", "t": t, "player": int(i), "pos": _r(bp, 3)})
                for i in np.flatnonzero(evs.touch[k]):
                    team = int(i) // N
                    last_team, cnt = self.seq
                    serve = bool(evs.serve[k])
                    self.seq = (team, 3 if serve else (cnt + 1 if last_team == team else 1))
                    flags = {"serve": serve, "block": bool(evs.block[k][i]), "catch": bool(evs.catch[k][i]),
                             "tackle": t - self.lunge.get(int(i), -9.0) < team_env.TACKLE_LUNGE + 0.01,
                             "release": holder_before == i and int(hold) < 0,
                             "shot": bool(evs.shot[k][i]), "steal": bool(evs.steal[k][i])}
                    if sp.kind == "basketball":
                        what, by = self.thrown
                        flags["after"] = ("rebound" if what == "shot" else
                                          "steal" if what == "pass" and by != team else "catch")
                        if flags["catch"] or flags["steal"]:
                            self.thrown = (None, -1)
                        elif not flags["block"]:
                            self.thrown = ("shot" if flags["shot"] else "pass", team)
                    incoming = float(np.linalg.norm(self.bv_prev))
                    events.append({
                        "type": "hit", "t": t, "player": int(i), "team": team, "serve": serve,
                        "speed": round(float(evs.launch_speed[k]), 2), "pos": _r(bp, 3),
                        "kind": classify_team(sp, team, bp, bv, float(pz[i]), self.seq[1], incoming, flags),
                    })
                    if flags["release"]:
                        holder_before = -1
                if int(hold) >= 0:
                    holder_before = int(hold)
                self.bv_prev = bv
                if evs.bounce[k] and sp.kind in ("volleyball", "basketball"):
                    inside = abs(bp[0]) <= sp.half and abs(bp[1]) <= sp.hw
                    events.append({"type": "bounce", "t": t, "pos": _r(bp, 3), "in": bool(inside)})
                for name in ("net", "post", "wall"):
                    if getattr(evs, name)[k]:
                        events.append({"type": name, "t": t, "pos": _r(bp, 3)})
                if evs.point_end[k]:
                    w = int(self.st.winner)
                    reason = team_env.REASONS[int(self.st.reason)]
                    self.score.point(w, reason)
                    events.append({"type": "point", "t": t, "winner": w, "reason": reason,
                                   "score": self.score.display()})
                    if self.score.winner is not None:
                        events.append({"type": "match_over", "t": t, "winner": self.score.winner})
                    self.wait = 0.0
                if (k + 1) % env.FRAME_EVERY == 0:
                    f = {"t": t, "b": _r(bp), "bv": _r(bv, 3), "bs": [0, 0, 0], "ph": int(ph),
                         "p": [_r([pp[i][0], pp[i][1], pz[i], pv[i][0], pv[i][1], ptouch[i]]) for i in range(P)],
                         "pred": _r(pred, 3), "hold": int(hold)}
                    if sp.kind in ("soccer", "basketball"):
                        f["clk"] = round(float(self.st.clock), 2)
                    if sp.kind == "basketball":
                        f["sc"] = round(float(self.st.shot_clock), 2)
                        f["dr"] = bool(int(hold) >= 0 and not self.st.bb_hold)
                    frames.append(f)
        return frames, events


async def handle(ws):
    session = None
    watcher = None
    agents, labels = list_agents()
    await ws.send(json.dumps({
        "type": "hello",
        "sports": {k: v._asdict() for k, v in {**SPORTS, **TEAM_SPORTS}.items()},
        "agents": agents,
        "labels": labels,
        "frame_dt": env.DT * env.FRAME_EVERY,
    }))
    async for raw in ws:
        msg = json.loads(raw)
        kind = msg.get("type")
        try:
            if kind == "match":
                make = TeamSession if msg["sport"] in TEAM_SPORTS else Session
                session = make(msg["sport"], msg["agents"], seed=int(msg.get("seed", 0)))
                await ws.send(json.dumps({"type": "match", "sport": msg["sport"], "agents": msg["agents"],
                                          "score": session.score.display(),
                                          "bodies": getattr(session, "bodies", None),
                                          "styles": getattr(session, "styles", None) or getattr(session, "style_text", None)}))
            elif kind == "pull" and session is not None:
                frames, events = session.advance(int(msg.get("n", 60)))
                await ws.send(json.dumps({"type": "frames", "frames": frames, "events": events}))
            elif kind == "agents":
                agents, labels = list_agents()
                await ws.send(json.dumps({"type": "agents", "agents": agents, "labels": labels}))
            elif kind == "runs":
                await ws.send(json.dumps({"type": "runs", "runs": runlib.list_runs(),
                                          "comparisons": runlib.list_comparisons()}))
            elif kind == "watch_runs":
                # follow runs live: full list once, then new rows and status changes every 2 s
                if watcher is None:
                    watcher = asyncio.create_task(follow_runs(ws))
            elif kind == "start_run":
                name = runlib.start_run(msg.get("spec", {}))
                await ws.send(json.dumps({"type": "run_started", "name": name}))
            elif kind == "season":
                data = runlib.season_detail(str(msg.get("name", "")), int(msg.get("season", 0)))
                await ws.send(json.dumps({"type": "season", "name": msg["name"], "season": data["season"], "data": data}))
            elif kind == "continue_run":
                name = runlib.continue_run(msg.get("spec", {}))
                await ws.send(json.dumps({"type": "run_started", "name": name}))
            elif kind == "delete_run":
                runlib.delete_run(str(msg.get("name", "")))
                await ws.send(json.dumps({"type": "run_deleted", "name": msg.get("name")}))
            elif kind == "stop_run":
                n = runlib.stop_run(str(msg.get("name", "")))
                await ws.send(json.dumps({"type": "run_stopped", "name": msg.get("name"), "processes": n}))
        except ValueError as e:         # bad request from the dashboard: report it, keep the socket
            await ws.send(json.dumps({"type": "error", "message": str(e)}))
        except Exception as e:          # report to the viewer instead of dropping the socket
            await ws.send(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))
            raise
    if watcher is not None:
        watcher.cancel()


async def follow_runs(ws):
    seen = {}
    while True:
        changes = await asyncio.to_thread(runlib.deltas, seen)
        if changes:
            await ws.send(json.dumps({"type": "runs_delta", "runs": changes,
                                      "comparisons": runlib.list_comparisons()}))
        await asyncio.sleep(2.0)


async def main(host="localhost", port=8777):
    async with websockets.serve(handle, host, port, max_size=2**24):
        print(f"sim server on ws://{host}:{port}")
        await asyncio.Future()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    asyncio.run(main(port=ap.parse_args().port))
