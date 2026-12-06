"""Live match server: runs the JAX sim and streams 60 Hz frames to the viewer.

Run:  uv run python -m server.app        (ws://localhost:8777)

Protocol (JSON messages):
  server -> hello   {sports: {name: constants}, frame_dt}
  client -> match   {sport, agents?: [id, id]}        start a short match (no agents: an even pair)
  server -> match   {..., names, styles (in words), bodies, bots, ratings}
  client -> pull    {n}                               ask for the next n frames
  server -> frames  {frames: [...], events: [...]}

A frame is {t, b: ball xyz, bv: ball velocity, bs: spin, ph: phase,
            p: [[x, y, z, vx, vy, swing], [...]]} in the sim frame (z up, net at x=0).

Agent ids: "scripted" (the baseline bot), "rand/<sport>/<seed>" for a random bot or
"custom/<id>" for one made on the site (server/bots.py).
  client -> bots {}                                   bots made on the site
  client -> save_bot {bot} / delete_bot {id}          then bots {bots} goes to every viewer
  client -> bot {id, sport}                           any bot in full (to edit a copy of it)
  client -> tournaments {sport}                       the sport's tournaments, newest first
  client -> start_tournament {sport, entrants: [id]}  16 bots: these, then random ones
  client -> tournament {id}                           one in full; tournament {t} goes to every
                                                      viewer whenever one changes
  client -> delete_tournament {id}                    tournament_deleted {id, sport} goes to every viewer
  client -> replay {id, round, match}                 watch a tournament match (then pull)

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
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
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
from server import bots as B, custom, pool, tournament
from sim.team_sports import TEAM_SPORTS

RUNS = Path(__file__).resolve().parent.parent / "runs"
POST_POINT = 1.6      # seconds to keep simulating after a point before the next serve
POST_MATCH = 4.0


# how a style reads in words: (low end, high end) per trait; others read "low/high <trait>"
STYLE_WORDS = {
    "aggression": ("patient", "aggressive"), "power": ("soft hands", "big hitter"),
    "margin": ("paints the lines", "safe margins"), "touch": ("deep game", "touch player"),
    "width": ("down the middle", "wide angles"), "position": ("baseliner", "net rusher"),
    "pressing": ("sits back", "presses high"), "directness": ("patient build-up", "direct"),
    "shooting_range": ("shoots close", "shoots from range"), "line_height": ("deep line", "high line"),
    "dribbling": ("passes", "dribbles"), "serve_power": ("soft serves", "big serves"), "risk": ("safe", "risky"),
    "attack_power": ("shots and tips", "hard spikes"), "defense_depth": ("defends up", "defends deep"),
    "three_point": ("attacks the rim", "shoots threes"), "pace": ("slow", "fast"), "passing": ("isolation", "ball movement"),
    "def_pressure": ("sags off", "pressures"), "crash_boards": ("gets back", "crashes the boards"),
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


def player_label(bot):
    """How a player is shown: 'Name · age', a team by its name (None is the baseline bot)."""
    return "Baseline bot" if bot is None else B.label(bot)


class SportSim:
    """Jitted sim functions for one sport (compiled on first use)."""

    def __init__(self, sp):
        self.sp = sp
        self.step = jax.jit(partial(env.step, sp, collect_frames=True))
        self.start = jax.jit(lambda st, server, side: env._update_pred(sp, env.start_point(sp, st, server, side)))
        self.scripted = [jax.jit(partial(scripted.action, sp, i=i)) for i in (0, 1)]
        self.styled = [jax.jit(lambda st, key, style, i=i: scripted.action(sp, st, i, key, style)) for i in (0, 1)]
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
        self.bots = [None if a == "scripted" else B.resolve(RUNS, a, sport) for a in agent_ids]
        self.agents = [self._load(b) for b in self.bots]
        self.bodies = [a[2] for a in self.agents]
        self.styles = [style_words(scripted.STYLE, a[1]) if a[0] == "style" else None for a in self.agents]
        self.names = [player_label(b) for b in self.bots]
        self.clock = 0.0
        self._new_match()

    def _load(self, bot):
        """(kind, style, body): the baseline bot (with a random human body) or a bot."""
        if bot is None:
            return ("scripted", None, traits.sample(self.rng, 1)[0].tolist())
        return ("style", B.style(bot, self.sp.name), B.bodies(bot)[0].tolist())

    def match_info(self):
        """What the viewer needs to show this match (the match message, less its type)."""
        return {"sport": self.sp.name, "agents": self.agent_ids, "score": self.score.display(),
                "bodies": getattr(self, "bodies", None), "names": self.names, "styles": self.styles,
                "rosters": getattr(self, "rosters", None), "bots": self.bots}

    def _new_match(self):
        self.score = make_score(self.sp.name, short=True)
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
        for i, (kind, style, _) in enumerate(self.agents):
            ki = jax.random.fold_in(k, i)
            if over:
                a = jnp.zeros(env.ACT_DIM).at[3].set(-1.0)
            elif kind == "scripted":
                a = self.sim.scripted[i](self.st, key=ki)
            else:
                a = self.sim.styled[i](self.st, ki, style)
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
        self.bodies = jax.jit(partial(team_env.with_bodies, sp))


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
        if vel[0] * m > 3:
            return "shot"         # over on two
        return "set" if contact[2] > 1.8 else "bump set"
    return "dig" if incoming > 12 else "pass"


class TeamSession:
    def __init__(self, sport, agent_ids, seed=0):
        self.sim = get_team_sim(sport)
        self.sp = self.sim.sp
        self.key = jax.random.PRNGKey(seed)
        self.agent_ids = agent_ids
        self.bots = [None if a == "scripted" else B.resolve(RUNS, a, sport) for a in agent_ids]
        self.team_style = {t: B.style(b, sport) for t, b in enumerate(self.bots) if b is not None}
        # every player has a body: a bot's own, the baseline bot's sampled from the adult population
        rng = np.random.default_rng(seed)
        self.body = np.concatenate([traits.sample(rng, self.sp.n) if b is None else B.bodies(b)
                                    for b in self.bots]).astype(np.float32)
        names = team_scripted.STYLES[self.sp.kind]
        self.styles = [style_words(names, self.team_style[t]) if t in self.team_style else None for t in (0, 1)]
        self.names = [player_label(b) for b in self.bots]
        # each team's players by name (the baseline bot's are just numbered)
        self.rosters = [[p["name"] for p in b["players"]] if b is not None else None for b in self.bots]
        self.bodies = [_r(b) for b in self.body]
        self.clock = 0.0
        self._new_match()

    match_info = Session.match_info

    def _new_match(self):
        self.score = make_score(self.sp.name, short=True)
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
            elif t in self.team_style and int(self.st.phase) != team_env.OVER:
                out.append(self.sim.styled[t](self.st, kt, self.team_style[t]))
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
                        "speed": round(float(evs.launch_speed[k]), 2), "pos": _r(bp, 3), "vel": _r(bv, 2),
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


class Replay:
    """A saved tournament match, served like a live one."""

    def __init__(self, data):
        self.data = data
        self.i = 0

    def match_info(self):
        return {k: v for k, v in self.data.items() if k not in ("frames", "events")}

    def advance(self, n):
        fr = self.data["frames"][self.i:self.i + n]
        lo = self.data["frames"][self.i - 1]["t"] if self.i else -1.0
        self.i += len(fr)
        hi = fr[-1]["t"] if fr else lo
        return fr, [e for e in self.data["events"] if lo < e["t"] <= hi]


def even_pair(sport, rng=np.random):
    """Two random bots of about the same rating (from the sport's pool)."""
    p = pool.load(sport)
    if len(p) < 2:
        return [f"rand/{sport}/{rng.randint(1, 10**9)}" for _ in range(2)], [None, None]
    i = rng.randint(len(p))
    j = min(max(i + rng.choice([-3, -2, -1, 1, 2, 3]), 0), len(p) - 1)
    j = j if j != i else (i + 1 if i + 1 < len(p) else i - 1)
    return [p[i]["id"], p[j]["id"]], [p[i]["rating"], p[j]["rating"]]


VIEWERS = set()
DELETED = set()       # tournaments deleted while playing: they stop where they are
EXEC = None           # worker processes for tournament matches (started on the first tournament)
WORKERS = 8


def send_all(o):
    websockets.broadcast(VIEWERS, json.dumps(o))


async def run_tournament(t):
    """Play a tournament's remaining rounds, each round's matches at once; tell every viewer as
    matches finish."""
    global EXEC
    if EXEC is None:
        EXEC = ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn"))
    loop = asyncio.get_running_loop()
    for r, ms in enumerate(t["rounds"]):
        todo = [j for j, m in enumerate(ms) if m["winner"] is None]
        if t["id"] in DELETED:
            return
        if not todo:
            continue
        for j in todo:
            ms[j]["status"] = "playing"
        tournament.save(RUNS, t)
        send_all({"type": "tournament", "t": t})

        async def one(j):
            res = await loop.run_in_executor(EXEC, tournament.play, str(RUNS), t["sport"], ms[j]["ab"], ms[j]["seed"],
                                             str(tournament.replay_path(RUNS, t["id"], r, j)))
            return j, res
        for fut in asyncio.as_completed([one(j) for j in todo]):
            try:
                j, res = await fut
            except Exception as e:
                if t["id"] in DELETED:
                    return          # a broken match stops the tournament where it is
                t["status"] = "failed"
                t["error"] = f"{type(e).__name__}: {e}"
                tournament.save(RUNS, t)
                send_all({"type": "tournament", "t": t})
                raise
            if t["id"] in DELETED:
                return
            ms[j].update(winner=res["winner"], score=res["score"], status="done")
            tournament.save(RUNS, t)
            send_all({"type": "tournament", "t": t})
        tournament.advance(t, r)
    if t["id"] in DELETED:
        return
    tournament.save(RUNS, t)
    send_all({"type": "tournament", "t": t})


VIEWERS = set()


async def handle(ws):
    VIEWERS.add(ws)
    try:
        await serve(ws)
    finally:
        VIEWERS.discard(ws)


async def serve(ws):
    session = None
    await ws.send(json.dumps({
        "type": "hello",
        "sports": {k: v._asdict() for k, v in {**SPORTS, **TEAM_SPORTS}.items()},
        "frame_dt": env.DT * env.FRAME_EVERY,
    }))
    async for raw in ws:
        msg = json.loads(raw)
        kind = msg.get("type")
        try:
            if kind == "match":
                sport = msg["sport"]
                agents, ratings = (msg["agents"], [None, None]) if msg.get("agents") else even_pair(sport)
                make = TeamSession if sport in TEAM_SPORTS else Session
                session = make(sport, agents, seed=int(msg.get("seed", np.random.randint(2**31))))
                await ws.send(json.dumps({"type": "match", **session.match_info(), "ratings": ratings}))
            elif kind == "pull" and session is not None:
                frames, events = session.advance(int(msg.get("n", 60)))
                await ws.send(json.dumps({"type": "frames", "frames": frames, "events": events}))
            elif kind == "replay":
                tid, r, j = str(msg["id"]), int(msg["round"]), int(msg["match"])
                session = Replay(tournament.load_replay(tournament.replay_path(RUNS, tid, r, j)))
                m = tournament.load(RUNS, tid)
                await ws.send(json.dumps({"type": "match", **session.match_info(), "ratings": [None, None],
                                          "replay": {"id": tid, "round": r, "match": j,
                                                     "stage": m["round_names"][r]}}))
            elif kind == "bots":
                await ws.send(json.dumps({"type": "bots", "bots": custom.all_bots(RUNS)}))
            elif kind == "bot":
                await ws.send(json.dumps({"type": "bot", "bot": B.resolve(RUNS, str(msg["id"]), msg["sport"])}))
            elif kind in ("save_bot", "delete_bot"):
                if kind == "save_bot":
                    b = custom.save(RUNS, msg.get("bot", {}))
                    await ws.send(json.dumps({"type": "bot_saved", "bot": b}))
                else:
                    custom.delete(RUNS, str(msg.get("id", "")))
                send_all({"type": "bots", "bots": custom.all_bots(RUNS)})
            elif kind == "tournaments":
                await ws.send(json.dumps({"type": "tournaments", "sport": msg["sport"],
                                          "list": tournament.listing(RUNS, msg["sport"])}))
            elif kind == "tournament":
                await ws.send(json.dumps({"type": "tournament", "t": tournament.load(RUNS, str(msg["id"]))}))
            elif kind == "start_tournament":
                t = tournament.new(RUNS, msg["sport"], [str(x) for x in msg.get("entrants", [])])
                send_all({"type": "tournament", "t": t})
                asyncio.create_task(run_tournament(t))
            elif kind == "delete_tournament":
                tid = str(msg["id"])
                sport = tournament.load(RUNS, tid)["sport"]
                DELETED.add(tid)
                tournament.delete(RUNS, tid)
                send_all({"type": "tournament_deleted", "id": tid, "sport": sport})
        except ValueError as e:         # bad request from the dashboard: report it, keep the socket
            await ws.send(json.dumps({"type": "error", "message": str(e)}))
        except Exception as e:          # report to the viewer instead of dropping the socket
            await ws.send(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))
            raise


async def main(host="localhost", port=8777):
    async with websockets.serve(handle, host, port, max_size=2**24):
        print(f"sim server on ws://{host}:{port}")
        for f in (RUNS / "tournaments").glob("*/state.json"):        # finish any cut short by a restart
            t = json.loads(f.read_text())
            if t["status"] == "playing":
                asyncio.create_task(run_tournament(t))
        await asyncio.Future()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    asyncio.run(main(port=ap.parse_args().port))
