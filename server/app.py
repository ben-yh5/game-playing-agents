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
  client -> start_run  {spec: {kind, sports, name, ...}} / stop_run {name}

Agent ids: "scripted", "random", "idle", "<run>/<checkpoint>" from runs/, or
"evo/<run>/<season>/<player id>" for an evolved player.
"""
import asyncio
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import websockets

from sim import env, scripted
from sim.scoring import make_score
from sim.sports import SPORTS
from server import runs as runlib
from train import evolve, networks

RUNS = Path(__file__).resolve().parent.parent / "runs"
POST_POINT = 1.6      # seconds to keep simulating after a point before the next serve
POST_MATCH = 4.0
BUILTIN = ["scripted", "random", "idle"]


def list_agents():
    """Agent ids per sport, plus display labels for evolved players."""
    out = {name: list(BUILTIN) for name in SPORTS}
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


class SportSim:
    """Jitted sim functions for one sport (compiled on first use)."""

    def __init__(self, sp):
        self.sp = sp
        self.step = jax.jit(partial(env.step, sp, collect_frames=True))
        self.observe = jax.jit(partial(env.observe, sp))
        self.start = jax.jit(lambda st, server, side: env._update_pred(sp, env.start_point(sp, st, server, side)))
        self.scripted = [jax.jit(partial(scripted.action, sp, i=i)) for i in (0, 1)]
        self.policy = jax.jit(lambda p, o, k: networks.sample_action(p, o, k))
        self.evo = jax.jit(evolve.act)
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
        self.agents = [self._load(a) for a in agent_ids]
        self.clock = 0.0
        self._new_match()

    def _load(self, aid):
        if aid in BUILTIN:
            return (aid, None, None)
        if aid.startswith("evo/"):
            _, run, season, pid = aid.split("/")
            if json.loads((RUNS / run / "config.json").read_text())["sport"] != self.sp.name:
                raise ValueError(f"{aid} plays a different sport")
            return ("evo", evolve.load_player(RUNS / run, int(season), int(pid)), None)
        params, meta = networks.load(RUNS / f"{aid}.npz")
        sports = networks.meta_sports(meta)
        if self.sp.name not in sports:
            raise ValueError(f"{aid} was trained on {', '.join(sports)}")
        return ("policy", params, networks.sport_features(sports, self.sp.name))

    def _new_match(self):
        self.score = make_score(self.sp.name)
        self.key, k = jax.random.split(self.key)
        self.st = env.init_state(self.sp, k, server=self.score.server, side=self.score.side)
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
        obs = None
        for i, (kind, params, extra) in enumerate(self.agents):
            ki = jax.random.fold_in(k, i)
            if over or kind == "idle":
                a = jnp.zeros(env.ACT_DIM).at[3].set(-1.0)
            elif kind == "scripted":
                a = self.sim.scripted[i](self.st, key=ki)
            elif kind == "random":
                a = scripted.random_action(ki)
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


async def handle(ws):
    session = None
    watcher = None
    agents, labels = list_agents()
    await ws.send(json.dumps({
        "type": "hello",
        "sports": {k: v._asdict() for k, v in SPORTS.items()},
        "agents": agents,
        "labels": labels,
        "frame_dt": env.DT * env.FRAME_EVERY,
    }))
    async for raw in ws:
        msg = json.loads(raw)
        kind = msg.get("type")
        try:
            if kind == "match":
                session = Session(msg["sport"], msg["agents"], seed=int(msg.get("seed", 0)))
                await ws.send(json.dumps({"type": "match", "sport": msg["sport"], "agents": msg["agents"],
                                          "score": session.score.display()}))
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
