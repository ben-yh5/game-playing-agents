"""Knockout tournaments: 16 bots, seeded by rating, four rounds of short matches.

The entrants are the bots the user picked, then random bots from the sport's rated pool. Each
round's matches are played at once in worker processes (the same Session the live view uses,
much faster than real time), and every match's frames and events are saved, so a replay is
exactly the match that was played. A tournament lives in runs/tournaments/<id>/: state.json and
r<round>-<match>.json.gz.
"""
import gzip
import json
import secrets
import shutil
import time
from pathlib import Path

import numpy as np

from server import bots as B, pool

SIZE = 16
ROUNDS = 4
# bracket order of the seeds, so 1 and 2 can only meet in the final
SEEDING = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
ROUND_NAMES = ["Round of 16", "Quarterfinals", "Semifinals", "Final"]
MAX_SECONDS = 1800.0           # of play: a match that somehow never ends is cut off (and not saved)
TAIL = 2.0                     # seconds of play kept after the winning point


def folder(runs: Path, tid: str) -> Path:
    return Path(runs) / "tournaments" / tid


def save(runs: Path, t: dict):
    f = folder(runs, t["id"])
    f.mkdir(parents=True, exist_ok=True)
    (f / "state.json").write_text(json.dumps(t))


def load(runs: Path, tid: str) -> dict:
    return json.loads((folder(runs, tid) / "state.json").read_text())


def delete(runs: Path, tid: str):
    """Remove a tournament and its replays."""
    f = folder(runs, tid)
    if f.parent != Path(runs) / "tournaments" or not (f / "state.json").exists():
        raise ValueError(f"no tournament {tid}")
    shutil.rmtree(f)


def listing(runs: Path, sport: str) -> list:
    out = []
    for f in sorted((Path(runs) / "tournaments").glob("*/state.json"), reverse=True):
        t = json.loads(f.read_text())
        if t["sport"] == sport:
            out.append(summary(t))
    return sorted(out, key=lambda t: -t["created"])


def summary(t: dict) -> dict:
    champ = t["rounds"][-1][0]
    win = None if champ["winner"] is None else champ["ab"][champ["winner"]]
    return {"id": t["id"], "sport": t["sport"], "created": t["created"], "status": t["status"],
            "champion": next((e["name"] for e in t["entrants"] if e["id"] == win), None)}


def new(runs: Path, sport: str, picked: list, seed=None) -> dict:
    """A tournament of the picked bots (ids, at most 16) filled up with random bots from the pool."""
    if len(set(picked)) != len(picked) or len(picked) > SIZE:
        raise ValueError(f"pick up to {SIZE} different bots")
    rng = np.random.default_rng(seed)
    rated = {r["id"]: r["rating"] for r in pool.load(sport)}
    spare = [i for i in rated if i not in picked]
    while len(spare) < SIZE:                  # no pool yet: unrated random bots
        spare.append(f"rand/{sport}/{int(rng.integers(1, 10**9))}")
    ids = list(picked) + [str(x) for x in rng.choice(spare, SIZE - len(picked), replace=False)]
    bots = [B.resolve(runs, i, sport) for i in ids]
    entrants = sorted(({"id": i, "name": b["name"], "rating": rated.get(i)} for i, b in zip(ids, bots)),
                      key=lambda e: -(e["rating"] or 1500))
    for k, e in enumerate(entrants):
        e["seed"] = k + 1
    by_seed = {e["seed"]: e["id"] for e in entrants}
    order = [by_seed[s] for s in SEEDING]
    rounds = [[{"ab": [order[2 * j], order[2 * j + 1]] if r == 0 else [None, None], "winner": None,
                "score": None, "status": "waiting", "seed": int(rng.integers(2**31))}
               for j in range(SIZE >> (r + 1))] for r in range(ROUNDS)]
    t = {"id": time.strftime("%m%d-%H%M%S") + "-" + secrets.token_hex(2), "sport": sport, "created": time.time(),
         "status": "playing", "entrants": entrants, "rounds": rounds, "round_names": ROUND_NAMES}
    save(runs, t)
    return t


def advance(t: dict, r: int):
    """Fill round r + 1 from round r's winners."""
    if r + 1 < ROUNDS:
        for j, m in enumerate(t["rounds"][r]):
            t["rounds"][r + 1][j // 2]["ab"][j % 2] = m["ab"][m["winner"]]
    else:
        t["status"] = "done"


def replay_path(runs: Path, tid: str, r: int, j: int) -> Path:
    return folder(runs, tid) / f"r{r}-{j}.json.gz"


def play(runs: str, sport: str, ab: list, seed: int, out: str) -> dict:
    """Play one match to the end (in a worker process); save its replay; the winner (0/1) and score."""
    from server import app
    app.RUNS = Path(runs)
    make = app.TeamSession if B.is_team(sport) else app.Session
    s = make(sport, list(ab), seed=seed)
    head = s.match_info()
    frames, events, end = [], [], None
    while True:
        fr, ev = s.advance(600)
        frames += fr
        events += ev
        over = [e for e in ev if e["type"] == "match_over"]
        if over and end is None:
            end = over[0]["t"]
        if end is not None and frames[-1]["t"] >= end + TAIL:
            break
        if frames[-1]["t"] - frames[0]["t"] > MAX_SECONDS:
            raise RuntimeError(f"{sport} match {ab} did not finish")
    frames = [f for f in frames if f["t"] <= end + TAIL]
    events = [e for e in events if e["t"] <= end + TAIL]
    winner = next(e["winner"] for e in events if e["type"] == "match_over")
    result = tally(sport, [e for e in events if e["type"] == "point"])
    with gzip.open(out, "wt") as f:
        json.dump({**head, "result": result, "frames": frames, "events": events}, f)
    return {"winner": winner, "score": result}


def tally(sport: str, points: list) -> list:
    """The match's score in a line per side: points won in a one-game (one-set) match, games in
    tennis, goals or basketball points."""
    if sport in ("soccer_3v3", "basketball"):
        return [int(x) for x in points[-1]["score"]["points"]]
    if sport == "tennis":
        games, prev = [0, 0], {"games": [0, 0], "sets": [0, 0]}
        for p in points:
            sc = p["score"]
            for i in (0, 1):
                if sc["games"][i] > prev["games"][i] or sc["sets"][i] > prev["sets"][i]:
                    games[i] += 1
            prev = sc
        return games
    return [sum(p["winner"] == i for p in points) for i in (0, 1)]


def load_replay(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)
