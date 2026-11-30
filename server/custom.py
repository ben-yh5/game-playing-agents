"""Players made on the site: a name, an age, a body and a playing style (scripted.STYLE).

One player plays any racket sport (a style means the same in each). The age is part of who they
are and never changes. They are kept in <runs>/players.json.
"""
import json
import secrets
from pathlib import Path

import numpy as np

from sim import scripted, traits as tr

# the body a player can be given: about the adult range of each trait (traits.py)
BODY = {"height": (1.40, 2.20), "reaction": tr.REACTION[2:], "misread": tr.MISREAD[2:], "fatigue": tr.FATIGUE[2:]}
SPAN = (0.9, 1.1)          # arm span over height
AGE = (12, 80)


def _file(runs: Path):
    return Path(runs) / "players.json"


def all_players(runs: Path) -> list:
    f = _file(runs)
    return json.loads(f.read_text()) if f.exists() else []


def get(runs: Path, pid: str) -> dict:
    p = next((p for p in all_players(runs) if p["id"] == pid), None)
    if p is None:
        raise ValueError(f"no player {pid}")
    return p


def _in(name, x, lo, hi):
    x = float(x)
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return x


def check(p: dict) -> dict:
    """The player's fields, checked; raises ValueError naming the first bad one."""
    name = str(p.get("name", "")).strip()
    if not 1 <= len(name) <= 24:
        raise ValueError("a player needs a name of 1 to 24 characters")
    b = p.get("body", {})
    body = {k: _in(k, b.get(k, -1), *r) for k, r in BODY.items()}
    body["span"] = _in("arm span", b.get("span", 0), SPAN[0] * body["height"], SPAN[1] * body["height"])
    if b.get("hand") not in (-1, 1):
        raise ValueError("hand must be -1 (left) or 1 (right)")
    body["hand"] = int(b["hand"])
    s = p.get("style", {})
    if set(s) != set(scripted.STYLE):
        raise ValueError(f"a style sets {', '.join(scripted.STYLE)}")
    return {"name": name, "age": int(_in("age", p.get("age", 0), *AGE)), "body": body,
            "style": {k: _in(k, s[k], 0.0, 1.0) for k in scripted.STYLE}}


def save(runs: Path, p: dict) -> dict:
    """Add a player (or replace the one with its id); returns it with its id."""
    players = all_players(runs)
    pid = p.get("id") or secrets.token_hex(4)
    out = {"id": pid, **check(p)}
    players = [q for q in players if q["id"] != pid] + [out]
    _file(runs).parent.mkdir(parents=True, exist_ok=True)
    _file(runs).write_text(json.dumps(players, indent=1))
    return out


def delete(runs: Path, pid: str):
    get(runs, pid)
    _file(runs).write_text(json.dumps([q for q in all_players(runs) if q["id"] != pid], indent=1))


def body(p: dict) -> list:
    b = p["body"]
    return [b["height"], b["span"], float(b["hand"]), b["reaction"], b["misread"], b["fatigue"]]


def style(p: dict) -> np.ndarray:
    return np.array([p["style"][k] for k in scripted.STYLE], np.float32)
