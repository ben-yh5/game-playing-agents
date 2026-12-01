"""Bots made on the site (the format is server/bots.py's), kept in <runs>/bots.json.

A racket bot plays every racket sport, a team bot its own sport. Each is checked against the
human ranges of sim/traits.py; ages are part of who they are and never change.
"""
import json
import secrets
from pathlib import Path

from server import bots as B
from sim import traits as tr

BODY = {"height": (1.40, 2.20), "reaction": tr.REACTION[2:], "misread": tr.MISREAD[2:], "fatigue": tr.FATIGUE[2:],
        "agility": tr.AGILITY[2:]}
SPAN = (0.9, 1.1)          # arm span over height
AGE = (12, 80)
KINDS = ("racket", *[s for s in B.SPORT_NAMES if B.is_team(s)])


def _file(runs: Path):
    return Path(runs) / "bots.json"


def all_bots(runs: Path) -> list:
    f = _file(runs)
    return json.loads(f.read_text()) if f.exists() else []


def get(runs: Path, bid: str) -> dict:
    b = next((b for b in all_bots(runs) if b["id"] == f"custom/{bid}"), None)
    if b is None:
        raise ValueError(f"no bot {bid}")
    return b


def _in(name, x, lo, hi):
    x = float(x)
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return x


def _name(x, what):
    x = str(x or "").strip()
    if not 1 <= len(x) <= 24:
        raise ValueError(f"{what} needs a name of 1 to 24 characters")
    return x


def _person(p: dict, what: str) -> dict:
    b = p.get("body", {})
    body = {k: _in(k, b.get(k, -1), *r) for k, r in BODY.items()}
    body["span"] = _in("arm span", b.get("span", 0), SPAN[0] * body["height"], SPAN[1] * body["height"])
    if b.get("hand") not in (-1, 1):
        raise ValueError("hand must be -1 (left) or 1 (right)")
    body["hand"] = int(b["hand"])
    return {"name": _name(p.get("name"), what), "age": int(_in("age", p.get("age", 0), *AGE)),
            "body": {k: body[k] for k in B.BODY_KEYS}}


def check(b: dict) -> dict:
    """The bot's fields, checked; raises ValueError naming the first bad one."""
    kind = b.get("kind")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    names = B.style_names(kind if kind != "racket" else "tennis")
    s = b.get("style", {})
    if set(s) != set(names):
        raise ValueError(f"a style sets {', '.join(names)}")
    out = {"kind": kind, "style": {k: _in(k, s[k], 0.0, 1.0) for k in names}}
    if kind == "racket":
        return {**out, **_person(b, "a bot")}
    ps = b.get("players", [])
    if len(ps) != B.team_size(kind):
        raise ValueError(f"a {kind} team has {B.team_size(kind)} players")
    return {**out, "name": _name(b.get("name"), "a team"), "players": [_person(p, "every player") for p in ps]}


def save(runs: Path, b: dict) -> dict:
    """Add a bot (or replace the one with its id; a random bot's id is dropped: it becomes yours)."""
    bots = all_bots(runs)
    bid = b.get("id") if str(b.get("id", "")).startswith("custom/") else f"custom/{secrets.token_hex(4)}"
    out = {"id": bid, **check(b)}
    bots = [x for x in bots if x["id"] != bid] + [out]
    _file(runs).parent.mkdir(parents=True, exist_ok=True)
    _file(runs).write_text(json.dumps(bots, indent=1))
    return out


def delete(runs: Path, bid: str):
    get(runs, bid.removeprefix("custom/"))
    _file(runs).write_text(json.dumps([x for x in all_bots(runs) if x["id"] != f"custom/{bid.removeprefix('custom/')}"], indent=1))
