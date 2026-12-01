"""Who plays: bots.

A racket bot is a person: name, age, body (sim/traits.py) and style (sim/scripted.STYLE). A team
bot is a club: a name, a roster of people (name, age, body each) and a team style
(sim/team_scripted.STYLES). As data:
  {"id", "kind": "racket" | <team sport>, "name", "age", "body": {...}, "style": {...}}      racket
  {"id", "kind": <team sport>, "name", "players": [{"name", "age", "body"}...], "style": {...}}

A random bot is drawn from its id, "rand/<sport>/<seed>", so nothing is stored. Its style is one
of the best styles evolved in the old style tournaments (sim/good_styles.json) with some variation,
so random bots play well; its people are drawn from the adult population. Racket bots play every
racket sport; a random one's style comes from the sport it was drawn for. Bots made on the site
are server/custom.py's.
"""
import json
import zlib
from pathlib import Path

import numpy as np

from server.names import player_name, roster, team_name
from sim import scripted, team_scripted, traits as tr
from sim.sports import SPORTS
from sim.team_sports import TEAM_SPORTS

GOOD = json.loads((Path(__file__).resolve().parent.parent / "sim" / "good_styles.json").read_text())
STYLE_SPREAD = 0.12          # how far a random bot's style strays from the evolved one it starts from
BODY_KEYS = ("height", "span", "hand", "reaction", "misread", "fatigue", "agility")
SPORT_NAMES = list(SPORTS) + list(TEAM_SPORTS)


def is_team(sport: str) -> bool:
    return sport in TEAM_SPORTS


def team_size(sport: str) -> int:
    return TEAM_SPORTS[sport].n if is_team(sport) else 1


def style_names(sport: str):
    return team_scripted.STYLES[TEAM_SPORTS[sport].kind] if is_team(sport) else scripted.STYLE


def body_dict(b) -> dict:
    b = tr.pad(b)
    return {k: (int(round(float(v))) if k == "hand" else round(float(v), 3)) for k, v in zip(BODY_KEYS, b)}


def body_list(d: dict) -> list:
    return [float(d[k]) for k in BODY_KEYS]


def _age(rng) -> int:
    return int(np.clip(round(rng.normal(27, 5)), 17, 42))


def random_bot(sport: str, seed: int) -> dict:
    rng = np.random.default_rng([zlib.crc32(sport.encode()), seed])
    good = GOOD[sport]["styles"]
    base = np.array(good[rng.integers(len(good))])
    style = np.clip(base + rng.normal(0, STYLE_SPREAD, len(base)), 0.0, 1.0)
    bot = {"id": f"rand/{sport}/{seed}", "kind": sport if is_team(sport) else "racket",
           "style": {k: round(float(v), 3) for k, v in zip(style_names(sport), style)}}
    if is_team(sport):
        n = team_size(sport)
        names = roster(seed, n)
        bodies = tr.sample(rng, n)
        return {**bot, "name": team_name(seed, seed),
                "players": [{"name": names[j], "age": _age(rng), "body": body_dict(bodies[j])} for j in range(n)]}
    return {**bot, "name": player_name(seed), "age": _age(rng), "body": body_dict(tr.sample(rng, 1)[0])}


def plays(bot: dict, sport: str) -> bool:
    return bot["kind"] == (sport if is_team(sport) else "racket")


def bodies(bot: dict) -> np.ndarray:
    """(players, traits.DIM)"""
    people = bot["players"] if "players" in bot else [bot]
    return np.array([body_list(p["body"]) for p in people], np.float32)


def style(bot: dict, sport: str) -> np.ndarray:
    return np.array([bot["style"][k] for k in style_names(sport)], np.float32)


def elo(share: float) -> int:
    """A rating from the share of points won against the baseline bot (1500 = its equal)."""
    p = min(max(share, 0.02), 0.98)
    return int(round(1500 + 400 * np.log10(p / (1 - p))))


def resolve(runs: Path, aid: str, sport: str) -> dict:
    """The bot an id names ("rand/<sport>/<seed>" or "custom/<id>"), checked to play this sport."""
    from server import custom
    if aid.startswith("rand/"):
        _, s, seed = aid.split("/")
        if s not in SPORT_NAMES:
            raise ValueError(f"unknown bot {aid}")
        bot = random_bot(s, int(seed))
    elif aid.startswith("custom/"):
        bot = custom.get(runs, aid[7:])
    else:
        raise ValueError(f"unknown bot {aid}")
    if not plays(bot, sport):
        raise ValueError(f"{bot['name']} doesn't play {sport.replace('_', ' ')}")
    return bot


def label(bot: dict) -> str:
    return f"{bot['name']} · {bot['age']}" if "age" in bot else bot["name"]
