"""Each sport's pool of rated random bots (runs/pool/<sport>.json), from which the site draws
evenly matched pairs and tournament fields. Rebuilt after the sim changes (deploy runs this).

Run:  uv run python -m server.pool [sport ...]
"""
import json
import sys
import time
from pathlib import Path

from server import bots as B, rate

RUNS = Path(__file__).resolve().parent.parent / "runs"
SIZE = 64


def path(sport: str) -> Path:
    return RUNS / "pool" / f"{sport}.json"


def build(sport: str, size: int = SIZE, seed0: int = 1000, envs: int = 8) -> list:
    bots = [B.random_bot(sport, seed0 + i) for i in range(size)]
    shares = rate.shares(sport, bots, envs=envs, seconds=100.0 if not B.is_team(sport) else 240.0)
    pool = sorted(({"id": b["id"], "rating": B.elo(s)} for b, s in zip(bots, shares)), key=lambda r: -r["rating"])
    path(sport).parent.mkdir(parents=True, exist_ok=True)
    path(sport).write_text(json.dumps(pool))
    return pool


def load(sport: str) -> list:
    return json.loads(path(sport).read_text()) if path(sport).exists() else []


if __name__ == "__main__":
    for s in sys.argv[1:] or B.SPORT_NAMES:
        t = time.time()
        p = build(s)
        print(f"{s}: {len(p)} bots rated {p[-1]['rating']}-{p[0]['rating']} in {time.time() - t:.0f}s", flush=True)
