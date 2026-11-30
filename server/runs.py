"""Training runs for the dashboard: listing with status, starting and stopping runs,
and incremental updates so a browser can follow running runs live."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from server.names import name_teams, team_name
from sim.team_sports import TEAM_SPORTS

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
TRAINABLE = ("badminton", "tennis", "pickleball", "table_tennis", "soccer_3v3", "volleyball", "basketball")
# tournament settings the site may set: (low, high, type)
SETTINGS = {
    "pop": (4, 4096, int), "rounds": (1, 32, int), "points": (1, 99, int),
    "survive": (0.05, 0.95, float), "newcomers": (0.0, 0.9, float), "sigma": (0.0, 1.0, float),
    "sigma_spread": (0.0, 2.0, float), "crossover": (0.0, 1.0, float), "hof_size": (0, 50, int),
}


# ---------------------------------------------------------------------------
# reading runs

def _lines(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def evo_season(d: Path, season: int):
    """A season file; in team sports its teams get club names and rosters."""
    data = json.loads((d / "seasons" / f"season_{season:04d}.json").read_text())
    sport = data.get("sport") or json.loads((d / "config.json").read_text())["sport"]
    if sport in TEAM_SPORTS and data.get("players"):
        data["players"] = name_teams(data["players"], TEAM_SPORTS[sport].n)
        data["champion"] = {**data["champion"], "name": data["players"][0]["name"]}
        data["lineage_names"] = {k: team_name(int(k), int(k)) for k in data.get("lineage_names", {})}
    return data


def evo_seasons(d: Path):
    return sorted(int(p.stem.split("_")[1]) for p in (d / "seasons").glob("season_*.json"))


def evo_runs():
    for d in sorted(RUNS.glob("*/")):
        cfg = d / "config.json"
        if cfg.exists():
            meta = json.loads(cfg.read_text())
            if meta.get("kind") == "evolution":
                yield d, meta


def run_pids(name: str):
    """Processes (trainer and its wrappers) working on this run."""
    out = subprocess.run(["pgrep", "-f", rf"train\.(ppo|evolve|league) .*--name {re.escape(name)}( |$)"],
                         capture_output=True, text=True)
    return [int(p) for p in out.stdout.split()]


def _progress(meta, rows, target=None):
    evo = meta.get("kind") == "evolution"
    total = target if evo else meta["updates"]
    done = rows[-1]["season" if evo else "update"] if rows else 0
    wall = rows[-1]["wall"] if rows else 0.0
    eta = None
    if len(rows) >= 2:
        recent = rows[-20:]
        key = "season" if evo else "update"
        per = (recent[-1]["wall"] - recent[0]["wall"]) / max(recent[-1][key] - recent[0][key], 1)
        eta = round(per * (total - done))
    return {"done": done, "total": total, "wall": wall, "eta": eta}


def summary(d: Path):
    """Run status without its full history."""
    meta = json.loads((d / "config.json").read_text())
    evo = meta.get("kind") == "evolution"
    rows = _lines(d / ("evolution.jsonl" if evo else "metrics.jsonl"))
    segments = _lines(d / "segments.jsonl")
    prog = _progress(meta, rows, segments[-1]["to"] if segments else 0)
    running = bool(run_pids(d.name))
    if evo:     # tournaments are open-ended: running, or paused at the last completed season
        status = "running" if running else "paused"
    else:
        status = "running" if running else "finished" if prog["done"] >= prog["total"] else "stopped"
    out = {"name": d.name, "sport": meta["sport"], "meta": meta, "status": status, "progress": prog,
           "kind": "evolution" if evo else "ppo", "n_rows": len(rows), "segments": segments}
    if evo:
        seasons = evo_seasons(d)
        if seasons:
            last = evo_season(d, seasons[-1])
            out["standings"] = {"season": last["season"], "players": last["players"][:12]}
    else:
        ck = sorted(d.glob("ckpt_*.npz"))
        out["latest_ckpt"] = f"{d.name}/{ck[-1].stem}" if ck else None
    return out, rows


def list_runs():
    runs = []
    for d in sorted(RUNS.glob("*/")):
        if not (d / "config.json").exists():
            continue
        s, rows = summary(d)
        if s["kind"] == "evolution":
            s["seasons"] = rows
            s["metrics"] = []
        else:
            s["metrics"] = rows
        runs.append(s)
    return runs


def season_detail(name: str, season: int):
    """One season of a tournament: standings, champion checks, settings and stats."""
    if not NAME_RE.match(name):
        raise ValueError("bad tournament name")
    path = RUNS / name / "seasons" / f"season_{int(season):04d}.json"
    if not path.exists():
        raise ValueError(f"{name} has no season {season}")
    data = evo_season(RUNS / name, int(season))
    data.pop("pop_order", None)
    return data


def list_comparisons():
    return [json.loads(p.read_text()) for p in sorted(RUNS.glob("compare-*.json"))]


def is_tournament(d: Path):
    """A style or RL tactics tournament (the kinds the site shows; older network/RL runs stay on disk)."""
    cfg = d / "config.json"
    return cfg.exists() and json.loads(cfg.read_text()).get("engine") in ("style", "tactics")


def deltas(seen: dict):
    """New rows and status changes since the last call; `seen` is per-connection state."""
    out = []
    for d in sorted(RUNS.glob("*/")):
        if not is_tournament(d):
            continue
        s, rows = summary(d)
        prev = seen.get(d.name)
        if prev is None:
            full = dict(s, **({"seasons": rows, "metrics": []} if s["kind"] == "evolution" else {"metrics": rows}))
            out.append({"added": True, **full})
        elif prev != (len(rows), s["status"]):
            new = rows[prev[0]:]
            out.append({**s, ("seasons" if s["kind"] == "evolution" else "metrics"): new})
        seen[d.name] = (len(rows), s["status"])
    for name in [n for n in seen if not is_tournament(RUNS / n)]:
        out.append({"name": name, "removed": True})
        del seen[name]
    return out


# ---------------------------------------------------------------------------
# starting and stopping

def _settings(spec: dict):
    out = []
    for k, (lo, hi, typ) in SETTINGS.items():
        if k not in spec or spec[k] in (None, ""):
            continue
        v = typ(spec[k])
        if not lo <= v <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}")
        if k == "pop" and v % 2:
            raise ValueError("players must be an even number")
        out += [f"--{k.replace('_', '-')}", str(v)]
    return out


def _seasons(spec):
    n = int(spec.get("seasons", 0))
    if not 1 <= n <= 100000:
        raise ValueError("seasons must be between 1 and 100000")
    return ["--seasons", str(n)]


def _launch(name: str, args: list, module: str = "train.evolve"):
    keep_awake = ["caffeinate", "-i"] if sys.platform == "darwin" else []
    RUNS.mkdir(exist_ok=True)
    log = open(RUNS / f"{name}.log", "a")
    # several tournaments can share one GPU: don't let each grab most of its memory up front
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    # the server's own interpreter (the project venv), so `uv` needn't be on the PATH
    subprocess.Popen([*keep_awake, sys.executable, "-u", "-m", module, *args], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)


def start_run(spec: dict) -> str:
    """Start a new tournament and play its first seasons. Only checked settings reach the trainer."""
    name = str(spec.get("name", ""))
    if not NAME_RE.match(name):
        raise ValueError("name: lowercase letters, digits, - and _ only")
    if (RUNS / name).exists():
        raise ValueError(f"a tournament called {name} already exists")
    sport = spec.get("sport")
    if sport not in TRAINABLE:
        raise ValueError(f"sport must be one of {', '.join(TRAINABLE)}")
    _launch(name, ["--name", name, "--sport", sport, "--engine", "style", *_seasons(spec), *_settings(spec)])
    return name


def continue_run(spec: dict) -> str:
    """Play more seasons of an existing tournament, optionally with new settings."""
    name = str(spec.get("name", ""))
    d = RUNS / name
    if not NAME_RE.match(name) or not ((d / "state.json").exists() or (d / "state.pkl").exists()):
        raise ValueError(f"no tournament called {name} with a finished season")
    if run_pids(name):
        raise ValueError(f"{name} is already running")
    if json.loads((d / "config.json").read_text()).get("engine") == "tactics":
        _launch(name, ["--name", name, *_seasons(spec)], module="train.league")
    else:
        _launch(name, ["--name", name, *_seasons(spec), *_settings(spec)])
    return name


def delete_run(name: str):
    """Permanently delete a tournament (all its seasons) and its log. Refuses while it runs."""
    if not NAME_RE.match(name) or not (RUNS / name / "config.json").exists():
        raise ValueError(f"no tournament called {name}")
    if run_pids(name):
        raise ValueError(f"{name} is running; pause it before deleting")
    shutil.rmtree(RUNS / name)
    (RUNS / f"{name}.log").unlink(missing_ok=True)


def stop_run(name: str):
    if not NAME_RE.match(name):
        raise ValueError("bad run name")
    pids = run_pids(name)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return len(pids)


def remaining(name: str) -> int:
    """Seasons a tournament still has to play of what it was last asked for."""
    d = RUNS / name
    seg = _lines(d / "segments.jsonl")[-1]
    return max(seg["to"] - _progress(json.loads((d / "config.json").read_text()), _lines(d / "evolution.jsonl"),
                                      seg["to"])["done"], 1)


def resume_after_deploy(restart_site, wait=30.0):
    """New code has arrived: stop every running tournament, restart the site, then resume each from
    its last finished season for the seasons it had left (they now play on the new code)."""
    running = [d.name for d in sorted(RUNS.glob("*/")) if run_pids(d.name)]
    left = {n: remaining(n) for n in running}
    for n in running:
        stop_run(n)
    t0 = time.time()
    while any(run_pids(n) for n in running) and time.time() - t0 < wait:
        time.sleep(0.5)
    restart_site()
    for n in running:
        continue_run({"name": n, "seasons": left[n]})
    return left
