"""Training runs for the dashboard: listing with status, starting and stopping runs,
and incremental updates so a browser can follow running runs live."""
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
TRAINABLE = ("badminton", "tennis", "pickleball", "table_tennis")


# ---------------------------------------------------------------------------
# reading runs

def _lines(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def evo_season(d: Path, season: int):
    return json.loads((d / "seasons" / f"season_{season:04d}.json").read_text())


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
    out = subprocess.run(["pgrep", "-f", rf"train\.(ppo|evolve) .*--name {re.escape(name)}( |$)"],
                         capture_output=True, text=True)
    return [int(p) for p in out.stdout.split()]


def _progress(meta, rows):
    evo = meta.get("kind") == "evolution"
    total = meta["seasons"] if evo else meta["updates"]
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
    prog = _progress(meta, rows)
    running = bool(run_pids(d.name))
    status = "running" if running else "finished" if prog["done"] >= prog["total"] else "stopped"
    out = {"name": d.name, "sport": meta["sport"], "meta": meta, "status": status, "progress": prog,
           "kind": "evolution" if evo else "ppo", "n_rows": len(rows)}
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


def list_comparisons():
    return [json.loads(p.read_text()) for p in sorted(RUNS.glob("compare-*.json"))]


def deltas(seen: dict):
    """New rows and status changes since the last call; `seen` is per-connection state."""
    out = []
    for d in sorted(RUNS.glob("*/")):
        if not (d / "config.json").exists():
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
    return out


# ---------------------------------------------------------------------------
# starting and stopping

def _int(spec, key, lo, hi, default):
    v = int(spec.get(key, default))
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


def start_run(spec: dict) -> str:
    """Start a training run in the background. Only known trainers and checked arguments."""
    name = str(spec.get("name", ""))
    if not NAME_RE.match(name):
        raise ValueError("name: lowercase letters, digits, - and _ only")
    if (RUNS / name).exists():
        raise ValueError(f"a run called {name} already exists")
    sports = [s for s in spec.get("sports", []) if s in TRAINABLE]
    if not sports or len(sports) != len(spec.get("sports", [])):
        raise ValueError(f"sports must be from {', '.join(TRAINABLE)}")
    kind = spec.get("kind")
    if kind == "ppo":
        args = ["-m", "train.ppo", "--sport", ",".join(sports), "--name", name,
                "--updates", str(_int(spec, "updates", 1, 100000, 3000)),
                "--num-envs", str(_int(spec, "num_envs", 64, 8192, 1024))]
    elif kind == "evolution":
        if len(sports) != 1:
            raise ValueError("evolution runs one sport at a time")
        pop = _int(spec, "pop", 16, 4096, 256)
        if pop % 2:
            raise ValueError("players must be an even number")
        args = ["-m", "train.evolve", "--sport", sports[0], "--name", name, "--pop", str(pop),
                "--seasons", str(_int(spec, "seasons", 1, 100000, 200)),
                "--rounds", str(_int(spec, "rounds", 1, 32, 8))]
    else:
        raise ValueError("kind must be ppo or evolution")
    keep_awake = ["caffeinate", "-i"] if sys.platform == "darwin" else []
    RUNS.mkdir(exist_ok=True)
    log = open(RUNS / f"{name}.log", "w")
    subprocess.Popen([*keep_awake, "uv", "run", "python", "-u", *args], cwd=ROOT, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True)
    return name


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
