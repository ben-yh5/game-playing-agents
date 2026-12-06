"""Traces of the Python team-sport sim for checking the TypeScript port (viewer/tools/team_parity.ts).

Randomness is replaced by constants, as in scripts/parity.py (uniform -> the middle of its range,
normal -> 0, bernoulli -> 0.5 < p), the same as the TypeScript sim's CONSTANT rng. The bots' once
per point choices (keyed on the team and the point index here) come out the same way. Each trace
is the baseline team bot (team 0) against a styled one (team 1) from fixed bodies, decision step by
decision step: the full state before the step, both teams' actions, the state after it and the
step's events. Restarts follow server/app.py's TeamSession: idle actions for a few steps while the
point is over, then next_point (or start_point, now and then). The soccer halves and the basketball
game are shortened so the traces reach half time and full time. With constant randomness every
shot is struck perfectly, so the actions stepped ("act") are the bots' ("bot") with a little fixed
noise on the launch slots 4..7: shots then miss, hit the rim, the posts, the net and go out.

Run:  uv run python scripts/team_parity.py      (writes viewer/tools/parity/<sport>.json)
"""
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _const_random():
    def normal(key, shape=(), dtype=None):
        return jnp.zeros(shape)

    def uniform(key, shape=(), dtype=None, minval=0.0, maxval=1.0):
        return jnp.broadcast_to((jnp.asarray(minval) + jnp.asarray(maxval)) * 0.5, shape)

    def bernoulli(key, p=0.5, shape=None):
        out = 0.5 < jnp.asarray(p)
        return out if shape is None else jnp.broadcast_to(out, shape)

    jax.random.normal, jax.random.uniform, jax.random.bernoulli = normal, uniform, bernoulli


_const_random()

from sim import team_env as te, team_scripted as ts  # noqa: E402
from sim.team_sports import TEAM_SPORTS  # noqa: E402

OUT = ROOT / "viewer" / "tools" / "parity"
WAIT = 4                         # decision steps with idle actions between a point's end and the restart
START_EVERY = 4                  # every 4th restart is a start_point (a new set) instead of next_point
NOISE = 0.06                     # sd of the noise on the stepped actions' launch slots
BODIES = [[1.80, 1.84, 1.0, 0.21, 0.5, 0.25, 1.02], [1.66, 1.63, -1.0, 0.18, 0.45, 0.3, 0.97],
          [1.92, 1.97, 1.0, 0.2, 0.55, 0.2, 1.05], [1.72, 1.70, 1.0, 0.22, 0.5, 0.28, 0.99],
          [1.85, 1.90, -1.0, 0.19, 0.48, 0.22, 1.01], [1.69, 1.66, 1.0, 0.2, 0.52, 0.35, 0.95]]
# per sport: decision steps, team 1's style and shortened periods
RUNS = {
    "soccer_3v3": dict(steps=2400, style=[0.9, 0.4, 0.3, 0.6, 0.65, 0.35], over={"half_len": 30.0}),
    "volleyball": dict(steps=4000, style=[0.7, 0.3, 0.15, 0.65], over={}),
    "basketball": dict(steps=2400, style=[0.7, 0.4, 0.6, 0.65, 0.35], over={"game_len": 30.0}),
}


def _f(x):
    """Nested lists in the array's own shape, exact (float32 -> float64; bools and ints kept)."""
    a = np.asarray(x)
    return (a.astype(np.float64) if a.dtype.kind == "f" else a).tolist()


def state(st):
    return {k: _f(v) for k, v in st._asdict().items() if k != "key"}


def trace(name):
    run = RUNS[name]
    sp = TEAM_SPORTS[name]._replace(**run["over"])
    n = sp.n
    key = jax.random.PRNGKey(0)
    st = te.init_state(sp, key)
    init = state(st)
    bodies = BODIES[:2 * n]
    st = te.with_bodies(sp, st, jnp.asarray(bodies))
    style = jnp.asarray(run["style"])
    act = [jax.jit(lambda s: ts.team_action(sp, s, 0, key)),
           jax.jit(lambda s: ts.team_action(sp, s, 1, key, style))]
    idle = ts.idle_action(sp)
    step = jax.jit(lambda s, a: te.step(sp, s, a))
    nxt = jax.jit(lambda s: te.next_point(sp, s))
    start = jax.jit(lambda s, t: te.start_point(sp, s, t))
    rng = np.random.default_rng(0)
    steps, wait, restarts = [], 0, 0
    for _ in range(run["steps"]):
        over = int(st.phase) == te.OVER
        bot = np.asarray(jnp.concatenate([idle, idle] if over else [act[0](st), act[1](st)]))
        a = bot.copy()
        a[:, 4:] += NOISE * rng.standard_normal((2 * n, 4)).astype(np.float32)
        before = state(st)
        st, ev, _ = step(st, jnp.asarray(a))
        steps.append({"before": before, "bot": _f(bot), "act": _f(a), "after": state(st),
                      "ev": {k: _f(v) for k, v in ev._asdict().items()}})
        if int(st.phase) == te.OVER:
            wait += 1
            if wait >= WAIT:
                restarts += 1
                if restarts % START_EVERY == 0:
                    team = restarts // START_EVERY % 2
                    st = start(st, team)
                    steps[-1]["restart"] = {"fn": "start", "team": team, "state": state(st)}
                else:
                    st = nxt(st)
                    steps[-1]["restart"] = {"fn": "next", "state": state(st)}
                wait = 0
    return {"sport": name, "over": run["over"], "bodies": bodies, "style": run["style"], "init": init,
            "bodied": state(te.with_bodies(sp, te.init_state(sp, key), jnp.asarray(bodies))), "steps": steps}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(RUNS):
        tr = trace(name)
        (OUT / f"{name}.json").write_text(json.dumps(tr, separators=(",", ":")))
        reasons = {}
        for s in tr["steps"]:
            if s["ev"]["point_end"]:
                r = te.REASONS[s["after"]["reason"]]
                reasons[r] = reasons.get(r, 0) + 1
        print(name, len(tr["steps"]), "steps,", sum(any(s["ev"]["touch"]) for s in tr["steps"]), "touch steps,",
              sum("restart" in s for s in tr["steps"]), "restarts,", reasons)
