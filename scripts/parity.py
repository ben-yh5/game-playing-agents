"""Traces of the Python sim for checking the TypeScript port (viewer/tools/parity.ts).

Randomness is replaced by constants (uniform -> the middle of its range, normal -> 0), the same
as the TypeScript sim's CONSTANT rng. Each trace is the baseline bot against a styled bot from
fixed bodies, decision step by decision step: the full state before the step, both players'
actions and the state after it. The check starts every step from Python's state, so float32
rounding here never compounds into a different rally there.

Run:  uv run python scripts/parity.py      (writes viewer/tools/parity/<sport>.json)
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

from sim import env, scripted  # noqa: E402
from sim.sports import SPORTS  # noqa: E402

OUT = ROOT / "viewer" / "tools" / "parity"
STEPS = 600                      # decision steps (30 s of play)
BODIES = [[1.80, 1.84, 1.0, 0.21, 0.5, 0.25, 1.02], [1.66, 1.63, -1.0, 0.18, 0.45, 0.3, 0.97]]
STYLE = [0.7, 0.4, 0.3, 0.6, 0.65, 0.35]


def _f(x):
    """Nested lists in the array's own shape (a scalar is a number; bools are 0/1)."""
    return np.round(np.asarray(x, np.float64), 6).tolist()


def state(st):
    return {k: _f(v) for k, v in st._asdict().items() if k != "key"}


def racket(name):
    sp = SPORTS[name]
    st = env.init_state(sp, jax.random.PRNGKey(0))
    st = env.with_bodies(st, jnp.asarray(BODIES))
    st = env._update_pred(sp, st)
    act = [jax.jit(lambda s: scripted.action(sp, s, 0, jax.random.PRNGKey(0))),
           jax.jit(lambda s: scripted.action(sp, s, 1, jax.random.PRNGKey(0), jnp.asarray(STYLE)))]
    step = jax.jit(lambda s, a: env.step(sp, s, a))
    nxt = jax.jit(lambda s: env.next_point(sp, s))
    steps = []
    for _ in range(STEPS):
        a = jnp.stack([act[0](st), act[1](st)])
        before = state(st)
        st, ev, _ = step(st, a)
        steps.append({"before": before, "act": _f(a), "after": state(st),
                      "hit": [bool(x) for x in ev.hit], "point_end": bool(ev.point_end)})
        if bool(ev.point_end):
            st = nxt(st)
            steps[-1]["next"] = state(st)
    return {"sport": name, "bodies": BODIES, "style": STYLE, "steps": steps}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(SPORTS):
        tr = racket(name)
        (OUT / f"{name}.json").write_text(json.dumps(tr, separators=(",", ":")))
        print(name, sum(s["point_end"] for s in tr["steps"]), "points,",
              sum(any(s["hit"]) for s in tr["steps"]), "hits")
