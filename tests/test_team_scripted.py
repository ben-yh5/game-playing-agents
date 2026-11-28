"""The scripted teams play the game: short vmapped matches (seconds of compute)."""
import jax
import jax.numpy as jnp
import numpy as np

from sim import team_env as te, team_scripted as ts
from sim.team_sports import BASKETBALL, SOCCER_3V3, VOLLEYBALL


def run(sp, seconds, n_envs=4, seed=0):
    def one(st, key):
        k0, k1 = jax.random.split(key)
        a = jnp.concatenate([ts.team_action(sp, st, 0, k0), ts.team_action(sp, st, 1, k1)])
        st2, ev, _ = te.step(sp, st, a)
        return jax.lax.cond(ev.point_end, lambda s: te.next_point(sp, s), lambda s: s, st2), ev, st2

    step = jax.jit(jax.vmap(one))
    st = jax.vmap(lambda k: te.init_state(sp, k))(jax.random.split(jax.random.PRNGKey(seed), n_envs))
    key = jax.random.PRNGKey(seed + 1)
    out = []
    for _ in range(int(seconds / te.DECISION_DT)):
        key, sub = jax.random.split(key)
        st, ev, st_end = step(st, jax.random.split(sub, n_envs))
        out.append((jax.tree_util.tree_map(np.asarray, ev), jax.tree_util.tree_map(np.asarray, st_end)))
    return out


def test_scripted_soccer_passes_and_scores():
    sp = SOCCER_3V3
    hist = run(sp, 60.0)
    goals = sum(int(e.goal.sum()) for e, _ in hist)
    # passes: consecutive touches by two different players of the same team
    passes, last = 0, [-1] * 4
    for e, _ in hist:
        for b, i in zip(*np.nonzero(e.touch)):
            if last[b] >= 0 and last[b] != i and last[b] // sp.n == i // sp.n:
                passes += 1
            last[b] = i
    keeper_touches = sum(int(e.touch[:, [0, sp.n]].sum()) for e, _ in hist)
    assert goals >= 1 and passes >= 10 and keeper_touches >= 1


def test_scripted_volleyball_plays_three_touch_rallies():
    hist = run(VOLLEYBALL, 40.0)
    reasons = [te.REASONS[int(s.reason[b])] for e, s in hist for b in np.flatnonzero(e.point_end)]
    third = sum(int(((s.touches == 3) & ~s.is_serve & e.touch.any(1)).sum()) for e, s in hist)
    assert len(reasons) >= 4 and reasons.count("winner") >= 2
    assert third >= 4, "pass, set and attack"


def test_scripted_basketball_shoots_both_kinds_passes_and_scores():
    sp = BASKETBALL
    hist = run(sp, 60.0)
    reasons = [te.REASONS[int(s.reason[b])] for e, s in hist for b in np.flatnonzero(e.point_end)]
    shots = [(b, int(s.shot_val[b])) for e, s in hist for b in np.flatnonzero(e.shot.any(1))]
    passes = sum(int((e.touch & ~e.shot & ~e.catch & ~e.block & ~e.steal).sum()) for e, _ in hist)
    assert reasons.count("one_point") >= 2 and reasons.count("two_points") >= 2
    assert {v for _, v in shots} == {1, 2} and len(shots) >= 20
    assert passes >= 10
