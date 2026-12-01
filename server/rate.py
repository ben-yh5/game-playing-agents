"""How good bots are: many short games against the baseline bot at once (vectorized), scored
as the share of points (goals, baskets) each bot wins."""
import jax
import jax.numpy as jnp
import numpy as np

from server import bots as B
from sim import env, scripted, team_env as te, team_scripted, traits as tr
from sim.sports import SPORTS
from sim.team_sports import TEAM_SPORTS

_runners = {}


def _racket_runner(sport, steps):
    sp = SPORTS[sport]

    def run(st, style, key):
        def body(c, k):
            st, won, lost = c
            k0, k1 = jax.random.split(k)
            a = jnp.stack([scripted.action(sp, st, 0, k0, style), scripted.action(sp, st, 1, k1)])
            st2, ev, _ = env.step(sp, st, a)
            end = ev.point_end & (st2.reason != env.R_TIMEOUT)
            won = won + (end & (st2.winner == 0))
            lost = lost + (end & (st2.winner == 1))
            st3 = jax.lax.cond(ev.point_end, lambda s: env.next_point(sp, s), lambda s: s, st2)
            return (st3, won, lost), None
        (_, won, lost), _ = jax.lax.scan(body, (st, 0, 0), jax.random.split(key, steps))
        return won, lost
    return jax.jit(jax.vmap(run))


def _team_runner(sport, steps):
    sp = TEAM_SPORTS[sport]

    def run(st, style, key):
        def body(c, k):
            st, won, lost = c
            k0, k1 = jax.random.split(k)
            a = jnp.concatenate([team_scripted.team_action(sp, st, 0, k0, style),
                                 team_scripted.team_action(sp, st, 1, k1)])
            st2, ev, _ = te.step(sp, st, a)
            v = te.point_value(sp, st2)
            won = won + jnp.where(ev.point_end & (st2.winner == 0), v, 0)
            lost = lost + jnp.where(ev.point_end & (st2.winner == 1), v, 0)
            st3 = jax.lax.cond(ev.point_end, lambda s: te.next_point(sp, s), lambda s: s, st2)
            return (st3, won, lost), None
        (_, won, lost), _ = jax.lax.scan(body, (st, 0, 0), jax.random.split(key, steps))
        return won, lost
    return jax.jit(jax.vmap(run))


def shares(sport: str, bots: list, envs: int = 8, seconds: float = 100.0, seed: int = 0) -> list:
    """Each bot's share of the points it wins against the baseline bot (random human bodies)."""
    steps = int(seconds / env.DECISION_DT)
    key = (sport, steps)
    if key not in _runners:
        _runners[key] = (_team_runner if B.is_team(sport) else _racket_runner)(sport, steps)
    n = len(bots) * envs
    rng = np.random.default_rng(seed)
    styles = np.repeat(np.stack([B.style(b, sport) for b in bots]), envs, 0)
    own = np.repeat(np.stack([B.bodies(b) for b in bots]), envs, 0)            # (n, players, DIM)
    opp = tr.sample(rng, n * own.shape[1]).reshape(own.shape)
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    if B.is_team(sport):
        sp = TEAM_SPORTS[sport]
        st = jax.vmap(lambda k, t: te.init_state(sp, k, t))(keys, jnp.arange(n) % 2)
        st = jax.vmap(lambda s, b: te.with_bodies(sp, s, b))(st, jnp.asarray(np.concatenate([own, opp], 1)))
    else:
        sp = SPORTS[sport]
        st = jax.vmap(lambda k: env.init_state(sp, k))(keys)
        st = st._replace(body=jnp.asarray(np.concatenate([own, opp], 1)), point_idx=jnp.arange(n, dtype=jnp.int32) % 4)
        st = jax.vmap(lambda s: env.next_point(sp, s._replace(point_idx=s.point_idx - 1)))(st)
    won, lost = (np.asarray(x).reshape(len(bots), envs).sum(1)
                 for x in _runners[key](st, jnp.asarray(styles), jax.random.split(jax.random.PRNGKey(seed + 1), n)))
    return [float(w / max(w + l, 1)) for w, l in zip(won, lost)]
