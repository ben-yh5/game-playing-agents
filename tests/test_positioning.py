"""Where table tennis players stand comes from time: a player meets the ball at the earliest point it
can get to in time, and waits far enough back to react to the shot the opponent can hit."""
import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted, traits as tr
from sim.sports import TABLE_TENNIS as P
from tests.test_rules import rally_state


def move_x(st, i=0):
    """Player i's wanted step along the table's length (negative is away from the table)."""
    return float(scripted.action(P, st, i, jax.random.PRNGKey(0))[0])


def at(st, x, body=tr.DEFAULT):
    return st._replace(p_pos=jnp.array([[x, 0.0], [2.0, 0.0]]), body=jnp.asarray(np.stack([body, tr.DEFAULT])))


def test_a_fast_ball_is_met_farther_from_the_table():
    soft = at(rally_state(P, [1.6, 0, 1.1], [-6.0, 0, 1.5], hitter=1), -3.0)
    smash = at(rally_state(P, [1.6, 0, 1.4], [-22.0, 0, -2.5], hitter=1, spin=[0, -200, 0]), -3.0)
    assert move_x(soft) > 0.5, "steps in to take a soft ball early"
    assert move_x(smash) < move_x(soft) - 0.5, "lets a smash come to it"


def test_a_player_waits_farther_back_after_giving_the_opponent_a_high_ball():
    lob = at(rally_state(P, [-1.5, 0, 1.0], [5.0, 0, 4.0], hitter=0), -2.0)
    drive = at(rally_state(P, [-1.5, 0, 1.0], [9.0, 0, 0.6], hitter=0, spin=[0, 400, 0]), -2.0)
    assert move_x(lob) < -0.3, "a high ball can be smashed: step back"
    assert move_x(lob) < move_x(drive) - 0.3


def test_a_slow_reacting_player_waits_farther_back():
    drive = rally_state(P, [-1.5, 0, 1.0], [9.0, 0, 0.6], hitter=0, spin=[0, 400, 0])
    quick, slow = (np.array([1.75, 1.75, 1.0, r, 0.0, 0.0], np.float32) for r in (0.13, 0.30))
    assert move_x(at(drive, -2.0, slow)) < move_x(at(drive, -2.0, quick)) - 0.2
