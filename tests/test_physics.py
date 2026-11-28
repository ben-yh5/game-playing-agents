import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import env
from sim.sports import BADMINTON as B, TENNIS as T


def fly(sp, pos, vel, spin, seconds):
    def body(c, _):
        p, v = c
        v = v + env.ball_accel(sp, v, jnp.asarray(spin, float)) * env.DT
        p = p + v * env.DT
        return (p, v), (p, v)
    _, (ps, vs) = jax.lax.scan(body, (jnp.asarray(pos, float), jnp.asarray(vel, float)), None,
                               length=int(seconds * 240))
    return np.asarray(ps), np.asarray(vs)


def landing(ps, r):
    i = int(np.argmax(ps[:, 2] <= r))
    assert i > 0, "never landed"
    return i


def test_shuttle_terminal_velocity():
    _, vs = fly(B, [0, 0, 100], [0, 0, 0], [0, 0, 0], 6)
    assert np.linalg.norm(vs[-1]) == pytest.approx(6.7, abs=0.05)


def test_shuttle_clear_reaches_back_court_and_falls_steeply():
    # a 50 m/s clear from 2.5 m should travel roughly a full court length (~10-13 m)
    e = np.deg2rad(45)
    ps, vs = fly(B, [0, 0, 2.5], [50 * np.cos(e), 0, 50 * np.sin(e)], [0, 0, 0], 5)
    i = landing(ps, 0.0)
    assert 9.5 < ps[i, 0] < 13.5
    descent = np.degrees(np.arctan2(-vs[i, 2], vs[i, 0]))
    assert descent > 75, "shuttle trajectories end almost vertically (Tartaglia curve)"


def test_tennis_itf_drop_rebound():
    r = T.ball_r
    ps, vs = fly(T, [0, 0, 2.54 + r], [0, 0, 0], [0, 0, 0], 2)
    i = landing(ps, r)
    v, w = env.floor_bounce(T, jnp.asarray(vs[i]), jnp.zeros(3))
    ps2, _ = fly(T, [0, 0, r], v, w, 2)
    assert 1.35 <= ps2[:, 2].max() - r <= 1.47


def test_tennis_spin_dips_and_kicks():
    e = np.deg2rad(8)
    vel = [30 * np.cos(e), 0, 30 * np.sin(e)]
    out = {}
    for spin in (-150, 0, 300):
        w = np.array([0, spin, 0.0])   # +y axis = topspin for a ball moving +x
        ps, vs = fly(T, [-11.9, 0, 1.0], vel, w, 3)
        i = landing(ps, T.ball_r)
        v2, _ = env.floor_bounce(T, jnp.asarray(vs[i]), jnp.asarray(w))
        out[spin] = (ps[i, 0], float(v2[0]) / vs[i, 0])
    assert out[300][0] < out[0][0] < out[-150][0], "topspin lands shorter, slice floats longer"
    assert out[300][1] > out[-150][1], "topspin keeps more pace off the bounce than slice"


@pytest.mark.parametrize("sp", [B, T])
def test_prediction_matches_flight(sp):
    pos, vel = jnp.array([-5.0, 0.5, 1.5]), jnp.array([20.0, -1.0, 8.0])
    x, y, t, _ = env.predict_landing(sp, pos, vel, jnp.zeros(3))
    ps, _ = fly(sp, pos, vel, [0, 0, 0], 4)
    i = landing(ps, sp.ball_r)
    assert float(x) == pytest.approx(ps[i, 0], abs=0.3)
    assert float(t) == pytest.approx(i / 240, abs=0.05)
