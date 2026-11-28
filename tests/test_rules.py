import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import env
from sim.sports import BADMINTON as B, TENNIS as T

IDLE = jnp.zeros((2, env.ACT_DIM)).at[:, 3].set(-1.0)   # stand still, never swing


def rally_state(sp, pos, vel, hitter=0, spin=(0, 0, 0)):
    st = env.init_state(sp, jax.random.PRNGKey(0))
    return st._replace(phase=jnp.int32(env.RALLY), last_hitter=jnp.int32(hitter),
                       ball_pos=jnp.array(pos, float), ball_vel=jnp.array(vel, float),
                       ball_spin=jnp.array(spin, float))


def play(sp, st, act=IDLE, seconds=6.0):
    stepj = jax.jit(lambda s, a: env.step(sp, s, a))
    seen = []
    for _ in range(int(seconds / env.DECISION_DT)):
        st, ev, _ = stepj(st, act)
        seen.append(ev)
        if bool(ev.point_end):
            break
    return st, seen


def any_ev(seen, name):
    return any(bool(np.any(getattr(e, name))) for e in seen)


def test_badminton_shuttle_in_wins_for_hitter():
    st, _ = play(B, rally_state(B, [-3, 0, 2.5], [25, 0, 8]))
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "winner"


def test_badminton_shuttle_long_is_out():
    st, _ = play(B, rally_state(B, [-3, 0, 2.5], [60, 0, 30]))
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "out"


def test_badminton_into_net():
    st, seen = play(B, rally_state(B, [-2, 0, 1.0], [15, 0, 0]))
    assert any_ev(seen, "net")
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "net"


def test_badminton_serve_to_wrong_box_loses():
    # server 0 on the right (side=+1) must serve to world y>0; a straight serve goes to y<0
    st = env.init_state(B, jax.random.PRNGKey(1), server=0, side=1)
    act = IDLE.at[0, 4].set(-0.2).at[0, 5].set(0.2)
    st, _ = play(B, st, act)
    assert int(st.winner) == 1


def test_tennis_double_bounce_wins_for_hitter():
    st, seen = play(T, rally_state(T, [-10, 0, 1.0], [25, 0, 3]))
    assert any_ev(seen, "bounce")
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "winner"


def test_tennis_long_ball_is_out():
    st, _ = play(T, rally_state(T, [-10, 0, 1.0], [40, 0, 8]))
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "out"


def test_tennis_two_faults_is_double_fault():
    st = env.init_state(T, jax.random.PRNGKey(2), server=0, side=1)
    act = IDLE.at[0, 4].set(1.0).at[0, 5].set(1.0)          # max pace, aimed long
    st, seen = play(T, st, act, seconds=8)
    assert sum(bool(e.fault) for e in seen) == 1
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "double_fault"


def test_players_cannot_cross_net():
    st = env.init_state(T, jax.random.PRNGKey(3))
    st = st._replace(phase=jnp.int32(env.RALLY), ball_pos=jnp.array([-5.0, 0, 0.0335]),
                     grounded=jnp.array(True))
    run = IDLE.at[:, 0].set(1.0)                               # both sprint toward the net
    stepj = jax.jit(lambda s, a: env.step(T, s, a))
    for _ in range(80):
        st, _, _ = stepj(st, run)
    assert float(st.p_pos[0, 0]) <= -0.15 and float(st.p_pos[1, 0]) >= 0.15


def test_player_one_hits_back_toward_player_zero():
    st = env.init_state(T, jax.random.PRNGKey(4))
    p1 = st.p_pos[1]
    ball = jnp.array([p1[0] + 1.0, p1[1], 1.0])
    st = rally_state(T, ball, [-15, 0, 0], hitter=0)._replace(p_pos=st.p_pos)
    act = IDLE.at[1, 3].set(1.0).at[1, 5].set(-0.2)
    st, ev, _ = jax.jit(lambda s, a: env.step(T, s, a))(st, act)
    assert bool(ev.hit[1]) and float(st.ball_vel[0]) < 0


def rotate(st):
    """The same situation seen from the other end: rotate 180 degrees and swap players."""
    flip = jnp.array([-1.0, -1.0, 1.0])
    sw = lambda a: a[::-1]
    other = lambda i: jnp.where(i >= 0, 1 - i, i)
    return st._replace(
        ball_pos=st.ball_pos * flip, ball_vel=st.ball_vel * flip, ball_spin=st.ball_spin * flip,
        p_pos=-sw(st.p_pos), p_vel=-sw(st.p_vel), p_z=sw(st.p_z), p_vz=sw(st.p_vz),
        last_hitter=other(st.last_hitter), server=other(st.server),
        pred=st.pred * flip,
    )


@pytest.mark.parametrize("sp", [B, T])
def test_observations_are_symmetric(sp):
    st = rally_state(sp, [2.0, 1.0, 1.7], [-12, 3, 5], hitter=1, spin=(10, -40, 3))
    st = st._replace(p_pos=jnp.array([[-3.0, 0.5], [4.0, -1.0]]),
                     p_vel=jnp.array([[1.0, -0.5], [-2.0, 0.3]]), p_z=jnp.array([0.2, 0.0]))
    st = env._update_pred(sp, st)
    o, o_rot = env.observe(sp, st), env.observe(sp, rotate(st))
    np.testing.assert_allclose(o[0], o_rot[1], atol=1e-5)
    np.testing.assert_allclose(o[1], o_rot[0], atol=1e-5)


def test_a_player_reacts_late_to_a_new_shot_then_sees_the_real_ball():
    from sim import traits as tr
    body = np.array([tr.DEFAULT, tr.DEFAULT])
    body[1, 3] = 0.2                                     # player 1 reacts in 200 ms
    # before player 0's stroke the ball was flying toward player 0 (-x) ...
    st = env.with_bodies(rally_state(T, [-3.0, 0.0, 1.0], [-15, 0, 1], hitter=1), body)
    st = st._replace(hist=jnp.tile(env.snapshot(st), (env.HIST, 1)))
    # ... now player 0 has just hit it back (+x), 50 ms ago
    st = st._replace(ball_pos=jnp.array([-3.5, 0.0, 1.2]), ball_vel=jnp.array([20.0, 0, 3]),
                     p_swing=st.p_swing.at[0].set(0.05))
    seen, seen_v, *_ = env.perceive(st, 1)
    assert float(seen_v[0]) < 0 < float(st.ball_vel[0]), "player 1 still sees the old trajectory"
    assert float(jnp.linalg.norm(seen - st.ball_pos)) > 0.3
    # 250 ms after the stroke it has caught up
    seen, *_ = env.perceive(st._replace(p_swing=st.p_swing.at[0].set(0.25)), 1)
    np.testing.assert_allclose(np.asarray(seen), np.asarray(st.ball_pos))
    # a default body (no reaction time) always sees the real ball
    seen0, *_ = env.perceive(st._replace(p_swing=st.p_swing.at[1].set(0.0)), 0)
    np.testing.assert_allclose(np.asarray(seen0), np.asarray(st.ball_pos))
