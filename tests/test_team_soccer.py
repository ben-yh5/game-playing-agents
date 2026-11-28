import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te
from sim.scoring import SoccerScore
from sim.team_sports import SOCCER_3V3 as S3

R1 = 4     # team 1's first outfield player (3 is its keeper)


def idle(sp):
    return jnp.zeros((te.n_players(sp), te.ACT_DIM)).at[:, 3].set(-1.0)


def corners(sp):
    """Every player parked in a corner, out of the ball's way."""
    spots = [(-1, -1), (-1, 1), (1, -1), (1, 1), (-0.4, -1), (0.4, -1)]
    return jnp.array(spots[:te.n_players(sp)]) * jnp.array([sp.half - 0.5, sp.hw - 0.5])


def live(sp, pos, vel, **kw):
    st = te.init_state(sp, jax.random.PRNGKey(0))
    return st._replace(phase=jnp.int32(te.PLAY), ball_pos=jnp.array(pos, float), ball_vel=jnp.array(vel, float),
                       p_pos=corners(sp), **kw)


_steps = {}


def stepper(sp):
    if sp.name not in _steps:
        _steps[sp.name] = jax.jit(lambda s, a: te.step(sp, s, a))
    return _steps[sp.name]


def play(sp, st, act=None, seconds=3.0, stop=True):
    act = idle(sp) if act is None else act
    seen = []
    for _ in range(int(round(seconds / te.DECISION_DT))):
        st, ev, _ = stepper(sp)(st, act)
        seen.append(ev)
        if stop and bool(ev.point_end):
            break
    return st, seen


def any_ev(seen, name):
    return any(bool(np.any(getattr(e, name))) for e in seen)


def test_ball_rolls_to_a_stop_like_the_fifa_ramp_test():
    # FIFA ball-roll test: released from a 1 m high 45-degree ramp, a hollow ball (I = 2/3 m r^2)
    # reaches the floor rolling at sqrt(2 g h / (1 + 2/3)) = 3.43 m/s
    v0 = np.sqrt(2 * 9.81 * 1.0 / (1 + 2 / 3))
    st, _ = play(S3, live(S3, [-13, 0, S3.ball_r], [v0, 0, 0]), seconds=12, stop=False)
    d = float(st.ball_pos[0]) + 13
    assert float(jnp.linalg.norm(st.ball_vel)) < 0.01, "the ball has stopped"
    assert 9.5 < d < 12.5, "about 11 m: further than on turf (4-12 m), as on a hard floor"
    assert abs(float(st.ball_pos[2]) - S3.ball_r) < 1e-3, "it rolled rather than hopped"


def test_rolling_prediction_matches_the_sim():
    st = live(S3, [-10, -2, S3.ball_r], [6, 1.0, 0])
    traj = te.fly(S3, st.ball_pos, st.ball_vel)
    st, _ = play(S3, st, seconds=1.0, stop=False)
    np.testing.assert_allclose(np.asarray(traj[19, :2]), np.asarray(st.ball_pos[:2]), atol=0.1)


def test_drop_rebound_on_a_hard_floor():
    # FIFA Quality rebound test: dropped from 2 m, a size-5 ball rebounds 120-165 cm
    st = live(S3, [0, 0, 2.0 + S3.ball_r], [0, 0, 0])
    zs, bounced = [], False
    for _ in range(30):
        st, ev, _ = stepper(S3)(st, idle(S3))
        bounced = bounced or bool(ev.bounce)
        if bounced:
            zs.append(float(st.ball_pos[2]))
    assert 1.2 <= max(zs) - S3.ball_r <= 1.65


def test_side_board_bounce():
    st, seen = play(S3, live(S3, [0, 5, S3.ball_r], [2.0, 8.0, 0]), seconds=1.0, stop=False)
    assert any_ev(seen, "wall")
    assert float(st.ball_vel[1]) < -3.0, "it comes back off the board, slower"
    assert abs(float(st.ball_pos[1])) <= S3.hw


def test_end_board_beside_the_goal_bounces_and_scores_nothing():
    st, seen = play(S3, live(S3, [10, 4.0, S3.ball_r], [10, 0, 0]), seconds=1.5, stop=False)
    assert any_ev(seen, "wall") and not any_ev(seen, "goal")
    assert float(st.ball_vel[0]) < 0 and float(st.ball_pos[0]) < S3.half


def test_shot_into_the_goal_scores():
    st, seen = play(S3, live(S3, [10, 0.3, 0.6], [14, 0, 1.0]))
    assert any_ev(seen, "goal")
    assert int(st.winner) == 0 and te.REASONS[int(st.reason)] == "goal"
    assert list(np.asarray(st.goals)) == [1, 0]
    st, _ = play(S3, live(S3, [-10, -0.2, S3.ball_r], [-14, 0, 0]))
    assert int(st.winner) == 1 and list(np.asarray(st.goals)) == [0, 1]


def test_post_and_crossbar_keep_the_ball_out():
    yp = S3.goal_w / 2 + S3.post_r
    st, seen = play(S3, live(S3, [11, yp, 1.0], [14, 0, 2.0]), seconds=0.6, stop=False)
    assert any_ev(seen, "post") and not any_ev(seen, "goal")
    assert float(st.ball_vel[0]) < 0, "straight back off the post"
    zb = S3.goal_h + S3.post_r
    st, seen = play(S3, live(S3, [11, 0, zb + 0.15], [15, 0, 0.6]), seconds=0.6, stop=False)
    assert any_ev(seen, "post") and not any_ev(seen, "goal")
    assert float(st.ball_vel[0]) < 0


def test_ball_rebounds_off_a_player():
    st = live(S3, [0, 0, 0.5], [8, 0, 0])
    st = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([1.5, 0.0])))
    st, _ = play(S3, st, seconds=0.5, stop=False)
    assert float(st.ball_vel[0]) < 0 and float(st.ball_pos[0]) < 1.1


def test_kickoff_after_a_goal_and_the_halves():
    st, _ = play(S3, live(S3, [10, 0.0, 0.4], [14, 0, 0.5]))
    assert int(st.winner) == 0
    st = te.next_point(S3, st)
    assert int(st.phase) == te.SET and int(st.kick_team) == 1, "the team that conceded kicks off"
    np.testing.assert_allclose(np.asarray(st.ball_pos), [0, 0, S3.ball_r])
    np.testing.assert_allclose(np.asarray(st.p_pos[R1]), [0.45, 0.0], atol=1e-6)    # team 1's kicker
    assert list(np.asarray(st.goals)) == [1, 0] and int(st.winner) == -1
    clock = float(st.clock)
    st, _ = play(S3, st, seconds=te.KICKOFF_DELAY + 0.1)
    assert int(st.phase) == te.PLAY and float(st.clock) < clock + 0.2, "the clock stopped while the ball was dead"
    # half time: the other team kicks off the second half; full time starts a new match
    st, _ = play(S3, st._replace(clock=jnp.float32(S3.half_len - 0.2)), seconds=1.0)
    assert int(st.winner) == 2 and te.REASONS[int(st.reason)] == "half_time"
    st = te.next_point(S3, st)
    assert int(st.half) == 1 and int(st.kick_team) == 1 - int(st.first_kick)
    st, _ = play(S3, st._replace(clock=jnp.float32(2 * S3.half_len - 0.2)), seconds=2.0)
    assert te.REASONS[int(st.reason)] == "full_time"
    st = te.next_point(S3, st)
    assert int(st.half) == 0 and float(st.clock) == 0 and list(np.asarray(st.goals)) == [0, 0]


def kick_act(sp, i, speed=0.0, elev=-1.0, dirx=1.0, diry=0.0, tackle=False):
    a = idle(sp).at[i, 3].set(1.0).at[i, 4].set(speed).at[i, 5].set(elev).at[i, 6].set(dirx).at[i, 7].set(diry)
    return a.at[i, 2].set(1.0 if tackle else -1.0).at[i, 3].set(-1.0 if tackle else 1.0)


def test_kick_goes_where_aimed_and_a_soft_touch_dribbles():
    st = live(S3, [-2, 0, S3.ball_r], [0, 0, 0])
    st = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([-2.5, 0.0])))
    s1, ev, _ = stepper(S3)(st, kick_act(S3, 1, speed=0.6, dirx=0.0, diry=1.0))
    assert bool(ev.touch[1]) and int(s1.last_touch) == 1
    assert float(s1.ball_vel[1]) > 15 and abs(float(s1.ball_vel[0])) < 3
    s2, ev, _ = stepper(S3)(st, kick_act(S3, 1, speed=-0.9))
    assert bool(ev.touch[1]) and 1.0 < float(s2.ball_vel[0]) < 3.5
    # team 1 kicks in its own frame: +x for it is -x in the world
    st1 = st._replace(p_pos=st.p_pos.at[R1].set(jnp.array([-1.5, 0.0])).at[1].set(jnp.array([-5.0, 3.0])))
    s3, ev, _ = stepper(S3)(st1, kick_act(S3, R1, speed=0.0))
    assert bool(ev.touch[R1]) and float(s3.ball_vel[0]) < -5


def test_tackle_reaches_further_than_a_kick_then_recovers():
    st = live(S3, [0, 0, S3.ball_r], [0, 0, 0])
    st = st._replace(p_pos=st.p_pos.at[R1].set(jnp.array([1.1, 0.0])))
    s1, ev, _ = stepper(S3)(st, kick_act(S3, R1))
    assert not bool(ev.touch[R1]), "1.1 m is beyond kicking reach"
    s2, ev, _ = stepper(S3)(st, kick_act(S3, R1, tackle=True))
    assert bool(ev.tackle[R1]) and bool(ev.touch[R1])
    assert float(s2.p_recover[R1]) > 0
    # while recovering, the tackler is slow
    run = idle(S3).at[R1, 0].set(1.0)
    s3, _ = play(S3, s2, run, seconds=0.3, stop=False)
    assert float(jnp.linalg.norm(s3.p_vel[R1])) <= S3.p_vmax * S3.tackle_speed + 1e-4


def test_a_dribbler_keeps_the_ball_from_most_challenges():
    st = live(S3, [0, 0, S3.ball_r], [0, 0, 0], last_touch=jnp.int32(1))
    st = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([-0.4, 0.0])).at[R1].set(jnp.array([0.5, 0.0])),
                     p_touch=st.p_touch.at[1].set(0.1))
    step = jax.vmap(lambda s, a: te.step(S3, s, a))
    many = lambda s: jax.tree_util.tree_map(lambda x: jnp.stack([x] * 200), s)._replace(
        key=jax.random.split(jax.random.PRNGKey(0), 200))
    acts = jnp.stack([kick_act(S3, R1, speed=0.0)] * 200)
    _, ev, _ = step(many(st), acts)
    won = float(np.mean(np.asarray(ev.touch[:, R1])))
    assert abs(won - te.STEAL_KICK) < 0.1, "a challenge on a controlled ball wins it ~30% of the time"
    _, ev, _ = step(many(st._replace(p_touch=st.p_touch.at[1].set(1.0))), acts)
    assert np.asarray(ev.touch[:, R1]).all(), "a loose ball is always won"


def test_keeper_catches_only_in_its_area_then_releases():
    sp = S3
    st = live(sp, [-11.0, 0, 0.8], [-6, 0, 0])
    st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-12.0, 0.0])))
    act = idle(sp).at[0, 3].set(1.0)
    s1, ev, _ = stepper(sp)(st, act)
    assert bool(ev.catch[0]) and int(s1.holder) == 0
    assert not bool(ev.catch[1])
    s2, _ = play(sp, s1, idle(sp), seconds=0.5, stop=False)
    assert int(s2.holder) == 0 and float(jnp.linalg.norm(s2.ball_vel)) < 1e-3
    s3, ev = play(sp, s2, act.at[0, 4].set(0.0), seconds=0.4, stop=False)
    assert int(s3.holder) == -1 and float(s3.ball_vel[0]) > 3, "thrown out after the minimum hold"
    # outside the area the keeper can only kick it
    far = st._replace(ball_pos=jnp.array([-9.3, 0, 0.3]), p_pos=st.p_pos.at[0].set(jnp.array([-9.6, 0.0])))
    s4, ev, _ = stepper(sp)(far, act)
    assert bool(ev.touch[0]) and not bool(ev.catch[0]) and int(s4.holder) == -1
    # an outfield player never catches
    out = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([-12.0, 0.0])).at[0].set(jnp.array([-13.5, 7.0])))
    s5, ev, _ = stepper(sp)(out, idle(sp).at[1, 3].set(1.0))
    assert not bool(ev.catch[1]) and int(s5.holder) == -1


def test_keeper_must_release_within_four_seconds():
    sp = S3
    st = live(sp, [-11.0, 0, 0.8], [-6, 0, 0])
    st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-12.0, 0.0])))
    s, _ = play(sp, st, idle(sp).at[0, 3].set(1.0), seconds=0.05, stop=False)
    assert int(s.holder) == 0
    s, _ = play(sp, s, idle(sp), seconds=te.HOLD_MAX + 0.2, stop=False)
    assert int(s.holder) == -1


def test_score_counts_goals_and_calls_the_result():
    s = SoccerScore()
    s.point(0, "goal")
    s.point(1, "goal")
    s.point(1, "goal")
    s.point(2, "half_time")
    assert s.goals == [1, 2] and s.half == 1 and s.winner is None
    s.point(2, "full_time")
    assert s.winner == 1
    d = SoccerScore()
    d.point(2, "full_time")
    assert d.winner == 2, "a draw"


@pytest.mark.parametrize("sp", [S3])
def test_env_vmaps(sp):
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    st = jax.vmap(lambda k: te.init_state(sp, k))(keys)
    act = jnp.zeros((3, te.n_players(sp), te.ACT_DIM))
    st, ev, _ = jax.vmap(lambda s, a: te.step(sp, s, a))(st, act)
    obs = jax.vmap(lambda s: te.observe(sp, s))(st)
    assert obs.shape == (3, te.n_players(sp), te.obs_dim(sp))
    assert ev.touch.shape == (3, te.n_players(sp))
    assert np.isfinite(np.asarray(obs)).all()
