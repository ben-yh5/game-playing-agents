import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import env
from sim.scoring import TableTennisScore
from sim.sports import TABLE_TENNIS as P
from tests.test_physics import fly, landing
from tests.test_rules import IDLE, any_ev, play, rally_state, rotate
from train import ppo

SWING = IDLE.at[:, 3].set(1.0)
TOP = P.table_z + P.ball_r          # ball centre height when it touches the table


def test_drop_rebound_on_the_table():
    # ITTF Law 2.1.3: dropped from 30 cm, the ball bounces about 23 cm
    ps, vs = fly(P, [0, 0, TOP + 0.30], [0, 0, 0], [0, 0, 0], 1.5)
    i = landing(ps, TOP)
    v, w = env.floor_bounce(P, jnp.asarray(vs[i]), jnp.zeros(3))
    ps2, _ = fly(P, [0, 0, TOP], v, w, 1.5)
    assert 0.22 <= ps2[:, 2].max() - TOP <= 0.24


def test_drag_is_large():
    _, vs = fly(P, [0, 0, 200], [0, 0, 0], [0, 0, 0], 8)
    assert 8.0 < np.linalg.norm(vs[-1]) < 8.7, "between the C_D 0.55 and 0.47 estimates"
    # a 25 m/s smash has lost about a third of its speed by the far end line
    ps, vs = fly(P, [-1.4, 0, 1.3], [25, 0, -1.0], [0, 0, 0], 0.5)
    j = int(np.argmax(ps[:, 0] >= 1.37))
    assert 14 < np.linalg.norm(vs[j]) < 19


def flight(spin, vel=(7.0, 0, 1.2)):
    w = np.array([0, spin, 0.0])        # +y axis = topspin for a ball moving +x
    ps, vs = fly(P, [-1.6, 0, 1.0], vel, w, 1.5)
    i = landing(ps, TOP)
    v2, w2 = env.floor_bounce(P, jnp.asarray(vs[i]), jnp.asarray(w))
    return ps[i], vs[i], np.asarray(v2), np.asarray(w2)


def test_topspin_dips_and_kicks_backspin_floats_and_checks():
    top, flat, back = flight(400), flight(0), flight(-250)
    assert top[0][0] < flat[0][0] - 0.3 < back[0][0] - 0.6, "topspin dips, backspin floats"
    assert 0 < top[0][0] < 1.37 and 0 < back[0][0] < 1.37, "all three land on the far court"
    # off the table (mu = 0.25): topspin kicks forward, backspin loses a fifth of its pace
    assert top[2][0] > top[1][0]
    assert back[2][0] < 0.85 * back[1][0]
    assert top[2][0] > flat[2][0] > back[2][0]


def test_prediction_lands_on_the_table():
    pos, vel = jnp.array([-1.6, 0.2, 1.0]), jnp.array([6.0, -0.5, 2.4])
    x, _, t, zm = env.predict_landing(P, pos, vel, jnp.array([0.0, 300.0, 0.0]))
    ps, _ = fly(P, pos, vel, [0, 300, 0], 2)
    i = landing(ps, TOP)
    assert float(x) == pytest.approx(ps[i, 0], abs=0.1)
    assert 0 < float(x) < P.half
    assert float(t) == pytest.approx(i / 240, abs=0.03)
    assert float(zm) > 0, "clears the net"


def serve(vel, bounces=0, pos=(-1.57, 0.2, P.serve_contact_z), spin=(0, 0, 0)):
    st = rally_state(P, pos, vel, hitter=0, spin=spin)
    return st._replace(is_serve=jnp.array(True), bounces=jnp.int32(bounces))


def test_serve_must_touch_the_servers_court_first():
    st, seen = play(P, serve([9, 0, 1.4]), seconds=3)         # straight onto the receiver's court
    assert any_ev(seen, "bounce")
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "double_fault"
    assert not any_ev(seen, "fault"), "one serve only: the fault ends the point"


def test_serve_bouncing_twice_on_own_court_is_a_fault():
    st, _ = play(P, serve([3, 0, -1.0]), seconds=3)
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "double_fault"


def test_good_serve_then_unreturned_wins():
    st, seen = play(P, serve([7, 0, -2.0]), seconds=3)
    assert sum(bool(e.bounce) for e in seen) >= 2 and not any_ev(seen, "cord")
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "winner"


def test_serve_clipping_the_net_is_a_let():
    # after the bounce on the server's court, the ball clips the tape and drops onto the receiver's
    st, seen = play(P, serve([3.0, 0, 0.3], bounces=1, pos=(-0.3, 0.1, P.net_center + 0.01)), seconds=2)
    lets = [i for i, e in enumerate(seen) if bool(e.let)]
    assert any_ev(seen, "cord") and lets
    assert not any(bool(e.point_end) for e in seen[: lets[0] + 1]), "a let is not a point"
    assert int(st.attempt) == 0, "the let replays the same serve"


def test_rally_net_touch_plays_on():
    st = rally_state(P, [-0.3, 0.1, P.net_center + 0.01], [3.0, 0, 0.3], hitter=0)
    st, seen = play(P, st, seconds=2)
    assert any_ev(seen, "cord") and not any_ev(seen, "let")
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "winner"


def test_floor_ends_the_rally():
    # long: straight off the far end onto the floor
    st, seen = play(P, rally_state(P, [-1.6, 0, 1.0], [12, 0, 1.0]), seconds=3)
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "out"
    assert float(st.ball_pos[2]) < 0.1 and sum(bool(e.bounce) for e in seen) == 1
    # good: one bounce on the far court, then the floor decides it at once
    st, seen = play(P, rally_state(P, [-1.6, 0, 1.0], [8, 0, 1.0]), seconds=3)
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "winner"
    assert float(st.ball_pos[2]) < 0.1
    # wide: past the sideline without touching the table
    st, _ = play(P, rally_state(P, [-1.0, 0.3, 1.0], [4, 2.5, 0.5]), seconds=3)
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "out"


def test_ball_landing_on_own_court_loses():
    st, _ = play(P, rally_state(P, [-1.6, 0, 1.0], [6, 0, -1.0]), seconds=3)
    assert int(st.winner) == 1


def volley(x, bounces=0, is_serve=False):
    # player 1 reaches for a ball coming at them
    st = rally_state(P, [x, 0, 1.0], [-3, 0, 0], hitter=0)._replace(
        p_pos=jnp.array([[-1.8, 0.0], [x + 0.3 if x > P.half else P.half + 0.1, 0.0]]),
        bounces=jnp.int32(bounces), is_serve=jnp.array(is_serve))
    st, ev, _ = jax.jit(lambda s, a: env.step(P, s, a))(st, SWING.at[0, 3].set(-1.0).at[1, 5].set(0.0))
    return st, ev


def test_striking_before_the_bounce_loses():
    st, ev = volley(1.0)
    assert bool(ev.hit[1])
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "volley"
    st, ev = volley(1.0, bounces=1, is_serve=True)   # the serve has touched only the server's court
    assert bool(ev.hit[1]) and int(st.winner) == 0


def test_strike_after_the_bounce_is_fine():
    st, ev = volley(1.0, bounces=1)
    assert bool(ev.hit[1]) and int(st.winner) == -1


def test_ball_past_the_end_line_without_bouncing_was_out():
    st, ev = volley(1.6)
    assert bool(ev.hit[1])
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "out"


def test_players_stay_behind_the_table():
    st = env.init_state(P, jax.random.PRNGKey(3))
    st = st._replace(phase=jnp.int32(env.RALLY), ball_pos=jnp.array([-1.0, 0, TOP]), grounded=jnp.array(True))
    stepj = jax.jit(lambda s, a: env.step(P, s, a))
    for _ in range(40):
        st, _, _ = stepj(st, IDLE.at[:, 0].set(1.0))
    assert float(st.p_pos[0, 0]) <= -P.half and float(st.p_pos[1, 0]) >= P.half


def test_serve_alternates_every_two_points():
    s = TableTennisScore()
    servers = []
    for i in range(8):
        servers.append(s.server)
        s.point(i % 2)
    assert servers == [0, 0, 1, 1, 0, 0, 1, 1]


def test_deuce_alternates_every_point_and_needs_two_clear():
    s = TableTennisScore()
    s.points = [10, 10]
    first = s.server
    s.point(0)
    assert s.points == [11, 10] and s.games == [0, 0] and s.server == 1 - first
    s.point(1)
    assert s.points == [11, 11] and s.server == first
    s.point(1)
    s.point(1)
    assert s.games == [0, 1] and s.points == [0, 0]


def test_first_server_alternates_by_game_and_match_is_best_of_five():
    s = TableTennisScore()
    assert s.server == 0
    for _ in range(11):
        s.point(0)
    assert s.games == [1, 0] and s.server == 1, "the first receiver serves first in the next game"
    for _ in range(11):
        s.point(1)
    assert s.games == [1, 1] and s.server == 0
    for _ in range(2):
        for _ in range(11):
            s.point(0)
    assert s.games == [3, 1] and s.winner == 0
    s.point(1)
    assert s.games == [3, 1], "no points after the match is over"


def test_observations_are_symmetric():
    st = rally_state(P, [0.8, 0.3, 0.95], [-6, 1, 1], hitter=1, spin=(10, -300, 3))
    st = st._replace(p_pos=jnp.array([[-1.8, 0.2], [2.0, -0.4]]), p_vel=jnp.array([[1.0, -0.5], [-0.4, 0.3]]),
                     is_serve=jnp.array(True), bounces=jnp.int32(1))
    st = env._update_pred(P, st)
    o, o_rot = env.observe(P, st), env.observe(P, rotate(st))
    np.testing.assert_allclose(o[0], o_rot[1], atol=1e-5)
    np.testing.assert_allclose(o[1], o_rot[0], atol=1e-5)


def test_tiny_train_loop_runs(tmp_path):
    cfg = ppo.Config(sport="table_tennis", num_envs=16, rollout_len=8, updates=2, groups=4, minibatches=2,
                     epochs=1, snapshot_every=1, eval_every=2, eval_envs=4, eval_steps=4)
    params, run_dir = ppo.train(cfg, run_dir=tmp_path / "run", log=lambda *_: None)
    assert (run_dir / "ckpt_000002.npz").exists()
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
