import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import env
from sim.scoring import PickleballScore
from sim.sports import PICKLEBALL as P, TENNIS as T
from tests.test_physics import fly, landing
from tests.test_rules import IDLE, any_ev, play, rally_state, rotate
from train import ppo

SWING = IDLE.at[:, 3].set(1.0)


def test_drop_rebound():
    # USA Pickleball Equipment Standards 2.D.5: dropped from 78 in, 30-34 in to the top of the ball
    r = P.ball_r
    ps, vs = fly(P, [0, 0, 78 * 0.0254 + r], [0, 0, 0], [0, 0, 0], 2)
    i = landing(ps, r)
    v, w = env.floor_bounce(P, jnp.asarray(vs[i]), jnp.zeros(3))
    ps2, _ = fly(P, [0, 0, r], v, w, 2)
    top = ps2[:, 2].max() + r
    assert 30 * 0.0254 <= top <= 34 * 0.0254


def test_drag_terminal_velocity_and_slows_drive():
    _, vs = fly(P, [0, 0, 200], [0, 0, 0], [0, 0, 0], 8)
    vt = np.linalg.norm(vs[-1])
    assert 14.8 < vt < 18.2, "between the Cd 0.45 and 0.30 free-flight estimates"
    _, vt_tennis = fly(T, [0, 0, 200], [0, 0, 0], [0, 0, 0], 8)
    assert vt < np.linalg.norm(vt_tennis[-1]) - 3
    # a 26 m/s drive has lost a large part of its pace by the far baseline
    ps, vs = fly(P, [-6.7, 0, 0.8], [26, 0, 2.0], [0, 0, 0], 1)
    j = int(np.argmax(ps[:, 0] >= 6.7))
    assert 13 < np.linalg.norm(vs[j]) < 20


def test_little_spin_effect():
    vel = [15, 0, 3.0]
    xs = {}
    for spin in (0, 150):
        ps, _ = fly(P, [-6.7, 0, 0.8], vel, [0, spin, 0.0], 3)
        xs[spin] = ps[landing(ps, P.ball_r), 0]
    assert 0.2 < xs[0] - xs[150] < 1.5, "topspin dips, but only a little"


def test_two_bounce_rule_return_must_bounce():
    # player 0 served; player 1's return is coming at player 0, who swings at it on the volley
    st0 = env.init_state(P, jax.random.PRNGKey(0))
    pos = jnp.array([[-4.0, 0.0], [5.0, 0.0]])
    def at(is_return, bounces):
        st = rally_state(P, [-3.7, 0, 1.0], [-3, 0, 0], hitter=1)
        return st._replace(p_pos=pos, is_return=jnp.array(is_return), bounces=jnp.int32(bounces),
                           point_idx=st0.point_idx)
    stepj = jax.jit(lambda s, a: env.step(P, s, a))
    _, ev, _ = stepj(at(True, 0), SWING)
    assert not bool(ev.hit[0]), "no volley on the return of serve"
    _, ev, _ = stepj(at(True, 1), SWING)
    assert bool(ev.hit[0]), "after its bounce it may be hit"
    _, ev, _ = stepj(at(False, 0), SWING)
    assert bool(ev.hit[0]), "later in the rally volleys are allowed"


def test_return_is_flagged_and_third_shot_is_not():
    st = rally_state(P, [3.7, 0, 1.0], [3, 0, 0], hitter=0)._replace(
        p_pos=jnp.array([[-6.0, 0.0], [4.0, 0.0]]), is_serve=jnp.array(True), bounces=jnp.int32(1))
    st, ev, _ = jax.jit(lambda s, a: env.step(P, s, a))(st, SWING.at[1, 5].set(0.0))
    assert bool(ev.hit[1]) and bool(st.is_return) and not bool(st.is_serve)


def kitchen_volley(x, bounces):
    st = rally_state(P, [x + 0.3, 0, 1.0], [-2, 0, 0], hitter=1)
    st = st._replace(p_pos=jnp.array([[x, 0.0], [5.0, 0.0]]), bounces=jnp.int32(bounces))
    return play(P, st, SWING.at[1, 3].set(-1.0).at[0, 5].set(0.0), seconds=0.1)


def test_kitchen_volley_is_a_fault():
    st, seen = kitchen_volley(-1.0, 0)
    assert any(bool(e.hit[0]) for e in seen)
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "kitchen"


def test_kitchen_after_bounce_and_volley_behind_line_are_fine():
    for x, b in ((-1.0, 1), (-2.6, 0)):
        st, seen = kitchen_volley(x, b)
        assert any(bool(e.hit[0]) for e in seen)
        assert int(st.winner) == -1


def serve_landing(vel):
    # player 0 serves from the right (side=+1): the target court is world y>0
    st = rally_state(P, [-7.0, -1.0, 0.7], vel, hitter=0)._replace(is_serve=jnp.array(True))
    return play(P, st, seconds=4)


def test_serve_into_kitchen_is_a_fault():
    st, seen = serve_landing([11, 1.8, 4.2])
    assert any_ev(seen, "bounce")
    assert int(st.winner) == 1 and env.REASONS[int(st.reason)] == "double_fault"
    assert not any_ev(seen, "fault"), "one serve only: the fault ends the point"


def test_deep_diagonal_serve_is_good():
    st, _ = serve_landing([15, 2.6, 4.5])
    assert int(st.winner) == 0 and env.REASONS[int(st.reason)] == "winner"


def test_serve_clipping_net_is_not_a_let():
    st = rally_state(P, [-0.5, 1.0, P.net_center + 0.04], [6, 0.3, 0.0], hitter=0)._replace(is_serve=jnp.array(True))
    st, seen = play(P, st, seconds=4)
    assert any_ev(seen, "cord") and not any_ev(seen, "let")
    assert int(st.winner) >= 0


def test_side_out_scoring_to_11_win_by_2():
    s = PickleballScore()
    assert s.server == 0 and s.side == 1
    s.point(0)
    assert s.points == [1, 0] and s.side == -1      # odd score: serve from the left
    s.point(1)                                       # side out, no point
    assert s.points == [1, 0] and s.server == 1 and s.side == 1
    s.point(1); s.point(1)
    assert s.points == [1, 2] and s.side == 1
    for _ in range(9):
        s.point(1)
    assert s.games == [0, 1] and s.points == [0, 0]  # 11-1 wins the game


def test_game_needs_two_clear_and_match_is_best_of_three():
    s = PickleballScore()
    s.points = [10, 10]
    s.point(0)
    assert s.points == [11, 10] and s.games == [0, 0]
    s.point(0)
    assert s.games == [1, 0] and s.points == [0, 0] and s.server == 1   # other player serves game 2
    s.point(0)                                       # side out back to player 0
    for _ in range(11):
        s.point(0)
    assert s.games == [2, 0] and s.winner == 0


def test_prediction_matches_flight():
    pos, vel = jnp.array([-5.0, 0.5, 0.8]), jnp.array([14.0, -1.0, 4.0])
    x, _, t, _ = env.predict_landing(P, pos, vel, jnp.zeros(3))
    ps, _ = fly(P, pos, vel, [0, 0, 0], 4)
    i = landing(ps, P.ball_r)
    assert float(x) == pytest.approx(ps[i, 0], abs=0.3)
    assert float(t) == pytest.approx(i / 240, abs=0.05)


def test_observations_are_symmetric_and_flag_the_return():
    st = rally_state(P, [2.0, 1.0, 1.0], [-8, 3, 2], hitter=1, spin=(10, -40, 3))
    st = st._replace(p_pos=jnp.array([[-3.0, 0.5], [4.0, -1.0]]), is_return=jnp.array(True))
    st = env._update_pred(P, st)
    o, o_rot = env.observe(P, st), env.observe(P, rotate(st))
    np.testing.assert_allclose(o[0], o_rot[1], atol=1e-5)
    np.testing.assert_allclose(o[1], o_rot[0], atol=1e-5)
    assert float(o[0, 23]) == 1.0, "the must-bounce flag covers the return of serve"


def test_tiny_train_loop_runs(tmp_path):
    cfg = ppo.Config(sport="pickleball", num_envs=16, rollout_len=8, updates=2, groups=4, minibatches=2,
                     epochs=1, snapshot_every=1, eval_every=2, eval_envs=4, eval_steps=4)
    params, run_dir = ppo.train(cfg, run_dir=tmp_path / "run", log=lambda *_: None)
    assert (run_dir / "ckpt_000002.npz").exists()
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
