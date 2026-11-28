import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te
from sim.scoring import BasketballScore
from sim.team_sports import BASKETBALL as B
from tests.test_team_obs import busy_state, relabel
from tests.test_team_soccer import any_ev, idle, play, stepper

R = te.REASONS
BX = B.basket_x
# everyone well away from the basket and the ball
FAR = jnp.array([[-5.0, -7.0], [-5.0, 7.0], [-4.0, -7.0], [-4.0, 7.0], [-3.0, -7.0], [-3.0, 7.0]])


def free(pos, vel, poss=0, **kw):
    """A free ball in play (team `poss` in control, already cleared)."""
    st = te.init_state(B, jax.random.PRNGKey(0))
    return st._replace(**{**dict(phase=jnp.int32(te.PLAY), holder=jnp.int32(-1), ball_pos=jnp.array(pos, float),
                                 ball_vel=jnp.array(vel, float), p_pos=FAR, last_touch=jnp.int32(poss * B.n),
                                 poss=jnp.int32(poss), clear=jnp.array(False)), **kw})


def with_ball(i, xy, hold=True, **kw):
    """Player i has the ball at xy, in play."""
    st = te.init_state(B, jax.random.PRNGKey(0))
    pos = FAR.at[i].set(jnp.array(xy, float))
    st = st._replace(**{**dict(phase=jnp.int32(te.PLAY), p_pos=pos, holder=jnp.int32(i), bb_hold=jnp.array(hold),
                               poss=jnp.int32(i // B.n), clear=jnp.array(False), last_touch=jnp.int32(i)), **kw})
    return st._replace(ball_pos=te._bb_hold_spot(B, pos[i], jnp.array([1.0, 0.0]), 0.0))


def substep_heights(st, seconds):
    """Ball heights at every physics substep, and whether it bounced on the floor."""
    f = jax.jit(lambda s, a: te.step(B, s, a, collect_frames=True))
    zs, bounced = [], []
    for _ in range(int(seconds / te.DECISION_DT)):
        st, _, (fr, evs) = f(st, idle(B))
        zs += list(np.asarray(fr[0])[:, 2])
        bounced += list(np.asarray(evs.bounce))
    return np.array(zs), np.array(bounced), st


def test_drop_rebound_meets_the_fiba_bounce_test():
    # FIBA: dropped from 1.80 m (bottom of the ball), it rebounds to 1.20-1.40 m
    zs, bounced, _ = substep_heights(free([0, 0, 1.8 + B.ball_r], [0, 0, 0]), 2.0)
    first = np.argmax(bounced)
    second = first + 1 + np.argmax(bounced[first + 1:])
    assert 1.20 <= zs[first:second].max() - B.ball_r <= 1.40


def test_ball_off_the_front_of_the_rim_bounces_out_and_does_not_score():
    # dropped onto the front of the ring (0.234 m from the centre to the tube's axis)
    st, seen = play(B, free([BX - 0.29, 0, 4.0], [0, 0, 0]), seconds=1.5, stop=False)
    assert any_ev(seen, "post") and not any_ev(seen, "goal")
    assert int(st.goals.sum()) == 0 and float(st.ball_pos[0]) < BX - 0.3, "kicked out in front of the rim"


def test_backboard_bounces_the_ball_back_with_less_speed():
    st0 = free([BX, 0.0, 3.4], [6.0, 0.0, 0.0])
    st, seen = play(B, st0, seconds=0.25, stop=False)
    assert any_ev(seen, "wall")
    vx = float(st.ball_vel[0])
    assert -6.0 * 0.7 < vx < -6.0 * 0.45, "COR ~0.6 off the glass"


def test_a_ball_dropping_through_the_ring_scores_and_one_beside_it_does_not():
    st, seen = play(B, free([BX + 0.02, 0.01, 3.6], [0, 0, -1.0]))
    assert any_ev(seen, "goal") and any_ev(seen, "net")
    assert R[int(st.reason)] == "one_point" and int(st.winner) == 0 and st.goals.tolist() == [1, 0]
    st, seen = play(B, free([BX, 0.5, 3.6], [0, 0, -1.0]), seconds=1.0, stop=False)
    assert not any_ev(seen, "goal") and int(st.goals.sum()) == 0


def test_two_points_from_behind_the_arc():
    # where a shooter stands decides the value: the arc at 6.75 m and its straight parts 0.9 m
    # inside the sidelines (a corner shot from 6.7 m is a 2-pointer, a top one is not)
    pts = jnp.array([[BX - 6.7, 0.0], [BX - 6.8, 0.0], [BX, 6.7], [BX - 1.0, 6.5], [BX + 1.0, -6.7]])
    assert te.inside_arc(B, pts).tolist() == [True, False, False, True, False]
    for xy, val in (([BX - 3.0, 0.0], 1), ([BX - 7.2, 0.0], 2)):
        st = with_ball(0, xy)
        a = idle(B).at[0, 3].set(1.0)
        st, ev, _ = stepper(B)(st, a)
        assert bool(ev.shot[0]) and int(st.shot_val) == val and int(st.holder) == -1
    # a made 2-pointer
    st, _ = play(B, free([BX, 0.0, 3.6], [0, 0, -1.0], shot_val=jnp.int32(2), poss=1))
    assert R[int(st.reason)] == "two_points" and st.goals.tolist() == [0, 2] and int(st.winner) == 1
    assert float(te.point_value(B, st)) == 2


def test_dribbling_bounces_the_ball_and_keeps_it():
    st = with_ball(0, [-2.0, 0.0], hold=False)._replace(ball_pos=jnp.array([-1.6, 0.0, B.hand_z]),
                                                         ball_vel=jnp.array([0.0, 0.0, -B.push_v]))
    act = idle(B).at[0, 0].set(1.0).at[0, 3].set(-0.25)          # run while dribbling
    st, seen = play(B, st, act, seconds=1.0, stop=False)
    assert sum(int(e.bounce) for e in seen) >= 2
    assert int(st.holder) == 0 and float(st.p_pos[0, 0]) > -0.5
    assert abs(float(st.ball_pos[0]) - float(st.p_pos[0, 0])) < 0.6


def test_shot_clock_violation_gives_the_other_team_a_check_ball():
    st, _ = play(B, with_ball(0, [-3.6, 0.0]), seconds=13.0)
    assert R[int(st.reason)] == "shot_clock" and int(st.winner) == 2 and int(st.kick_team) == 1
    nxt = te.next_point(B, st)
    assert int(nxt.holder) // B.n == 1 and int(nxt.poss) == 1 and not bool(nxt.clear)
    assert float(nxt.ball_pos[0]) < BX - B.arc_r, "checked behind the arc"


def test_the_shot_clock_resets_when_the_rim_is_touched():
    st = free([BX - 0.234, 0, 3.6], [0, 0, -0.5], shot_live=jnp.array(True), shot_clock=jnp.float32(0.5))
    st, seen = play(B, st, seconds=0.6, stop=False)
    assert any_ev(seen, "post") and float(st.shot_clock) == pytest.approx(B.shot_clock)
    assert int(st.winner) == -1


def test_a_basket_without_clearing_does_not_count_and_clearing_lifts_the_rule():
    st, _ = play(B, free([BX, 0.0, 3.6], [0, 0, -1.0], clear=jnp.array(True)))
    assert R[int(st.reason)] == "not_cleared" and int(st.goals.sum()) == 0 and int(st.kick_team) == 1
    # with the ball behind the arc, the team has cleared
    st, _, _ = stepper(B)(with_ball(0, [BX - 7.5, 0.0], clear=jnp.array(True)), idle(B))
    assert not bool(st.clear)
    st, _, _ = stepper(B)(with_ball(0, [BX - 3.0, 0.0], clear=jnp.array(True)), idle(B))
    assert bool(st.clear)


def test_a_defensive_rebound_must_be_cleared():
    # team 0's missed shot drops to team 1's player 3
    st = free([-1.0, 0.0, 1.0], [0, 0, 0])._replace(p_pos=FAR.at[3].set(jnp.array([-1.0, 0.0])))
    st, ev, _ = stepper(B)(st, idle(B))
    assert bool(ev.catch[3]) and int(st.holder) == 3 and int(st.poss) == 1 and bool(st.clear)
    assert float(st.shot_clock) == pytest.approx(B.shot_clock - te.DECISION_DT, abs=0.02)


def test_after_a_made_basket_the_other_team_gets_the_ball_under_the_basket():
    st, _ = play(B, free([BX, 0.0, 3.6], [0, 0, -1.0]))
    nxt = te.next_point(B, st)
    h = int(nxt.holder)
    assert h // B.n == 1 and int(nxt.poss) == 1 and bool(nxt.clear)
    assert float(nxt.p_pos[h, 0]) > BX, "under the basket"
    assert nxt.goals.tolist() == [1, 0]


def test_the_game_ends_at_21_and_a_new_one_starts():
    st, _ = play(B, free([BX, 0.0, 3.6], [0, 0, -1.0], goals=jnp.array([20, 5], jnp.int32)))
    assert st.goals.tolist() == [21, 5]
    assert te.next_point(B, st).goals.tolist() == [0, 0]
    s = BasketballScore()
    for _ in range(10):
        s.point(0, "two_points")
    s.point(1, "one_point")
    assert s.winner is None and s.points == [20, 1]
    s.point(0, "two_points")
    assert s.winner == 0 and s.points == [22, 1]


def test_full_time_tie_goes_to_overtime_won_by_two_points():
    s = BasketballScore()
    s.point(0, "two_points")
    s.point(1, "two_points")
    s.point(2, "full_time")
    assert s.winner is None and s.display()["ot"]
    s.point(0, "one_point")
    s.point(1, "one_point")
    assert s.winner is None
    s.point(1, "one_point")
    assert s.winner == 1
    # the env: a tie at full time continues in overtime with the score kept
    st = free([0, 0, 1.0], [0, 0, 0], goals=jnp.array([7, 7], jnp.int32), clock=jnp.float32(B.game_len - 0.01))
    st, _ = play(B, st, seconds=0.2)
    assert R[int(st.reason)] == "full_time"
    ot = te.next_point(B, st)
    assert int(ot.half) == 1 and ot.goals.tolist() == [7, 7] and ot.ot_base.tolist() == [7, 7]


def test_a_steal_takes_the_dribble_and_must_be_cleared():
    st = with_ball(0, [0.0, 0.0], hold=False)._replace(p_pos=FAR.at[0].set(jnp.array([0.0, 0.0]))
                                                       .at[3].set(jnp.array([0.9, 0.0])))
    st = st._replace(ball_pos=jnp.array([0.4, 0.0, 0.6]), ball_vel=jnp.array([0.0, 0.0, -2.0]))
    act = idle(B).at[3, 3].set(1.0).at[0, 3].set(-0.25)
    st, seen = play(B, st, act, seconds=20.0, stop=False)
    assert any_ev(seen, "steal")
    i = next(k for k, e in enumerate(seen) if bool(e.steal[3]))
    assert all(not np.asarray(e.steal)[[0, 1, 2, 4, 5]].any() for e in seen[:i + 1])


def test_a_jumping_defender_blocks_a_rising_shot_about_half_the_time():
    def one(key):
        st = free([0.0, 0.0, 2.6], [5.0, 0.0, 5.0], shot_live=jnp.array(True), shot_val=jnp.int32(1))
        st = st._replace(p_pos=FAR.at[3].set(jnp.array([0.3, 0.0])), p_z=jnp.zeros(6).at[3].set(0.3), key=key)
        st, ev, _ = te.step(B, st, idle(B).at[3, 3].set(1.0))
        return ev.block[3], st.shot_live, st.ball_vel[0]
    blk, live, vx = map(np.asarray, jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(2), 200)))
    assert 0.35 < blk.mean() < 0.65 and blk.mean() == pytest.approx(te.BLOCK_P, abs=0.12)
    assert not live[blk].any() and (vx[blk] < 0).all(), "swatted away from the basket"
    assert live[~blk].all() and (vx[~blk] > 0).all(), "a miss leaves the shot alone"


def test_shots_get_harder_with_distance_pressure_and_running():
    az1, v1 = te.shot_noise(B, 2.0, 0.0, 0.0, 0.0)
    az2, v2 = te.shot_noise(B, 7.0, 0.0, 0.0, 0.0)
    assert float(az2 * 7.0) > float(az1 * 2.0) and float(v2 * 7.0) > float(v1 * 2.0)   # bigger miss at the rim
    assert float(te.shot_noise(B, 5.0, 1.0, 0.0, 0.0)[0]) > 1.8 * float(te.shot_noise(B, 5.0, 0.0, 0.0, 0.0)[0])
    assert float(te.shot_noise(B, 5.0, 0.0, 4.0, 0.0)[0]) > float(te.shot_noise(B, 5.0, 0.0, 0.0, 0.0)[0])
    assert float(te.shot_noise(B, 1.0, 0.0, 3.0, 0.0)[0]) == float(te.shot_noise(B, 1.0, 0.0, 0.0, 0.0)[0]), \
        "a layup on the run"


def swap_teams(st):
    """The same situation with the team labels swapped (one basket: nothing to rotate)."""
    N, P = B.n, te.n_players(B)
    perm = jnp.concatenate([jnp.arange(N, P), jnp.arange(N)])
    st = relabel(B, st, perm)
    return st._replace(kick_team=1 - st.kick_team, first_kick=1 - st.first_kick, poss=1 - st.poss,
                       goals=st.goals[::-1], ot_base=st.ot_base[::-1]), perm


def test_observations_are_symmetric_between_teams():
    st = busy_state(B)._replace(holder=jnp.int32(4), poss=jnp.int32(1), clear=jnp.array(True),
                                shot_clock=jnp.float32(7.5))
    sw, perm = swap_teams(st)
    o = te.observe(B, st)
    np.testing.assert_allclose(te.observe(B, sw)[perm], o, atol=1e-5)
    g = te.obs_dim(B) - te.N_GAME
    assert float(o[4, g + 1]) == 1.0 and float(o[4, g + 2]) == 1.0 and float(o[4, g + 5]) == 1.0
    assert float(o[0, g + 1]) == 0.0 and float(o[0, g + 6]) == 1.0
    assert float(o[3, 7]) == 0.0 and float(o[4, 7]) == 1.0, "the has-the-ball flag"


def test_observations_do_not_depend_on_teammate_order():
    st = busy_state(B)._replace(holder=jnp.int32(1))
    perm = np.arange(te.n_players(B))
    for base in (0, B.n):
        perm[[base, base + 2]] = perm[[base + 2, base]]
    swapped = relabel(B, st, perm)
    np.testing.assert_allclose(te.observe(B, swapped)[perm], te.observe(B, st), atol=1e-6)


def test_env_vmaps_and_obs_dim_is_constant():
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    st = jax.vmap(lambda k, t: te.init_state(B, k, t))(keys, jnp.array([0, 1, 0]))
    st, ev, _ = jax.vmap(lambda s: te.step(B, s, jnp.zeros((6, te.ACT_DIM))))(st)
    assert jax.vmap(lambda s: te.observe(B, s))(st).shape == (3, 6, te.obs_dim(B))
    nxt = jax.vmap(lambda s: te.next_point(B, s))(st)
    assert jax.vmap(lambda s: te.observe(B, s))(nxt).shape == (3, 6, te.obs_dim(B))
