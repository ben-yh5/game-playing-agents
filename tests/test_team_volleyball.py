import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te
from sim.scoring import VolleyballScore
from sim.team_sports import VOLLEYBALL as V
from tests.test_team_soccer import any_ev, idle, play, stepper

R = te.REASONS


def rally(pos, vel, last=0, touches=1, **kw):
    """A live rally with the players spread over both courts, away from the net."""
    st = te.init_state(V, jax.random.PRNGKey(0))
    return st._replace(phase=jnp.int32(te.PLAY), ball_pos=jnp.array(pos, float), ball_vel=jnp.array(vel, float),
                       p_pos=jnp.array([[-6.0, 3.0], [-6.0, -3.0], [6.0, 3.0], [6.0, -3.0]]),
                       last_touch=jnp.int32(last), touches=jnp.int32(touches), **kw)


def touch(i, speed=-0.5, elev=0.6, dirx=1.0, diry=0.0):
    return idle(V).at[i, 3].set(1.0).at[i, 4].set(speed).at[i, 5].set(elev).at[i, 6].set(dirx).at[i, 7].set(diry)


def fall(pos, vel, seconds):
    def body(c, _):
        p, v = c
        v = v + te.env.ball_accel(V, v, jnp.zeros(3)) * te.DT
        return (p + v * te.DT, v), (p + v * te.DT, v)
    _, (ps, vs) = jax.lax.scan(body, (jnp.array(pos, float), jnp.array(vel, float)), None, length=int(seconds * 240))
    return np.asarray(ps), np.asarray(vs)


def test_drag_terminal_velocity_and_spike_slowdown():
    _, vs = fall([0, 0, 500], [0, 0, 0], 12)
    assert 17.0 < np.linalg.norm(vs[-1]) < 18.5
    # a 25 m/s spike from the net keeps ~80% of its speed by the end line, 8 m away
    ps, vs = fall([0.5, 0, 3.0], [24.5, 0, -5.0], 1.0)
    j = int(np.argmax(ps[:, 0] >= 8.0))
    assert 0.74 < np.linalg.norm(vs[j]) / 25.0 < 0.86


def test_landing_in_out_and_on_your_own_side():
    st, seen = play(V, rally([-2, 0, 3.0], [8, 0, 2.0]))          # team 0 hits it into team 1's court
    assert any_ev(seen, "bounce") or int(st.winner) >= 0
    assert int(st.winner) == 0 and R[int(st.reason)] == "winner"
    st, _ = play(V, rally([-2, 0, 3.0], [16, 0, 4.0]))            # long
    assert int(st.winner) == 1 and R[int(st.reason)] == "out"
    st, _ = play(V, rally([-3, 0, 3.0], [1, 0, 1.0]))             # falls on team 0's own court
    assert int(st.winner) == 1 and R[int(st.reason)] == "dropped"
    # the line is in: a ball landing on the sideline counts
    st, _ = play(V, rally([2, V.hw - 0.02, 3.0], [0.0, 0, -1.0], last=2))
    assert int(st.winner) == 0 and R[int(st.reason)] == "dropped"


def test_ball_into_the_net_stays_on_its_side():
    st, seen = play(V, rally([-1.5, 0, 1.6], [9, 0, 0.5]))
    assert any_ev(seen, "net")
    assert float(st.ball_pos[0]) < 0
    assert int(st.winner) == 1 and R[int(st.reason)] == "dropped"


def test_crossing_outside_the_antenna_is_a_fault():
    st, _ = play(V, rally([-2, V.hw + 0.6, 3.0], [8, 0, 2.0]))
    assert int(st.winner) == 1 and R[int(st.reason)] == "antenna"


def reach_state(i, last, touches, block_last=False):
    """Player i (team 0) with the ball just in front of its hands."""
    st = rally([-3.0, 0.0, V.reach_z + 0.4], [0, 0, 0.0], last=last, touches=touches, block_last=jnp.array(block_last))
    return st._replace(p_pos=st.p_pos.at[i].set(jnp.array([-3.4, 0.0])).at[1 - i].set(jnp.array([-6.0, 3.0])))


def test_three_touches_then_a_fourth_is_a_fault():
    st, ev, _ = stepper(V)(reach_state(0, last=1, touches=2), touch(0))
    assert bool(ev.touch[0]) and int(st.touches) == 3 and int(st.winner) == -1
    st, ev, _ = stepper(V)(reach_state(0, last=1, touches=3), touch(0))
    assert bool(ev.touch[0]) and int(st.winner) == 1 and R[int(st.reason)] == "four_hits"


def test_double_contact_is_a_fault_except_after_a_block():
    st, ev, _ = stepper(V)(reach_state(0, last=0, touches=1), touch(0))
    assert bool(ev.touch[0]) and int(st.winner) == 1 and R[int(st.reason)] == "double_hit"
    st, ev, _ = stepper(V)(reach_state(0, last=0, touches=1, block_last=True), touch(0))
    assert bool(ev.touch[0]) and int(st.winner) == -1 and int(st.touches) == 2
    # the first touch after the opponents' hit counts as one
    st, ev, _ = stepper(V)(reach_state(0, last=2, touches=3), touch(0))
    assert int(st.touches) == 1 and int(st.winner) == -1


def test_cannot_play_the_ball_over_the_opponents_court():
    st = rally([0.5, 0.0, 2.6], [0, 0, 0], last=2, touches=1)
    st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-0.3, 0.0])))
    _, ev, _ = stepper(V)(st, touch(0))
    assert not bool(ev.touch[0])


def test_block_counts_as_a_touch():
    # team 1 spikes across the net; team 0's player 0 is in the air at the net
    st = rally([0.6, 0.2, 2.9], [-14.0, 0, -3.0], last=2, touches=3)
    st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-0.45, 0.0])),
                     p_z=st.p_z.at[0].set(0.35), p_vz=st.p_vz.at[0].set(1.0))
    seen, s = [], st
    for _ in range(3):
        s, ev, _ = stepper(V)(s, idle(V))
        seen.append(ev)
    assert any(bool(e.block[0]) for e in seen)
    assert int(s.last_touch) == 0 and int(s.touches) == 1 and bool(s.block_last)


def test_net_touch_is_a_fault():
    st = rally([-4.0, 0, 6.0], [0, 0, 0], last=2, touches=3)
    st = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([-0.2, 1.0])))
    st, _ = play(V, st, idle(V).at[1, 2].set(1.0), seconds=0.5)
    assert int(st.winner) == 1 and R[int(st.reason)] == "net_touch"


def test_take_off_turns_most_of_the_run_up_into_height():
    st = rally([-4.0, 0, 6.0], [0, 0, 0], last=2, touches=3)
    st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-3.0, 0.0])), p_vel=st.p_vel.at[0].set(jnp.array([4.0, 0.0])))
    run = idle(V).at[0, 0].set(1.0)
    st, _, _ = stepper(V)(st, run.at[0, 2].set(1.0))
    assert float(st.p_z[0]) > 0
    assert float(st.p_vel[0, 0]) < te.JUMP_CARRY * V.p_vmax + 0.1, "no steering or full run-up speed in the air"


def test_serve_from_behind_the_end_line_and_jump_serve_is_faster():
    st = te.init_state(V, jax.random.PRNGKey(2), team=0)
    assert float(st.p_pos[0, 0]) < -V.half and int(st.server) == 0
    aim = idle(V).at[0, 4].set(1.0).at[0, 5].set(-0.2).at[0, 6].set(1.0)
    s, seen = play(V, st, aim, seconds=te.SERVE_DELAY + 0.1, stop=False)
    flat = max(float(e.launch_speed) for e in seen if bool(e.serve))
    assert int(s.phase) == te.PLAY and bool(s.is_serve) and int(s.touches) == 3
    jump = aim.at[0, 2].set(1.0)
    s = st
    seen = []
    for k in range(int((te.SERVE_DELAY + 0.1) / te.DECISION_DT)):
        # take off ~0.3 s before contact: the serve is struck near the top of the jump
        a = jump if abs(k * te.DECISION_DT - (te.SERVE_DELAY - 0.32)) < 0.03 else aim
        s, ev, _ = stepper(V)(s, a)
        seen.append(ev)
    fast = max(float(e.launch_speed) for e in seen if bool(e.serve))
    assert fast > flat + 3.0 and float(s.ball_vel[0]) > 15


def test_server_rotation_between_partners():
    st = te.init_state(V, jax.random.PRNGKey(0), team=0)
    servers = [int(st.server)]
    for w in [0, 1, 1, 0, 1, 0, 0]:
        st = te.next_point(V, st._replace(winner=jnp.int32(w), phase=jnp.int32(te.OVER)))
        servers.append(int(st.server))
    # team 0: player 0 then 1; team 1: player 2 then 3; each team alternates when it wins the serve back
    assert servers == [0, 0, 2, 2, 1, 3, 0, 0]
    assert int(st.kick_team) == 0 and int(st.phase) == te.SET


def test_set_and_match_scoring():
    s = VolleyballScore()
    for _ in range(20):
        s.point(0)
        s.point(1)
    assert s.points == [20, 20] and s.sets == [0, 0]
    s.point(0)
    assert s.sets == [0, 0], "win by two"
    s.point(0)
    assert s.sets == [1, 0] and s.points == [0, 0] and s.new_set and s.server == 1, "the other team serves first"
    for _ in range(21):
        s.point(1)
    assert s.sets == [1, 1] and s.server == 0
    for _ in range(14):
        s.point(0)
    assert s.sets == [1, 1]
    s.point(0)
    assert s.sets == [2, 1] and s.winner == 0, "the deciding set is to 15"
    s.point(1)
    assert s.points == [0, 0], "no points after the match"


def test_env_vmaps():
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    st = jax.vmap(lambda k: te.init_state(V, k))(keys)
    st, ev, _ = jax.vmap(lambda s: te.step(V, s, jnp.zeros((4, te.ACT_DIM))))(st)
    assert jax.vmap(lambda s: te.observe(V, s))(st).shape == (3, 4, te.obs_dim(V))


@pytest.mark.parametrize("w", [0, 1])
def test_rewards_are_zero_sum_by_team(w):
    st = rally([0, 0, 3], [0, 0, 0])._replace(winner=jnp.int32(w))
    ev = te.Events(*[jnp.array(False)] * len(te.Events._fields))._replace(point_end=jnp.array(True))
    r = np.asarray(te.rewards(V, st, ev))
    sign = 1 if w == 0 else -1
    np.testing.assert_allclose(r, [sign, sign, -sign, -sign])
