"""Team styles (how the scripted teams play) and fatigue (players tire over a spell of running)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te, traits as tr
from sim.team_sports import BASKETBALL as B, SOCCER_3V3 as S3, TEAM_SPORTS
from tests.test_team_soccer import idle, live


@pytest.mark.parametrize("sport", list(TEAM_SPORTS))
def test_a_tiring_player_slows_after_a_long_sprint_and_a_tireless_one_does_not(sport):
    sp = TEAM_SPORTS[sport]
    P = te.n_players(sp)
    body = np.tile(tr.DEFAULT, (P, 1))
    body[0, 5] = 0.4                      # player 0 tires, player 1 never does
    if sport == "basketball":
        st = te.init_state(sp, jax.random.PRNGKey(0))._replace(phase=jnp.int32(te.PLAY), holder=jnp.int32(-1),
                                                                 ball_pos=jnp.array([-5.0, 7.0, 0.12]))
    else:
        st = live(sp, [-sp.half + 0.5, sp.hw - 0.5, sp.ball_r], [0, 0, 0])
    st = st._replace(body=jnp.asarray(body))
    spots = jnp.array([[-3.0, -2.0], [-3.0, 2.0]])
    run = idle(sp).at[0, 0].set(-1.0).at[1, 0].set(-1.0)       # flat out toward -x (team 0's own frame)
    step = jax.jit(lambda s: te.step(sp, s, run)[0])
    speeds = []
    for _ in range(int(25.0 / te.DECISION_DT)):
        # keep them running on the spot: put them back every step, velocity kept
        st = step(st._replace(p_pos=st.p_pos.at[0].set(spots[0]).at[1].set(spots[1])))
        speeds.append(np.linalg.norm(np.asarray(st.p_vel[:2]), axis=1))
    speeds = np.array(speeds)
    assert speeds[30, 0] > 0.95 * sp.p_vmax, "fresh at first"
    assert speeds[-1, 0] < 0.8 * sp.p_vmax, "tired after 25 s flat out"
    np.testing.assert_allclose(speeds[30:, 1], sp.p_vmax, rtol=1e-4)
    assert 0.5 < float(st.p_tired[0]) <= 1.0
