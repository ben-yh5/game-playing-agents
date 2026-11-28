"""Team observations: the same situation seen from either end, and with teammates relabelled,
gives the same per-player observations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te
from sim.team_sports import SOCCER_2V2, SOCCER_3V3, VOLLEYBALL

SPORTS = [SOCCER_2V2, SOCCER_3V3, VOLLEYBALL]


def busy_state(sp):
    """A mid-play state with every per-player field different."""
    P = te.n_players(sp)
    k = jax.random.split(jax.random.PRNGKey(7), 6)
    st = te.init_state(sp, k[0])
    side = jnp.where(jnp.arange(P) < sp.n, -1.0, 1.0)
    pos = jax.random.uniform(k[1], (P, 2), minval=0.5, maxval=0.9) * jnp.array([sp.half, sp.hw])
    pos = pos * jnp.stack([side, jnp.where(jnp.arange(P) % 2 == 0, 1.0, -1.0)], 1)
    st = st._replace(
        phase=jnp.int32(te.PLAY), ball_pos=jnp.array([1.3, -0.7, 1.9]), ball_vel=jnp.array([-6.0, 2.0, 3.0]),
        p_pos=pos, p_vel=jax.random.normal(k[2], (P, 2)), p_z=jax.random.uniform(k[3], (P,)) * 0.3,
        p_vz=jax.random.normal(k[4], (P,)), p_touch=jax.random.uniform(k[5], (P,)),
        p_recover=jnp.linspace(0.0, 0.5, P), last_touch=jnp.int32(P - 1), touches=jnp.int32(2),
        server=jnp.int32(1), kick_team=jnp.int32(1), first_kick=jnp.int32(1), srv_last=jnp.array([0, 1], jnp.int32),
        goals=jnp.array([2, 1], jnp.int32), clock=jnp.float32(50.0),
    )
    return te._update_pred(sp, st)


def relabel(sp, st, perm):
    """New player k is old player perm[k] (perm must be its own inverse)."""
    perm = jnp.asarray(perm)
    mp = lambda i: jnp.where(i >= 0, perm[jnp.clip(i, 0)], i)
    return st._replace(
        p_pos=st.p_pos[perm], p_vel=st.p_vel[perm], p_z=st.p_z[perm], p_vz=st.p_vz[perm],
        p_touch=st.p_touch[perm], p_recover=st.p_recover[perm],
        holder=mp(st.holder), last_touch=mp(st.last_touch), server=mp(st.server),
    )


def rotate(sp, st):
    """The same situation seen from the other end: rotate 180 degrees and swap the teams."""
    N, P = sp.n, te.n_players(sp)
    perm = jnp.concatenate([jnp.arange(N, P), jnp.arange(N)])
    f3 = jnp.array([-1.0, -1.0, 1.0])
    st = relabel(sp, st, perm)
    return st._replace(
        ball_pos=st.ball_pos * f3, ball_vel=st.ball_vel * f3, p_pos=-st.p_pos, p_vel=-st.p_vel,
        kick_team=1 - st.kick_team, first_kick=1 - st.first_kick, srv_last=st.srv_last[::-1],
        goals=st.goals[::-1], pred=st.pred * f3,
    ), perm


@pytest.mark.parametrize("sp", SPORTS, ids=lambda s: s.name)
def test_observations_are_symmetric_between_teams(sp):
    st = busy_state(sp)
    rot, perm = rotate(sp, st)
    np.testing.assert_allclose(te.observe(sp, rot)[perm], te.observe(sp, st), atol=1e-5)


@pytest.mark.parametrize("sp", SPORTS, ids=lambda s: s.name)
def test_observations_do_not_depend_on_teammate_order(sp):
    st = busy_state(sp)
    # swap two teammates in each team (outfield players when there is a keeper)
    a = 1 if sp.keeper else 0
    perm = np.arange(te.n_players(sp))
    for base in (0, sp.n):
        perm[[base + a, base + a + 1]] = perm[[base + a + 1, base + a]]
    swapped = relabel(sp, st, perm)
    np.testing.assert_allclose(te.observe(sp, swapped)[perm], te.observe(sp, st), atol=1e-6)


def test_holder_and_keeper_flags_follow_the_player():
    sp = SOCCER_3V3
    st = busy_state(sp)._replace(holder=jnp.int32(sp.n))      # team 1's keeper holds the ball
    o = te.observe(sp, st)
    g = te.obs_dim(sp) - te.N_GAME
    assert float(o[sp.n, g + 3]) == 1.0 and float(o[sp.n + 1, g + 4]) == 1.0 and float(o[0, g + 5]) == 1.0
    assert float(o[0, 7]) == 1.0 and float(o[1, 7]) == 0.0     # own keeper flag
