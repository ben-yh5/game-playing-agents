"""Team styles (how the scripted teams play) and fatigue (players tire over a spell of running)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te, team_scripted as ts, traits as tr
from sim.team_sports import BASKETBALL as B, SOCCER_3V3 as S3, TEAM_SPORTS, VOLLEYBALL as V
from tests.test_team_soccer import idle, live

# the ball and the players' summed coordinates after 60 decisions of the bot before styles existed
# (soccer: since its kicks turn with the run)
ORIGINAL = {"soccer_3v3": ([8.892696380615234, 6.552352428436279, 0.11], 4.2227888107299805),
            "volleyball": ([2.616048812866211, -1.4797202348709106, 3.795670509338379], -4.096412181854248),
            "basketball": ([0.8492807745933533, 4.096831798553467, 1.5471023321151733], 13.70549201965332)}


@pytest.mark.parametrize("sport", list(TEAM_SPORTS))
def test_no_style_plays_exactly_like_the_original_bot(sport):
    sp = TEAM_SPORTS[sport]
    st = te.init_state(sp, jax.random.PRNGKey(3))
    step = jax.jit(lambda s, k: te.step(sp, s, jnp.concatenate([ts.team_action(sp, s, 0, k, None),
                                                                ts.team_action(sp, s, 1, jax.random.fold_in(k, 1))]))[0])
    for i in range(60):
        st = step(st, jax.random.PRNGKey(i))
    ball, ps = ORIGINAL[sport]
    np.testing.assert_allclose(np.asarray(st.ball_pos), ball, atol=1e-4)
    assert float(st.p_pos.sum()) == pytest.approx(ps, abs=1e-3)


def styled_games(sp, styles, seconds, seed=0):
    """Team 0 plays each style (one game per row) against an all-0.5 team, under jit(vmap).
    Returns per-decision events and the states before and after each step, all (T, E, ...)."""
    mid = jnp.full(len(ts.STYLES[sp.kind]), 0.5)

    def one(st, key, style):
        k0, k1 = jax.random.split(key)
        a = jnp.concatenate([ts.team_action(sp, st, 0, k0, style), ts.team_action(sp, st, 1, k1, mid)])
        st2, ev, _ = te.step(sp, st, a)
        return jax.lax.cond(ev.point_end, lambda s: te.next_point(sp, s), lambda s: s, st2), (ev, st, st2)

    @jax.jit
    def run(styles):
        E = styles.shape[0]
        st = jax.vmap(lambda k: te.init_state(sp, k))(jax.random.split(jax.random.PRNGKey(seed), E))
        body = lambda st, k: jax.vmap(one)(st, jax.random.split(k, E), styles)
        return jax.lax.scan(body, st, jax.random.split(jax.random.PRNGKey(seed + 1), int(seconds / te.DECISION_DT)))[1]
    return jax.tree_util.tree_map(np.asarray, run(jnp.asarray(styles, jnp.float32)))


def lo_hi(sp, name, n):
    """n games with style dimension `name` at 0, then n at 1; the other dimensions at 0.5."""
    s = np.full((2 * n, len(ts.STYLES[sp.kind])), 0.5, np.float32)
    s[:n, ts.STYLES[sp.kind].index(name)] = 0.0
    s[n:, ts.STYLES[sp.kind].index(name)] = 1.0
    return s


def test_styles_are_named_per_sport():
    assert set(ts.STYLES) == {sp.kind for sp in TEAM_SPORTS.values()}
    for names in ts.STYLES.values():
        assert 4 <= len(names) <= 6 and len(set(names)) == len(names)


@pytest.mark.parametrize("sport", list(TEAM_SPORTS))
def test_random_styles_run_under_jit_vmap(sport):
    sp = TEAM_SPORTS[sport]
    styles = np.random.default_rng(0).random((4, len(ts.STYLES[sp.kind])), np.float32)
    ev, _, after = styled_games(sp, styles, 1.0)
    assert ev.touch.shape == (20, 4, te.n_players(sp))
    assert np.isfinite(after.p_pos).all() and np.isfinite(after.ball_pos).all()


def test_long_range_soccer_teams_shoot_from_further_out():
    n = 16
    ev, before, _ = styled_games(S3, lo_hi(S3, "shooting_range", n), 120.0)
    N = S3.n
    shot = ev.touch[..., :N].any(-1) & ~ev.touch[..., N:].any(-1) & (ev.launch_speed > 21.0)
    d = np.linalg.norm(before.ball_pos[..., :2] - np.array([S3.half, 0.0]), axis=-1)
    lo, hi = d[:, :n][shot[:, :n]], d[:, n:][shot[:, n:]]
    assert len(lo) >= 5 and len(hi) > len(lo), "long-range teams shoot more"
    assert hi.mean() > lo.mean() + 2.5


def test_power_servers_serve_faster():
    n = 6
    ev, before, _ = styled_games(V, lo_hi(V, "serve_power", n), 40.0)
    ours = ev.serve & (before.kick_team == 0)
    lo, hi = ev.launch_speed[:, :n][ours[:, :n]], ev.launch_speed[:, n:][ours[:, n:]]
    assert len(lo) >= 10 and len(hi) >= 10
    assert hi.mean() > lo.mean() + 1.0


def test_three_point_heavy_basketball_teams_take_more_threes():
    n = 16
    ev, _, after = styled_games(B, lo_hi(B, "three_point", n), 60.0)
    shot = ev.shot[..., :B.n].any(-1)
    lo, hi = after.shot_val[:, :n][shot[:, :n]], after.shot_val[:, n:][shot[:, n:]]
    assert len(lo) >= 30 and len(hi) >= 30
    assert (hi == 2).mean() > (lo == 2).mean() + 0.25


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


def test_a_driver_gets_round_his_defender_and_the_others_keep_moving():
    # a check ball at the top, the defender square in front: the handler used to push him in a straight
    # line all the way to the basket while the other four stood still
    n = 16
    _, _, after = styled_games(B, np.full((n, len(ts.STYLES["basketball"])), 0.5, np.float32), 6.0)
    pos, spd = after.p_pos, np.linalg.norm(after.p_vel, axis=-1)          # (T, E, 6, 2), (T, E, 6)
    h = np.clip(after.holder, 0, None)
    T, E = h.shape
    hp = np.take_along_axis(pos, h[..., None, None], 2)[..., 0, :]
    d = np.linalg.norm(pos - hp[:, :, None], axis=-1)
    d[np.arange(T)[:, None], np.arange(E)[None], h] = 9.0
    near = d.argmin(-1)
    sv = lambda i: np.take_along_axis(spd, i[..., None], 2)[..., 0]
    others = spd.copy()
    others[np.arange(T)[:, None], np.arange(E)[None], h] = 0.0
    others[np.arange(T)[:, None], np.arange(E)[None], near] = 0.0
    glued = (after.holder >= 0) & (d.min(-1) < 0.75) & (sv(h) > 1.5) & (sv(near) > 1.5) & (others.max(-1) < 0.4)
    run = np.zeros(E, int)
    longest = np.zeros(E, int)
    for t in range(T):
        run = np.where(glued[t], run + 1, 0)
        longest = np.maximum(longest, run)
    assert longest.max() < int(1.0 / te.DECISION_DT), "no handler and defender glued together for a second"
    # on a drive the handler's teammates move too (a cut, a drift), not just stand on their spots
    mates = (np.arange(6)[None, None] // B.n == (h // B.n)[..., None]) & (np.arange(6)[None, None] != h[..., None])
    drive = (after.holder >= 0) & ~after.bb_hold & (np.linalg.norm(hp - np.array([B.basket_x, 0.0]), axis=-1) < 5.0)
    moving = (np.where(mates, spd, 0.0).max(-1) > 1.0)[drive]
    assert drive.sum() > 50 and moving.mean() > 0.5


def test_long_soccer_shots_score_less_often_than_short_ones():
    n = 24
    # (two minutes a game: shots from range are rarer since a kick behind the run got harder)
    ev, before, after = styled_games(S3, lo_hi(S3, "shooting_range", n)[n:], 120.0)
    N = S3.n
    shot = ev.touch[..., :N].any(-1) & ~ev.touch[..., N:].any(-1) & (ev.launch_speed > 21.0)
    d = np.linalg.norm(before.ball_pos[..., :2] - np.array([S3.half, 0.0]), axis=-1)
    goal = ev.goal & (after.winner == 0)
    w = int(2.5 / te.DECISION_DT)
    scored = np.zeros_like(shot)
    for t, e in zip(*np.nonzero(shot)):
        scored[t, e] = goal[t:t + w, e].any()
    short, long = shot & (d < 8.0), shot & (d > 11.0)
    assert short.sum() >= 15 and long.sum() >= 20
    assert scored[long].mean() < 0.1 and scored[short].mean() > scored[long].mean() + 0.15


def test_tight_on_ball_defence_gets_beaten_off_the_dribble_more():
    n = 24
    _, before, _ = styled_games(B, lo_hi(B, "def_pressure", n), 60.0)
    h = np.clip(before.holder, 0, None)
    basket = np.array([B.basket_x, 0.0])
    at = lambda i: np.take_along_axis(before.p_pos, i[..., None, None], 2)[..., 0, :]
    d, d_guard = np.linalg.norm(at(h) - basket, axis=-1), np.linalg.norm(at(np.clip(h - B.n, 0, None)) - basket, axis=-1)
    theirs = before.holder >= B.n                    # team 0's player k guards team 1's player k
    beaten = theirs & (d < 3.5) & (d_guard > d + 0.3)
    share = lambda sl: beaten[:, sl].sum() / theirs[:, sl].sum()
    assert share(slice(n, None)) > share(slice(0, n)) + 0.03
