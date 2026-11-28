"""Team players' bodies: height and arm span set the reach, the hand the strong side; the
volleyball serve is tossed; observations with traits; tournaments with bodies."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import team_env as te, team_scripted as ts, traits as tr
from sim.team_sports import BASKETBALL as B, SOCCER_3V3 as S3, TEAM_SPORTS, VOLLEYBALL as V
from tests import test_team_basketball as tb, test_team_obs as to, test_team_volleyball as tv
from tests.test_team_soccer import idle, live, stepper
from train import evolve


def bodies(sp, i, body):
    """Everyone default, player i with this body."""
    return jnp.asarray(np.tile(tr.DEFAULT, (te.n_players(sp), 1))).at[i].set(jnp.asarray(tr.pad([body])[0]))


TALL, SHORT = [2.0, 2.05, 1.0], [1.6, 1.58, 1.0]


def test_default_bodies_play_exactly_as_without():
    for sp in TEAM_SPORTS.values():
        def roll(st):
            out = []
            for k in range(30):
                a = jnp.concatenate([ts.team_action(sp, st, t, jax.random.PRNGKey(10 * k + t)) for t in (0, 1)])
                st, _, _ = stepper(sp)(st, a)
                out.append(np.asarray(st.ball_pos))
            return np.array(out)
        st = te.init_state(sp, jax.random.PRNGKey(1))
        same = te.with_bodies(sp, st, np.tile(tr.DEFAULT, (te.n_players(sp), 1)))
        np.testing.assert_array_equal(roll(same), roll(st))


@pytest.mark.parametrize("body,reaches", [(TALL, True), (tr.DEFAULT, False), (SHORT, False)])
def test_volleyball_reach_grows_with_height_and_span(body, reaches):
    st = tv.rally([-6.0, 3.0, V.reach_z + V.reach_r + 0.05], [0, 0, 0], last=2, touches=3)   # just over a default head
    st = st._replace(body=bodies(V, 0, body))
    _, ev, _ = stepper(V)(st, tv.touch(0))
    assert bool(ev.touch[0]) == reaches


def test_volleyball_tall_player_blocks_higher():
    def blocks(body):
        st = tv.rally([0.6, 0.2, 3.3], [-14.0, 0, -1.0], last=2, touches=3)
        st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-0.45, 0.0])), p_z=st.p_z.at[0].set(0.6),
                         p_vz=st.p_vz.at[0].set(0.1), body=bodies(V, 0, body))
        s, seen = st, []
        for _ in range(3):
            s, ev, _ = stepper(V)(s, idle(V))
            seen.append(bool(ev.block[0]))
        return any(seen)
    assert blocks(TALL) and not blocks(tr.DEFAULT)


def test_soccer_long_legs_reach_further_and_tall_players_head_higher():
    sp = S3
    kick = idle(sp).at[1, 3].set(1.0).at[1, 6].set(1.0)
    st = live(sp, [0.8, 0.0, sp.ball_r], [0, 0, 0])
    st = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([0.0, 0.0])))
    assert not bool(stepper(sp)(st, kick)[1].touch[1])
    assert bool(stepper(sp)(st._replace(body=bodies(sp, 1, [1.75, 1.95, 1.0])), kick)[1].touch[1])
    head = st._replace(ball_pos=jnp.array([0.3, 0.0, 2.1]))
    assert not bool(stepper(sp)(head, kick)[1].touch[1])
    assert bool(stepper(sp)(head._replace(body=bodies(sp, 1, TALL)), kick)[1].touch[1])


def test_basketball_tall_player_catches_higher_and_shoots_from_higher():
    st = tb.free([0.0, 0.0, 2.6], [0, 0, 0.5], p_pos=tb.FAR.at[1].set(jnp.array([0.0, 0.3])))
    _, ev, _ = stepper(B)(st, idle(B))
    assert not bool(ev.catch[1])
    _, ev, _ = stepper(B)(st._replace(body=bodies(B, 1, TALL)), idle(B))
    assert bool(ev.catch[1])
    shoot = idle(B).at[0, 3].set(1.0).at[0, 4].set(0.0).at[0, 5].set(0.0)
    z = []
    for body in (tr.DEFAULT, TALL):
        s = tb.with_ball(0, [-2.0, 0.0])
        s = te.with_bodies(B, s, bodies(B, 0, body))
        s, ev, (fr, evs) = jax.jit(lambda s, a: te.step(B, s, a, collect_frames=True))(s, shoot)
        assert bool(ev.shot[0])
        z.append(float(fr[0][int(np.argmax(np.asarray(evs.shot)[:, 0]))][2]))
    assert z[1] - z[0] == pytest.approx(B.shot_z * (2.0 / 1.75 - 1.0), abs=0.05)


def spread(st, act, sp, who, n=256):
    """Spread (std, degrees) of the launch direction over many substep keys."""
    f = jax.jit(jax.vmap(lambda k: te.substep(sp, st, act, k)))
    new, ev = f(jax.random.split(jax.random.PRNGKey(0), n))
    assert bool(np.asarray(ev.touch)[:, who].all())
    v = np.asarray(new.ball_vel)
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])).std()


def test_soccer_weak_foot_kick_is_less_accurate():
    sp = S3
    st = live(sp, [0.0, 0.4, sp.ball_r], [0, 0, 0])       # the ball left of a kick toward +x
    st = st._replace(p_pos=st.p_pos.at[1].set(jnp.array([0.0, 0.0])))
    kick = idle(sp).at[1, 3].set(1.0).at[1, 4].set(-1.0).at[1, 6].set(1.0)
    right = spread(st._replace(body=bodies(sp, 1, [1.75, 1.75, 1.0])), kick, sp, 1)
    left = spread(st._replace(body=bodies(sp, 1, [1.75, 1.75, -1.0])), kick, sp, 1)
    none = spread(st, kick, sp, 1)
    assert right > 1.4 * left and left == pytest.approx(none, rel=0.15)


def test_volleyball_spike_off_the_hitting_arm_is_less_accurate():
    # team 0 (attacking +x, right = -y) in the air with the ball on its +y (left) side
    st = tv.rally([-3.0, 0.5, 2.8], [0, 0, 0], last=1, touches=2)
    st = st._replace(p_pos=st.p_pos.at[0].set(jnp.array([-3.0, 0.0])), p_z=st.p_z.at[0].set(0.5))
    hit = tv.touch(0, speed=-1.0, elev=0.0)
    right = spread(st._replace(body=bodies(V, 0, [1.75, 1.75, 1.0])), hit, V, 0)
    left = spread(st._replace(body=bodies(V, 0, [1.75, 1.75, -1.0])), hit, V, 0)
    assert right > 1.3 * left


def serve(body=tr.DEFAULT, jump_toss=False, seconds=2.0):
    """A standing serve by team 0's player 0: ball heights per substep and the strike."""
    st = te.with_bodies(V, te.init_state(V, jax.random.PRNGKey(2), team=0), bodies(V, 0, body))
    a = idle(V).at[0, 4].set(0.5).at[0, 6].set(1.0).at[0, 3].set(1.0 if jump_toss else -1.0)
    f = jax.jit(lambda s, a: te.step(V, s, a, collect_frames=True))
    y0 = float(st.ball_pos[1])
    zs, t = [], 0.0
    for _ in range(int(seconds / te.DECISION_DT)):
        st, ev, (fr, evs) = f(st, a)
        b = np.asarray(fr[0])
        if bool(ev.serve):
            k = int(np.argmax(np.asarray(evs.serve)))
            zs += list(b[:k + 1, 2])
            return np.array(zs), b[k], t + (k + 1) * te.DT, y0
        zs += list(b[:, 2])
        t += te.DECISION_DT
    raise AssertionError("never served")


def test_the_serve_is_tossed_and_struck_on_the_way_down():
    zs, at, t, _ = serve()
    zc = V.serve_z
    assert zs[0] < zc - 0.5, "the toss leaves the hand below the contact point"
    assert zc + 0.5 < zs.max() < zc + 1.0, "rises over it"
    # zs[-1] is just after the strike, zs[-2] the substep it was struck
    assert zs[-2] == pytest.approx(zc, abs=0.05) and zs[-3] > zs[-2], "struck coming down, at the hand"
    assert te.SERVE_DELAY - 0.1 < t < te.SERVE_DELAY + 0.1
    jz, jat, jt, _ = serve(jump_toss=True)
    assert jz.max() > zs.max() + 0.8 and jt > t + 0.2, "the jump-serve toss goes higher"
    assert jat[0] > at[0] + 0.3, "and in front"


def test_a_tall_server_strikes_higher_and_a_lefty_tosses_on_the_left():
    zs, _, _, y_right = serve([2.0, 2.0, 1.0])
    assert zs[-2] == pytest.approx(V.serve_z * 2.0 / 1.75, abs=0.05)
    _, _, _, y_left = serve([1.75, 1.75, -1.0])
    # team 0 faces +x: the right shoulder is at -y
    assert y_left - y_right == pytest.approx(2 * te.TOSS_SIDE, abs=1e-5)


@pytest.mark.parametrize("sp", [S3, V], ids=lambda s: s.name)
def test_trait_observations_are_symmetric_and_order_free(sp):
    rng = np.random.default_rng(0)
    st = to.busy_state(sp)._replace(body=jnp.asarray(tr.sample(rng, te.n_players(sp))))
    o = te.observe(sp, st, traits=True)
    assert o.shape == (te.n_players(sp), te.obs_dim(sp, True))
    rot, perm = to.rotate(sp, st)
    rot = rot._replace(body=st.body[perm])
    np.testing.assert_allclose(te.observe(sp, rot, traits=True)[perm], o, atol=1e-5)
    a = 1 if sp.keeper else 0
    perm = np.arange(te.n_players(sp))
    for base in (0, sp.n):
        perm[[base + a, base + a + 1]] = perm[[base + a + 1, base + a]]
    sw = to.relabel(sp, st, perm)._replace(body=st.body[perm])
    np.testing.assert_allclose(te.observe(sp, sw, traits=True)[perm], o, atol=1e-5)


def test_trait_observations_append_the_bodies():
    rng = np.random.default_rng(1)
    for sp in (S3, B):
        st = to.busy_state(sp)._replace(body=jnp.asarray(tr.sample(rng, te.n_players(sp))))
        o, base = np.asarray(te.observe(sp, st, traits=True)), np.asarray(te.observe(sp, st))
        d = te.obs_dim(sp)
        np.testing.assert_array_equal(o[:, :d], base)
        b = np.asarray(st.body)
        np.testing.assert_allclose(o[:, d:d + 3], np.stack([(b[:, 0] - 1.75) / 0.1, (b[:, 1] - 1.75) / 0.1,
                                                            b[:, 2]], 1), atol=1e-5)
        assert set(np.round(o[0, d + 3:], 4)) == set(np.round((b[1:, 0] - 1.75) / 0.1, 4))


@pytest.mark.parametrize("sport", list(TEAM_SPORTS))
def test_team_tournament_with_bodies(tmp_path, sport):
    sp = TEAM_SPORTS[sport]
    cfg = evolve.EvoConfig(sport=sport, pop=8, rounds=1, points=1, max_steps=60, hidden=8, hof_size=1,
                           eval_envs=2, traits=True)
    run = evolve.play_seasons(cfg, tmp_path / sport, 2, log=lambda *_: None)
    s1, s2 = (json.loads((run / "seasons" / f"season_{s:04d}.json").read_text()) for s in (1, 2))
    assert all(np.shape(p["body"]) == (sp.n, tr.DIM) for p in s2["players"])
    assert len({p["body"][0][0] for p in s1["players"]}) > 1, "sampled, not the default body"
    by_id = {p["id"]: p for p in s1["players"]}
    for p in s2["players"]:
        if p["born"] == 1 and p["parents"][0] >= 0:
            parent = np.array(by_id[p["parents"][0]]["body"])[:, 0]
            other = np.array(by_id[p["parents"][1]]["body"])[:, 0] if p["parents"][1] >= 0 else parent
            assert np.abs(np.array(p["body"])[:, 0] - (parent + other) / 2).max() < 0.12
    g = evolve.load_player(run, 2, s2["players"][0]["id"])
    assert g[0]["w"].shape[0] == te.obs_dim(sp, True)
    assert evolve.load_body(run, 2, s2["players"][0]["id"], sp.n).shape == (sp.n, tr.DIM)
