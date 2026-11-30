import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted, traits as tr
from sim.sports import TABLE_TENNIS, TENNIS
from train import tactics

sp = TENNIS


def plan(sport="tennis", **kw):
    t = np.zeros(env.TACTIC_DIM, np.float32)
    for k, v in kw.items():
        t[scripted.TACTICS[sport].index(k)] = v
    return jnp.asarray(t)


_steps = {}


def _step(sp, st, key, plans):
    if sp.name not in _steps:
        def f(st, key, plans):
            st = tactics.hold(st, plans, tactics.deciding(st))
            st2, ev, _ = env.step(sp, st, tactics.play(sp, st, key))
            return jax.lax.cond(ev.point_end, lambda s: env.next_point(sp, s), lambda s: s, st2), ev
        _steps[sp.name] = jax.jit(f)
    return _steps[sp.name](st, key, plans)


def rally(p0, p1, steps=3000, seed=0, sp=TENNIS):
    """Player 0's landing spots (its own frame), its hits and decisions, vs a fixed-plan player 1."""
    st = env.with_bodies(env.init_state(sp, jax.random.PRNGKey(seed)), np.stack([tr.DEFAULT] * 2))
    key = jax.random.PRNGKey(seed + 1)
    plans = jnp.stack([p0, p1])
    lands, hits, decisions, points, last = [], 0, 0, 0, -1
    for _ in range(steps):
        key, k = jax.random.split(key)
        decisions += int(tactics.deciding(st)[0])
        st, ev = _step(sp, st, k, plans)
        hits += int(ev.hit[0])
        points += int(ev.point_end)
        if bool(ev.hit.any()):
            last = int(np.argmax(np.asarray(ev.hit)))
        if bool(ev.bounce) and last == 0 and st.bounces == 1 and float(st.ball_pos[0]) > 0:
            lands.append(np.asarray(st.ball_pos[:2]) * env.M[0])
    return np.array(lands).reshape(-1, 2), hits, decisions, points


def test_a_plan_sets_where_the_shots_land():
    deep, _, _, _ = rally(plan(depth=0.8), plan())
    short, _, _, _ = rally(plan(depth=-0.8), plan())
    right, _, _, _ = rally(plan(side=0.8), plan())
    left, _, _, _ = rally(plan(side=-0.8), plan())
    assert len(deep) > 10 and len(short) > 10
    assert np.median(deep[:, 0]) > np.median(short[:, 0]) + 3.0
    assert np.median(right[:, 1]) > np.median(left[:, 1]) + 2.0


def test_the_middle_plan_keeps_a_rally_going():
    _, hits, _, points = rally(plan(), plan())
    # players who see perfectly rarely miss a middle plan, so few points finish in the time
    assert points >= 2 and hits / points > 2.0


def test_a_player_decides_once_per_shot_it_faces():
    _, hits, decisions, points = rally(plan(), plan())
    # one decision per point set up (serves and second serves) and one per opponent shot read
    assert decisions <= 2 * points + hits + 5
    assert decisions >= points + 0.5 * hits


def test_wait_moves_where_a_player_waits():
    st = env.init_state(sp, jax.random.PRNGKey(0), server=0)
    st = st._replace(p_pos=jnp.zeros((2, 2)).at[:, 0].set(jnp.array([-12.0, 12.0])))
    k = jax.random.PRNGKey(1)
    back = scripted.action(sp, st, 1, k, tactic=plan(wait=-1.0))[0]
    up = scripted.action(sp, st, 1, k, tactic=plan(wait=1.0))[0]
    assert up > back


def test_the_site_plays_a_tactics_player(tmp_path, monkeypatch):
    import json

    from server import app, runs
    from train import league

    cfg = league.LeagueConfig(sport="tennis", name="t", pop=4, envs=8, rollout_len=8, updates=1, groups=2,
                              points=1, max_steps=100, eval_envs=4, hof_size=2, tactics=True)
    league.play_seasons(cfg, tmp_path / "t", 1, log=lambda *_: None)
    monkeypatch.setattr(app, "RUNS", tmp_path)
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    assert runs.is_tournament(tmp_path / "t")
    pid = json.loads((tmp_path / "t" / "seasons" / "season_0001.json").read_text())["players"][0]["id"]
    s = app.Session("tennis", [f"evo/t/1/{pid}", "scripted"])
    events = []
    for _ in range(40):
        events += s.advance(60)[1]
    assert sum(e["type"] == "hit" and e["player"] == 0 for e in events) > 3


def test_no_planned_serve_is_unreturnable():
    """The first RL tennis run learned fast serves out near the box's sideline that handed returners
    almost never got back (one-shot points); planned serves now stay returnable most of the time."""
    from train.ppo import reset_envs
    n = 256

    def returned(p):
        @jax.jit
        @jax.vmap
        def step(st, key):
            k0, k1 = jax.random.split(key)
            st = tactics.hold(st, jnp.stack([p, p]), tactics.deciding(st))
            a = jnp.stack([scripted.action(sp, st, 0, k0, tactic=st.tactic[0]), scripted.action(sp, st, 1, k1)])
            return env.step(sp, st, a)[:2]

        st = reset_envs(sp, jax.random.PRNGKey(0), n, tr.sample(np.random.default_rng(0), 2 * n).reshape(n, 2, -1))
        st = jax.vmap(lambda s: env.next_point(sp, s._replace(point_idx=jnp.int32(-1))))(st)    # player 0 serves
        back, done = np.zeros(n, bool), np.zeros(n, bool)
        for k in range(120):
            st, ev = step(st, jax.random.split(jax.random.PRNGKey(k), n))
            hit, end = np.asarray(ev.hit[:, 1]), np.asarray(ev.point_end)
            back |= ~done & hit
            done |= hit | end
        return back[done].mean()

    assert returned(plan(side=1.0, pace=1.0)) > 0.55
    assert returned(plan()) > 0.9


def test_a_table_tennis_plan_sets_depth_side_and_spin():
    tt = TABLE_TENNIS
    deep, _, _, _ = rally(plan("table_tennis", depth=0.9), plan("table_tennis"), 2000, sp=tt)
    short, _, _, _ = rally(plan("table_tennis", depth=-0.9), plan("table_tennis"), 2000, sp=tt)
    right, _, _, _ = rally(plan("table_tennis", side=0.9), plan("table_tennis"), 2000, sp=tt)
    left, _, _, _ = rally(plan("table_tennis", side=-0.9), plan("table_tennis"), 2000, sp=tt)
    assert len(deep) > 10 and len(short) > 10
    assert np.median(deep[:, 0]) > np.median(short[:, 0]) + 0.4
    assert np.median(right[:, 1]) > np.median(left[:, 1]) + 0.6
    _, hits, _, points = rally(plan("table_tennis"), plan("table_tennis"), 2000, sp=tt)
    assert points > 5 and hits / points > 2.0


def test_tournament_plans_carry_some_of_the_training_noise():
    """Always taking their average plan, trained table tennis players never missed (89% of rallies
    between the first run's top players timed out); with all the training noise they mostly missed."""
    from train import networks as nets

    p = nets.init_params(jax.random.PRNGKey(0), tactics.OBS_DIM, env.TACTIC_DIM)
    obs = jnp.zeros(tactics.OBS_DIM)
    keys = jax.random.split(jax.random.PRNGKey(1), 2000)
    spread = {}
    for sport, noise in tactics.NOISE.items():
        plans = jax.vmap(lambda k: tactics.choose(p, obs, k, noise))(keys)
        spread[sport] = float(plans.std(0).mean() / jnp.exp(nets.log_std(p)).mean())
        assert float(jnp.abs(plans).max()) <= 1.0
    assert 0.6 < spread["table_tennis"] < 0.85
    assert 0.15 < spread["tennis"] < 0.35
