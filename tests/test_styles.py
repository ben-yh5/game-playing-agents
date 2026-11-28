import json

import jax
import jax.numpy as jnp
import numpy as np

from sim import env, scripted
from sim.sports import BADMINTON, TENNIS
from train import evolve


def style(**kw):
    s = np.full(len(scripted.STYLE), 0.5, np.float32)
    for k, v in kw.items():
        s[scripted.STYLE.index(k)] = v
    return jnp.asarray(s)


def test_the_baseline_style_is_the_bot():
    st = env.init_state(TENNIS, jax.random.PRNGKey(0))
    k = jax.random.PRNGKey(3)
    np.testing.assert_allclose(scripted.action(TENNIS, st, 1, k), scripted.action(TENNIS, st, 1, k, style()))


def test_position_moves_where_a_player_waits():
    # the receiver waits for the serve at its home spot: deep for a baseliner, in for a net rusher
    st = env.init_state(TENNIS, jax.random.PRNGKey(0), server=0)
    st = st._replace(p_pos=jnp.zeros((2, 2)).at[:, 0].set(jnp.array([-12.0, 12.0])))
    k = jax.random.PRNGKey(1)
    back = scripted.action(TENNIS, st, 1, k, style(position=0.0))[0]
    up = scripted.action(TENNIS, st, 1, k, style(position=1.0))[0]
    assert up > back


def test_a_player_near_its_spot_stands_still():
    st = env.init_state(BADMINTON, jax.random.PRNGKey(0), server=0)
    home = jnp.array([[-3.3, 0.0], [3.3, 0.0]])
    a = scripted.action(BADMINTON, st._replace(p_pos=home + 0.05), 1, jax.random.PRNGKey(1))
    assert float(jnp.abs(a[:2]).max()) == 0.0


def test_style_tournament_evolves_styles_and_saves_them(tmp_path):
    cfg = evolve.EvoConfig(sport="badminton", engine="style", pop=4, rounds=1, points=1, max_steps=150,
                           eval_envs=2, hof_size=1, sigma=0.1)
    d = tmp_path / "s"
    evolve.play_seasons(cfg, d, 2, log=lambda *_: None)
    s2 = json.loads((d / "seasons" / "season_0002.json").read_text())
    assert s2["style_names"] == list(scripted.STYLE)
    assert all(len(p["style"]) == len(scripted.STYLE) for p in s2["players"])
    g = evolve.load_player(d, 2, s2["players"][0]["id"])
    assert g["s"].shape == (len(scripted.STYLE),) and 0.0 <= float(g["s"].min()) and float(g["s"].max()) <= 1.0
    evolve.play_seasons(cfg, d, 1, log=lambda *_: None)            # resumes
    assert (d / "seasons" / "season_0003.json").exists()
