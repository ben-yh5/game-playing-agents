"""Tournament mechanics on tiny populations (seconds, not a real run)."""
import json

import numpy as np
import pytest

from train import evolve


def tiny(sport="table_tennis", **kw):
    base = dict(pop=16, rounds=2, points=3, max_steps=200, hidden=8, hof_size=2, eval_envs=4)
    return evolve.EvoConfig(sport=sport, **{**base, **kw})


def rows(run):
    return [json.loads(l) for l in (run / "evolution.jsonl").read_text().splitlines()]


def season(run, s):
    return json.loads((run / "seasons" / f"season_{s:04d}.json").read_text())


def test_breed_keeps_shapes_and_mutates():
    cfg = tiny()
    rng = np.random.default_rng(0)
    parents = evolve.random_genomes(rng, 6, cfg)
    kids, p1, p2 = evolve.breed(rng, parents, np.arange(6), 10, cfg)
    assert [k["w"].shape for k in kids] == [(10,) + l["w"].shape[1:] for l in parents]
    assert not np.allclose(kids[0]["w"], parents[0]["w"][p1])        # mutated
    assert ((p2 == -1) | ((p2 >= 0) & (p2 < 6))).all()


def test_sigma_zero_children_are_exact_copies():
    cfg = tiny(sigma=0.0, crossover=0.0)
    rng = np.random.default_rng(0)
    parents = evolve.random_genomes(rng, 4, cfg)
    kids, p1, _ = evolve.breed(rng, parents, np.arange(4), 5, cfg)
    np.testing.assert_array_equal(kids[0]["w"], parents[0]["w"][p1])


def test_swiss_pairs_everyone_once_and_neighbours_by_score():
    rng = np.random.default_rng(1)
    score = np.array([3, 0, 2, 2, 1, 0, 3, 1], float)
    a, b = evolve.swiss_pairs(rng, score)
    assert sorted(np.concatenate([a, b]).tolist()) == list(range(8))
    assert (np.abs(score[a] - score[b]) <= 1).all()


def test_seasons_save_and_replace_the_bottom_half(tmp_path):
    run = evolve.play_seasons(tiny(), tmp_path / "t", 2, log=lambda *_: None)
    r = rows(run)
    assert [x["season"] for x in r] == [1, 2]
    assert 0.0 <= r[1]["pop_vs_season1"] <= 1.0 and r[1]["champ_vs_hof"] is not None
    s1, s2 = season(run, 1), season(run, 2)
    top_half = {p["id"] for p in s1["players"] if p["rank"] <= 8}
    assert top_half <= set(s2["pop_order"])                          # survivors return
    new = [p for p in s2["players"] if p["born"] == 1]
    assert len(new) == 8 and sum(p["parents"] == [-1, -1] for p in new) == 2
    by_id = {p["id"]: p for p in s1["players"]}
    for p in new:                                                    # children carry their parent's bloodline
        assert p["lineage"] == (by_id[p["parents"][0]]["lineage"] if p["parents"][0] >= 0 else p["id"])
    g = evolve.load_player(run, 2, s2["players"][0]["id"])
    assert g[0]["w"].shape == (evolve.env.OBS_DIM_TRAITS, 8)          # bodies are on by default


def test_continuing_picks_up_where_it_left_off_with_new_settings(tmp_path):
    run = evolve.play_seasons(tiny(), tmp_path / "t", 2, log=lambda *_: None)
    s2_ids = season(run, 2)["pop_order"]
    evolve.play_seasons(tiny(pop=24, sigma=0.0, newcomers=0.25), run, 1, log=lambda *_: None)
    r = rows(run)
    assert [x["season"] for x in r] == [1, 2, 3]
    assert r[2]["cfg"]["pop"] == 24 and r[2]["cfg"]["sigma"] == 0.0
    s3 = season(run, 3)
    assert len(s3["pop_order"]) == 24
    assert sum(p["born"] == 2 and p["parents"] == [-1, -1] for p in s3["players"]) == 6     # 25% newcomers
    top = [p["id"] for p in season(run, 2)["players"][:8]]
    assert set(top) <= set(s3["pop_order"]) and set(s3["pop_order"]) - set(s2_ids)        # same lineage, new rookies
    segs = [json.loads(l) for l in (run / "segments.jsonl").read_text().splitlines()]
    assert [(s["from"], s["to"]) for s in segs] == [(1, 2), (3, 3)]


def test_fixed_settings_cannot_change(tmp_path, monkeypatch):
    monkeypatch.setattr(evolve, "RUNS", tmp_path)
    evolve.play_seasons(tiny(name="t"), tmp_path / "t", 1, log=lambda *_: None)
    with pytest.raises(ValueError):
        evolve.resolve_config("t", {"name": "t", "hidden": 16})
    assert evolve.resolve_config("t", {"name": "t", "sigma": 0.1}).sigma == 0.1


@pytest.mark.parametrize("sport", ["soccer_3v3", "volleyball", "basketball", "tennis", "badminton", "pickleball"])
def test_every_sport_plays_a_tournament(tmp_path, sport):
    cfg = tiny(sport, pop=4, rounds=1, points=1, max_steps=100)
    run = evolve.play_seasons(cfg, tmp_path / sport, 2, log=lambda *_: None)
    r = rows(run)
    assert len(r) == 2 and 0.0 <= r[1]["top10_vs_bot"] <= 1.0
    g = evolve.load_player(run, 2, season(run, 2)["players"][0]["id"])
    assert g[0]["w"].shape[0] == evolve.obs_dim(sport, True)


def test_players_are_born_with_human_bodies_and_children_inherit(tmp_path):
    run = evolve.play_seasons(tiny(pop=32), tmp_path / "t", 2, log=lambda *_: None)
    s1, s2 = season(run, 1), season(run, 2)
    h = np.array([p["body"][0][0] for p in s1["players"]])
    assert 1.4 < h.min() and h.max() < 2.1 and 1.6 < h.mean() < 1.8
    by_id = {p["id"]: p for p in s1["players"]}
    for p in s2["players"]:
        if p["born"] == 1 and p["parents"][0] >= 0:          # a child resembles its parents
            parent = by_id[p["parents"][0]]["body"][0][0]
            other = by_id[p["parents"][1]]["body"][0][0] if p["parents"][1] >= 0 else parent
            assert abs(p["body"][0][0] - (parent + other) / 2) < 0.12
    r = rows(run)
    assert 1.5 < r[1]["mean_height"] < 1.9 and 0.0 <= r[1]["left_share"] <= 1.0
    assert evolve.load_player(run, 2, s2["players"][0]["id"])[0]["w"].shape[0] == evolve.env.OBS_DIM_TRAITS


def test_tournaments_from_before_bodies_keep_the_old_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(evolve, "RUNS", tmp_path)
    run = evolve.play_seasons(tiny(name="old", traits=False), tmp_path / "old", 1, log=lambda *_: None)
    cfg = json.loads((run / "config.json").read_text())
    del cfg["traits"]                                        # as written before bodies existed
    (run / "config.json").write_text(json.dumps(cfg))
    c = evolve.resolve_config("old", {"name": "old"})
    assert c.traits is False
    evolve.play_seasons(c, run, 1, log=lambda *_: None)
    s2 = season(run, 2)
    assert evolve.load_player(run, 2, s2["players"][0]["id"])[0]["w"].shape[0] == evolve.env.OBS_DIM
    assert all(p["body"][0][2] == 0.0 for p in s2["players"])    # no bodies: the default, handless player
