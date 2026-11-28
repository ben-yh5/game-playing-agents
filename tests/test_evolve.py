"""Season mechanics on a tiny population (seconds, not an evolution run)."""
import json

import numpy as np

from train import evolve


def tiny(**kw):
    return evolve.EvoConfig(pop=16, rounds=2, points=3, max_steps=200, seasons=2, hidden=8,
                            hof_size=2, eval_points=4, eval_envs=4, **kw)


def test_breed_keeps_shapes_and_mutates():
    cfg = tiny()
    rng = np.random.default_rng(0)
    parents = evolve.random_genomes(rng, 6, cfg)
    kids, p1, p2 = evolve.breed(rng, parents, np.arange(6), 10, cfg)
    assert [k["w"].shape for k in kids] == [(10,) + l["w"].shape[1:] for l in parents]
    assert not np.allclose(kids[0]["w"], parents[0]["w"][p1])        # mutated
    assert ((p2 == -1) | ((p2 >= 0) & (p2 < 6))).all()


def test_swiss_pairs_everyone_once_and_neighbours_by_score():
    rng = np.random.default_rng(1)
    score = np.array([3, 0, 2, 2, 1, 0, 3, 1], float)
    a, b = evolve.swiss_pairs(rng, score)
    assert sorted(np.concatenate([a, b]).tolist()) == list(range(8))
    assert (np.abs(score[a] - score[b]) <= 1).all()


def test_seasons_run_save_and_replace_the_bottom_half(tmp_path):
    cfg = tiny()
    run = evolve.evolve(cfg, tmp_path / "evo", log=lambda *_: None)
    rows = [json.loads(l) for l in (run / "evolution.jsonl").read_text().splitlines()]
    assert [r["season"] for r in rows] == [1, 2]
    assert 0.0 <= rows[0]["champ_vs_bot"] <= 1.0 and rows[1]["champ_vs_hof"] is not None
    assert 0.0 <= rows[1]["pop_vs_season1"] <= 1.0 and 0.0 <= rows[1]["top10_vs_bot"] <= 1.0
    assert abs(sum(rows[0]["lineages"].values()) - 0.5) < 1e-6        # 16 founders, top 8 shown at 1/16 each
    s1 = json.loads((run / "seasons" / "season_0001.json").read_text())
    s2 = json.loads((run / "seasons" / "season_0002.json").read_text())
    top_half = {p["id"] for p in s1["players"] if p["rank"] <= 8}
    assert top_half <= set(s2["pop_order"])                     # survivors return
    new = [p for p in s2["players"] if p["born"] == 1]
    assert len(new) == 8                                         # 6 children + 2 newcomers (10% rounded)
    assert sum(p["parents"] == [-1, -1] for p in new) == 2
    by_id = {p["id"]: p for p in s1["players"]}
    for p in new:                                                    # children carry their parent's bloodline
        if p["parents"][0] >= 0:
            assert p["lineage"] == by_id[p["parents"][0]]["lineage"]
        else:
            assert p["lineage"] == p["id"]
    g = evolve.load_player(run, 2, s2["players"][0]["id"])
    assert g[0]["w"].shape == (evolve.env.OBS_DIM, 8)
