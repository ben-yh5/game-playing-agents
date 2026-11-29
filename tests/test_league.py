import json

from sim import scripted
from train import league, tactics


def test_rl_tournament_saves_seasons_the_site_can_read_and_resumes(tmp_path):
    cfg = league.LeagueConfig(sport="badminton", name="t", pop=4, envs=8, rollout_len=8, updates=1, groups=2,
                              points=1, max_steps=100, eval_envs=4, hof_size=2)
    d = tmp_path / "t"
    league.play_seasons(cfg, d, 1, log=lambda *_: None)
    league.play_seasons(cfg, d, 1, log=lambda *_: None)          # picks up where it stopped
    rows = [json.loads(l) for l in open(d / "evolution.jsonl")]
    assert [r["season"] for r in rows] == [1, 2]
    s2 = json.loads((d / "seasons" / "season_0002.json").read_text())
    assert sorted(p["rank"] for p in s2["players"]) == [1, 2, 3, 4]
    assert any(p["born"] == 1 for p in s2["players"]), "the bottom of season 1 was replaced"
    best = s2["players"][0]
    params = league.load_player(d, 2, best["id"])
    assert params["pi"][0]["w"].shape[0] == 38
    assert json.loads((d / "config.json").read_text())["engine"] == "rl"


def test_tactics_tournament_plays_tennis_with_planning_networks(tmp_path):
    cfg = league.LeagueConfig(sport="tennis", name="t", pop=4, envs=8, rollout_len=8, updates=1, groups=2,
                              points=1, max_steps=100, eval_envs=4, hof_size=2, tactics=True)
    d = tmp_path / "t"
    league.play_seasons(cfg, d, 2, log=lambda *_: None)
    s2 = json.loads((d / "seasons" / "season_0002.json").read_text())
    params = league.load_player(d, 2, s2["players"][0]["id"])
    assert params["pi"][0]["w"].shape[0] == tactics.OBS_DIM
    assert params["pi"][-1]["w"].shape[1] == len(scripted.TACTIC)
    assert json.loads((d / "config.json").read_text())["engine"] == "tactics"
