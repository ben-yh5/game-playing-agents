from server import app, tournament as T


def test_a_tournament_seeds_sixteen_bots_and_fills_the_bracket_from_winners(tmp_path):
    t = T.new(tmp_path, "table_tennis", ["rand/table_tennis/5"], seed=0)
    assert len(t["entrants"]) == 16 and t["entrants"][0]["seed"] == 1
    assert "rand/table_tennis/5" in [e["id"] for e in t["entrants"]]
    first = t["rounds"][0]
    assert len(first) == 8 and all(None not in m["ab"] for m in first)
    seed_of = {e["id"]: e["seed"] for e in t["entrants"]}
    assert {seed_of[i] for i in first[0]["ab"]} == {1, 16}
    for r in range(T.ROUNDS):
        for m in t["rounds"][r]:
            m["winner"] = 0
        T.advance(t, r)
    assert t["status"] == "done" and t["rounds"][-1][0]["ab"][0] == first[0]["ab"][0], "seed 1 won every match"


def test_a_match_is_played_to_the_end_and_its_replay_saved(tmp_path):
    out = tmp_path / "m.json.gz"
    res = T.play(str(tmp_path), "table_tennis", ["rand/table_tennis/1", "rand/table_tennis/2"], 0, str(out))
    rep = T.load_replay(out)
    assert res["winner"] in (0, 1) and res["score"][res["winner"]] == 11 > res["score"][1 - res["winner"]] or \
        abs(res["score"][0] - res["score"][1]) == 2, "one game to 11 (two clear from 10-10)"
    assert rep["names"] and rep["frames"] and any(e["type"] == "match_over" for e in rep["events"])
    r = app.Replay(rep)
    got = []
    while True:
        fr, ev = r.advance(600)
        if not fr:
            break
        got += ev
    assert len(got) == len(rep["events"]), "a replay serves every event once"


def test_a_short_tennis_set_is_tallied_in_games():
    sc = lambda g, s: {"score": {"games": g, "sets": s}}
    pts = [sc([0, 0], [0, 0]), sc([1, 0], [0, 0]), sc([1, 1], [0, 0]), sc([0, 0], [1, 0])]
    assert T.tally("tennis", pts) == [2, 1]


def test_a_deleted_tournament_is_gone_from_the_listing(tmp_path):
    keep = T.new(tmp_path, "table_tennis", [], seed=0)
    gone = T.new(tmp_path, "table_tennis", [], seed=1)
    T.delete(tmp_path, gone["id"])
    assert [x["id"] for x in T.listing(tmp_path, "table_tennis")] == [keep["id"]]
    assert not T.folder(tmp_path, gone["id"]).exists()
