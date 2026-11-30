import numpy as np
import pytest

from server import app, custom

ME = {"name": "Ana", "age": 27, "body": {"height": 1.68, "span": 1.70, "hand": -1, "reaction": 0.17,
                                         "misread": 0.4, "fatigue": 0.1},
      "style": {"aggression": 0.9, "power": 0.7, "margin": 0.3, "touch": 0.5, "width": 0.8, "position": 0.6}}


def test_a_made_player_is_saved_listed_changed_and_deleted(tmp_path):
    p = custom.save(tmp_path, ME)
    assert custom.get(tmp_path, p["id"])["name"] == "Ana" and custom.all_players(tmp_path) == [p]
    custom.save(tmp_path, {**p, "age": 28})
    assert [q["age"] for q in custom.all_players(tmp_path)] == [28]
    custom.delete(tmp_path, p["id"])
    assert custom.all_players(tmp_path) == []


@pytest.mark.parametrize("bad", [{"name": ""}, {"age": 5}, {"body": {**ME["body"], "height": 2.9}},
                                 {"body": {**ME["body"], "hand": 0}}, {"style": {**ME["style"], "power": 1.5}},
                                 {"style": {"power": 0.5}}])
def test_a_player_out_of_human_range_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        custom.save(tmp_path, {**ME, **bad})


@pytest.mark.parametrize("sport", ["tennis", "table_tennis"])
def test_a_made_player_plays_with_its_body_and_style(tmp_path, monkeypatch, sport):
    monkeypatch.setattr(app, "RUNS", tmp_path)
    pid = custom.save(tmp_path, ME)["id"]
    s = app.Session(sport, [f"custom/{pid}", "scripted"])
    assert s.bodies[0] == pytest.approx([1.68, 1.70, -1, 0.17, 0.4, 0.1])
    assert np.allclose(s.agents[0][1], [0.9, 0.7, 0.3, 0.5, 0.8, 0.6])
    assert s.names[0] == "Ana · 27"
    events = []
    for _ in range(30):
        events += s.advance(60)[1]
    assert sum(e["type"] == "hit" and e["player"] == 0 for e in events) > 3


def test_an_unknown_made_player_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "RUNS", tmp_path)
    with pytest.raises(ValueError):
        app.Session("tennis", ["custom/nope", "scripted"])
