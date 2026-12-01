import numpy as np
import pytest

from server import app, bots as B, custom

ME = {"kind": "racket", "name": "Ana", "age": 27,
      "body": {"height": 1.68, "span": 1.70, "hand": -1, "reaction": 0.17, "misread": 0.4, "fatigue": 0.1,
               "agility": 1.1},
      "style": {"aggression": 0.9, "power": 0.7, "margin": 0.3, "touch": 0.5, "width": 0.8, "position": 0.6}}


def test_a_made_bot_is_saved_listed_changed_and_deleted(tmp_path):
    b = custom.save(tmp_path, ME)
    assert b["id"].startswith("custom/") and custom.all_bots(tmp_path) == [b]
    custom.save(tmp_path, {**b, "age": 28})
    assert [q["age"] for q in custom.all_bots(tmp_path)] == [28]
    custom.delete(tmp_path, b["id"])
    assert custom.all_bots(tmp_path) == []


def test_editing_a_random_bot_saves_a_copy_of_your_own(tmp_path):
    r = B.random_bot("volleyball", 3)
    b = custom.save(tmp_path, {**r, "name": "My Herons"})
    assert b["id"] != r["id"] and b["players"] == r["players"] and b["name"] == "My Herons"
    assert B.resolve(tmp_path, b["id"], "volleyball") == b
    with pytest.raises(ValueError):
        B.resolve(tmp_path, b["id"], "soccer_3v3")


@pytest.mark.parametrize("bad", [{"name": ""}, {"age": 5}, {"body": {**ME["body"], "height": 2.9}},
                                 {"body": {**ME["body"], "hand": 0}}, {"body": {**ME["body"], "agility": 2.0}},
                                 {"style": {**ME["style"], "power": 1.5}}, {"style": {"power": 0.5}},
                                 {"kind": "pickleball"}])
def test_a_bot_out_of_human_range_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        custom.save(tmp_path, {**ME, **bad})


@pytest.mark.parametrize("sport", ["tennis", "table_tennis"])
def test_a_made_bot_plays_with_its_body_and_style(tmp_path, monkeypatch, sport):
    monkeypatch.setattr(app, "RUNS", tmp_path)
    bid = custom.save(tmp_path, ME)["id"]
    s = app.Session(sport, [bid, "scripted"])
    assert s.bodies[0] == pytest.approx([1.68, 1.70, -1, 0.17, 0.4, 0.1, 1.1])
    assert np.allclose(s.agents[0][1], [0.9, 0.7, 0.3, 0.5, 0.8, 0.6])
    assert s.names[0] == "Ana · 27"
    events = []
    for _ in range(30):
        events += s.advance(60)[1]
    assert sum(e["type"] == "hit" and e["player"] == 0 for e in events) > 3


def test_an_unknown_bot_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "RUNS", tmp_path)
    with pytest.raises(ValueError):
        app.Session("tennis", ["custom/nope", "scripted"])
