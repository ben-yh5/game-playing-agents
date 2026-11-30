import json

import pytest

from server import runs


def make(tmp_path, name):
    d = tmp_path / name
    (d / "seasons").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"sport": "tennis", "kind": "evolution", "engine": "style", "pop": 4}))
    (tmp_path / f"{name}.log").write_text("log")
    return d


def test_delete_removes_the_tournament_and_tells_followers(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    monkeypatch.setattr(runs, "run_pids", lambda name: [])
    make(tmp_path, "keep")
    make(tmp_path, "gone")
    seen = {}
    runs.deltas(seen)
    runs.delete_run("gone")
    assert not (tmp_path / "gone").exists() and not (tmp_path / "gone.log").exists()
    assert (tmp_path / "keep").exists()
    assert {"name": "gone", "removed": True} in runs.deltas(seen)


def test_delete_refuses_running_unknown_or_odd_names(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    make(tmp_path, "busy")
    monkeypatch.setattr(runs, "run_pids", lambda name: [123])
    with pytest.raises(ValueError):
        runs.delete_run("busy")
    assert (tmp_path / "busy").exists()
    monkeypatch.setattr(runs, "run_pids", lambda name: [])
    for bad in ("nope", "../busy", "", "busy/.."):
        with pytest.raises(ValueError):
            runs.delete_run(bad)


def test_a_deploy_resumes_running_tournaments_for_the_seasons_they_had_left(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    for name, done in (("busy", 12), ("idle", 3)):
        d = make(tmp_path, name)
        (d / "segments.jsonl").write_text(json.dumps({"from": 1, "to": 50}) + "\n")
        (d / "evolution.jsonl").write_text("".join(json.dumps({"season": s, "wall": 1.0}) + "\n" for s in range(1, done + 1)))
    alive = {"busy"}
    log = []
    monkeypatch.setattr(runs, "run_pids", lambda n: [1] if n in alive else [])
    monkeypatch.setattr(runs, "stop_run", lambda n: (log.append(("stop", n)), alive.discard(n)))
    monkeypatch.setattr(runs, "continue_run", lambda spec: log.append(("continue", spec["name"], spec["seasons"])))
    assert runs.resume_after_deploy(lambda: log.append(("site",))) == {"busy": 38}
    assert log == [("stop", "busy"), ("site",), ("continue", "busy", 38)], "paused tournaments stay paused"
