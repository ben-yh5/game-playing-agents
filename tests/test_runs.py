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
