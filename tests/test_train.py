"""Mechanics of the trainer on a tiny configuration (seconds, not a training run)."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from train import networks as nets
from train import ppo


def test_gae_handles_episode_boundaries():
    traj = {"rew": jnp.array([[0.0], [1.0], [0.0]]), "val": jnp.zeros((3, 1)),
            "done": jnp.array([[0.0], [1.0], [0.0]])}
    adv, ret = ppo.gae(traj, jnp.array([5.0]), gamma=0.5, lam=1.0)
    # step 1 ends an episode: no bootstrap from step 2 or last_v leaks back past it
    np.testing.assert_allclose(adv[:, 0], [0.5, 1.0, 2.5])


def test_checkpoint_roundtrip(tmp_path):
    p = nets.init_params(jax.random.PRNGKey(3))
    nets.save(tmp_path / "c.npz", p, {"sport": "tennis"})
    q, meta = nets.load(tmp_path / "c.npz")
    assert meta["sport"] == "tennis"
    for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(q)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("sport", ["badminton", "tennis"])
def test_tiny_train_loop_runs_and_logs(tmp_path, sport):
    cfg = ppo.Config(sport=sport, num_envs=16, rollout_len=8, updates=2, groups=4, minibatches=2,
                     epochs=1, snapshot_every=1, eval_every=2, eval_envs=4, eval_steps=4)
    params, run_dir = ppo.train(cfg, run_dir=tmp_path / "run", log=lambda *_: None)
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == [1, 2]
    assert rows[1]["win_rate_scripted"] is not None
    assert sorted(p.name for p in run_dir.glob("ckpt_*.npz")) == ["ckpt_000001.npz", "ckpt_000002.npz"]
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
