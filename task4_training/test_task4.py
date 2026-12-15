"""Tests for MARLTrainer, KL attention regularization, and training loop."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from contract.types import Action, LBFConfig, StepObservation, compute_obs_dims, load_config
from task4_training.train import train
from task4_training.trainer import MARLTrainer


def _obs(cfg: LBFConfig, n: int, rng: np.random.Generator, full_adj: bool = False) -> StepObservation:
    obs_dim, idqn_dim, edge_dim = compute_obs_dims(cfg)
    adj = np.ones((n, n), dtype=bool) if full_adj else (np.abs(np.arange(n)[:, None] - np.arange(n)) <= 1)
    edges = rng.standard_normal((n, n, edge_dim)).astype(np.float32)
    edges[~adj] = 0.0
    return StepObservation(
        obs=rng.standard_normal((n, obs_dim)).astype(np.float32),
        idqn_obs=rng.standard_normal((n, idqn_dim)).astype(np.float32),
        adj=adj,
        edge_feats=edges,
    )


def _cfg(algo: str = "gnn_dqn", kl_lambda: float = 0.03) -> LBFConfig:
    cfg = load_config("configs/default.yaml")
    cfg.raw["model"].update({"algo": algo, "hidden_dim": 32})
    cfg.raw["training"].update({"batch_size": 8, "buffer_capacity": 64, "tau": 0.1, "kl_reg_lambda": kl_lambda})
    return cfg


def test_double_dqn_step_and_kl_regularization() -> None:
    torch.manual_seed(0)
    t_kl = MARLTrainer(_cfg("gnn_dqn", kl_lambda=0.5), device=torch.device("cpu"))
    t_no_kl = MARLTrainer(_cfg("gnn_dqn", kl_lambda=0.0), device=torch.device("cpu"))
    t_no_kl.online_net.load_state_dict(t_kl.online_net.state_dict())
    t_no_kl.target_net.load_state_dict(t_kl.target_net.state_dict())

    rng = np.random.default_rng(42)
    sample = _obs(t_kl.cfg, 4, rng)
    acts, attn = t_kl.select_actions(sample, epsilon=0.0)
    assert acts.shape == (4,) and attn is not None and attn.shape == (4, 4)
    assert np.allclose(attn.sum(axis=-1), 1.0, atol=1e-5)

    for i in range(10):
        n = (2, 3, 4)[i % 3]
        s = _obs(t_kl.cfg, n, rng, full_adj=(i % 2 == 0))
        ns = _obs(t_kl.cfg, n, rng, full_adj=(i % 2 == 1))
        a = rng.integers(0, len(Action), size=n)
        r = rng.normal(0.0, 0.5, size=n).astype(np.float32)
        t_kl.store_transition(s, a, r, ns, done=(i == 0))
        t_no_kl.store_transition(s, a, r, ns, done=(i == 0))

    target_before = [p.detach().clone() for p in t_kl.target_net.parameters()]
    stats_kl = t_kl.train_step()
    stats_no_kl = t_no_kl.train_step()

    assert all(np.isfinite(v) for v in stats_kl.values())
    assert stats_kl["kl_loss"] > 0.0
    assert np.isclose(stats_kl["loss"], stats_kl["td_loss"] + 0.5 * stats_kl["kl_loss"], atol=1e-5)
    assert np.isclose(stats_no_kl["loss"], stats_no_kl["td_loss"], atol=1e-6)
    assert any(not torch.allclose(p1, p2) for p1, p2 in zip(t_kl.online_net.parameters(), t_no_kl.online_net.parameters()))

    for t_old, t_new, o_new in zip(target_before, t_kl.target_net.parameters(), t_kl.online_net.parameters()):
        torch.testing.assert_close(t_new, torch.lerp(t_old, o_new.detach(), t_kl.tau))


@pytest.mark.parametrize("algo", ["gnn_dqn", "idqn"])
def test_checkpoint_roundtrip(algo: str, tmp_path: Path) -> None:
    torch.manual_seed(1)
    trainer = MARLTrainer(_cfg(algo), device=torch.device("cpu"))
    rng = np.random.default_rng(1)
    for _ in range(8):
        trainer.store_transition(
            _obs(trainer.cfg, 4, rng),
            rng.integers(0, len(Action), size=4),
            np.zeros(4, dtype=np.float32),
            _obs(trainer.cfg, 4, rng),
            False,
        )
    stats = trainer.train_step()
    assert np.isfinite(stats["loss"])
    if algo == "idqn":
        assert stats["kl_loss"] == 0.0

    probe = _obs(trainer.cfg, 4, rng)
    acts_before, attn_before = trainer.select_actions(probe, epsilon=0.0)
    ckpt = tmp_path / f"{algo}.pt"
    trainer.save(ckpt, metadata={"ep": 1})

    loaded = MARLTrainer.load(ckpt, device=torch.device("cpu"))
    acts_after, attn_after = loaded.select_actions(probe, epsilon=0.0)
    assert loaded.metadata["ep"] == 1
    assert np.array_equal(acts_before, acts_after)
    if algo == "gnn_dqn":
        assert attn_before is not None and attn_after is not None
        assert np.allclose(attn_before, attn_after, atol=1e-6)
        assert loaded.select_actions(_obs(trainer.cfg, 8, rng))[0].shape == (8,)
    else:
        assert attn_before is None and attn_after is None


def test_train_smoke(tmp_path: Path) -> None:
    cfg = deepcopy(_cfg("gnn_dqn"))
    cfg.raw["world"].update({"map_name": "empty", "max_steps": 10})
    cfg.raw["lbf"].update({"n_agents": 4, "n_foods": 4})
    cfg.raw["training"].update({"episodes": 2, "warmup_steps": 8, "eval_interval": 2})

    train(cfg, tmp_path / "run", eval_episodes=2)
    assert (tmp_path / "run" / "best.pt").exists()
    assert (tmp_path / "run" / "final.pt").exists()
    assert (tmp_path / "run" / "metrics.csv").exists()
    assert MARLTrainer.load(tmp_path / "run" / "best.pt", device=torch.device("cpu")).update_steps > 0
