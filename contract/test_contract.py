"""Working contract tests verifying config loading, tensor validation, and task module imports."""

import importlib

import numpy as np
import pytest

from contract.types import (
    ACTION_DELTAS,
    Action,
    EDGE_FEAT_DIM,
    EpisodeMetrics,
    StepObservation,
    StepOutput,
    compute_obs_dims,
    load_config,
)


def test_default_config_loads_and_matches_contract() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.world["map_name"] == "cave"
    assert cfg.world["mdownsample"] == 5
    assert cfg.robot["kinematics"] == "omni"
    assert len(Action) == 6
    assert set(ACTION_DELTAS.keys()) == set(Action)

    obs_dim, idqn_obs_dim, edge_dim = compute_obs_dims(cfg)
    assert obs_dim == 11 + 16 + 3 * 6
    assert idqn_obs_dim == obs_dim + 2 * 5
    assert edge_dim == EDGE_FEAT_DIM == 5


@pytest.mark.parametrize("n_agents", [2, 4, 8, 12])
def test_step_observation_validation_across_scales(n_agents: int) -> None:
    cfg = load_config("configs/default.yaml")
    obs_dim, idqn_obs_dim, edge_dim = compute_obs_dims(cfg)

    step_obs = StepObservation(
        obs=np.zeros((n_agents, obs_dim), dtype=np.float32),
        idqn_obs=np.zeros((n_agents, idqn_obs_dim), dtype=np.float32),
        adj=np.eye(n_agents, dtype=bool),
        edge_feats=np.zeros((n_agents, n_agents, edge_dim), dtype=np.float32),
    )
    step_obs.validate(expected_n=n_agents)

    out = StepOutput(
        next_obs=step_obs,
        rewards=np.zeros((n_agents,), dtype=np.float32),
        terminated=False,
        truncated=False,
    )
    assert out.rewards.shape == (n_agents,)


def test_step_observation_rejects_mismatched_or_nonfinite_tensors() -> None:
    cfg = load_config("configs/default.yaml")
    obs_dim, idqn_obs_dim, edge_dim = compute_obs_dims(cfg)

    bad_adj = StepObservation(
        obs=np.zeros((3, obs_dim), dtype=np.float32),
        idqn_obs=np.zeros((3, idqn_obs_dim), dtype=np.float32),
        adj=np.eye(4, dtype=bool),
        edge_feats=np.zeros((3, 3, edge_dim), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="adj"):
        bad_adj.validate(expected_n=3)

    bad_nan = StepObservation(
        obs=np.full((3, obs_dim), np.nan, dtype=np.float32),
        idqn_obs=np.zeros((3, idqn_obs_dim), dtype=np.float32),
        adj=np.eye(3, dtype=bool),
        edge_feats=np.zeros((3, 3, edge_dim), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="finite"):
        bad_nan.validate()


def test_episode_metrics_fields() -> None:
    metrics = EpisodeMetrics(
        normalized_return=0.75,
        collection_rate=0.8,
        coop_collection_rate=0.5,
        makespan=42,
        collisions=1,
        failed_loads=2,
        mean_degree=2.5,
    )
    assert metrics.makespan == 42


@pytest.mark.parametrize(
    "module_name",
    [
        "task1_map_env.map_loader",
        "task1_map_env.env",
        "task2_lbf_rules.lbf_rules",
        "task2_lbf_rules.observations",
        "task2_lbf_rules.heuristics",
        "task3_gnn_model.networks",
        "task3_gnn_model.replay_buffer",
        "task4_training.trainer",
        "task4_training.train",
        "task5_eval_viz.evaluate",
        "task5_eval_viz.render_demo",
    ],
)
def test_all_task_stubs_import_cleanly(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None
