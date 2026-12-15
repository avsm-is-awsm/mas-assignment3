"""Unit and Task 1+2 integration tests for LBF rules, observations, and GreedyCoop."""

from copy import deepcopy

import numpy as np
import pytest

from contract.types import Action, compute_obs_dims, load_config
from task1_map_env.env import LBFIRSimEnv
from task2_lbf_rules.heuristics import GreedyCoopPolicy
from task2_lbf_rules.lbf_rules import (
    assign_levels,
    compute_step_rewards,
    resolve_cooperative_loads,
)
from task2_lbf_rules.observations import build_step_observation


def test_assign_levels_mixed_and_strict_coop() -> None:
    cfg = load_config("configs/default.yaml")
    rng = np.random.default_rng(7)

    agent_lvls, food_lvls = assign_levels(4, 6, cfg, rng)
    assert agent_lvls.shape == (4,)
    assert food_lvls.shape == (6,)
    assert np.all(food_lvls >= 1)
    assert np.all(food_lvls <= min(cfg.lbf["max_food_level"], int(agent_lvls.sum())))
    assert np.any(food_lvls > int(agent_lvls.max()))

    strict_cfg = deepcopy(cfg)
    strict_cfg.raw["lbf"]["difficulty"] = "strict_coop"
    strict_agents, strict_foods = assign_levels(4, 5, strict_cfg, rng)
    assert np.all(strict_foods > int(strict_agents.max()))
    assert np.all(strict_foods <= int(strict_agents.sum()))

    empty_agents, empty_foods = assign_levels(2, 0, cfg, rng)
    assert len(empty_agents) == 2 and len(empty_foods) == 0


def test_cooperative_load_threshold_and_credit_split() -> None:
    agent_pos = np.array([[1.0, 1.0], [1.4, 1.0], [8.0, 8.0]], dtype=np.float32)
    agent_lvls = np.array([1, 2, 2], dtype=np.int64)
    food_pos = np.array([[1.2, 1.0], [8.0, 8.0]], dtype=np.float32)
    food_lvls = np.array([3, 1], dtype=np.int64)  # total = 4
    food_active = np.array([True, True], dtype=bool)

    # Insufficient solo LOAD on cooperative level-3 food fails
    collected, coop_rew, failed = resolve_cooperative_loads(
        agent_positions=agent_pos,
        agent_levels=agent_lvls,
        actions=np.array([Action.LOAD, Action.STAY, Action.STAY]),
        food_positions=food_pos,
        food_levels=food_lvls,
        food_active=food_active,
        pickup_radius=1.0,
    )
    assert collected == []
    assert np.allclose(coop_rew, 0.0)
    assert failed.tolist() == [True, False, False]

    # Joint LOAD (1 + 2 >= 3) and solo LOAD (2 >= 1) both succeed with normalized split
    collected, coop_rew, failed = resolve_cooperative_loads(
        agent_positions=agent_pos,
        agent_levels=agent_lvls,
        actions=np.array([Action.LOAD, Action.LOAD, Action.LOAD]),
        food_positions=food_pos,
        food_levels=food_lvls,
        food_active=food_active,
        pickup_radius=1.0,
    )
    assert collected == [0, 1]
    assert np.isclose(coop_rew[0], (1.0 / 3.0) * (3.0 / 4.0))
    assert np.isclose(coop_rew[1], (2.0 / 3.0) * (3.0 / 4.0))
    assert np.isclose(coop_rew[2], 1.0 / 4.0)
    assert np.isclose(coop_rew.sum(), 1.0)
    assert not failed.any()


def test_resolve_loads_assigns_agent_to_nearest_food_only() -> None:
    agent_pos = np.array([[1.0, 1.0]], dtype=np.float32)
    agent_lvls = np.array([2], dtype=np.int64)
    food_pos = np.array([[1.1, 1.0], [1.5, 1.0]], dtype=np.float32)
    food_lvls = np.array([1, 1], dtype=np.int64)

    collected, coop_rew, failed = resolve_cooperative_loads(
        agent_positions=agent_pos,
        agent_levels=agent_lvls,
        actions=np.array([Action.LOAD]),
        food_positions=food_pos,
        food_levels=food_lvls,
        food_active=np.array([True, True]),
        pickup_radius=1.0,
    )
    assert collected == [0]
    assert np.isclose(coop_rew[0], 0.5)
    assert not failed.any()


def test_compute_step_rewards_shaped_vs_sparse_and_no_collection_spike() -> None:
    cfg = load_config("configs/default.yaml")
    prev_d = np.array([3.0, 2.0], dtype=np.float32)
    curr_d = np.array([2.5, 9.0], dtype=np.float32)  # agent 1's target jumped on collection

    shaped = compute_step_rewards(
        coop_rewards=np.array([0.0, 0.25], dtype=np.float32),
        failed_load_mask=np.array([False, False]),
        collisions=np.array([False, True]),
        prev_nearest_food_dist=prev_d,
        curr_nearest_food_dist=curr_d,
        cfg=cfg,
    )
    expected_0 = cfg.reward["step_penalty"] + cfg.reward["shaping_coef"] * 0.5
    expected_1 = 0.25 + cfg.reward["step_penalty"] + cfg.reward["collision_penalty"]
    assert np.isclose(shaped[0], expected_0)
    assert np.isclose(shaped[1], expected_1)

    sparse_cfg = deepcopy(cfg)
    sparse_cfg.raw["reward"]["mode"] = "sparse"
    sparse = compute_step_rewards(
        coop_rewards=np.array([0.0, 0.25], dtype=np.float32),
        failed_load_mask=np.array([True, False]),
        collisions=np.array([False, False]),
        prev_nearest_food_dist=prev_d,
        curr_nearest_food_dist=curr_d,
        cfg=sparse_cfg,
    )
    assert np.isclose(sparse[0], cfg.reward["step_penalty"] + cfg.reward["failed_load_penalty"])
    assert np.isclose(sparse[1], 0.25 + cfg.reward["step_penalty"])


@pytest.mark.parametrize("n_agents", [2, 4, 8])
def test_posg_observation_and_graph_edge_construction(n_agents: int) -> None:
    cfg = load_config("configs/default.yaml")
    obs_dim, idqn_obs_dim, edge_dim = compute_obs_dims(cfg)
    rng = np.random.default_rng(n_agents)

    pos = rng.uniform(2.0, 18.0, size=(n_agents, 2)).astype(np.float32)
    pos[0] = [5.0, 5.0]
    pos[1] = [5.6, 5.0]  # within both obs_radius (5.5) and comm_radius (6.5)

    vel = np.zeros((n_agents, 2), dtype=np.float32)
    lvls = np.ones(n_agents, dtype=np.int64)
    lvls[1] = 2
    collisions = np.zeros(n_agents, dtype=bool)
    lidar = np.full((n_agents, cfg.robot["lidar_beams"]), cfg.robot["obs_radius"], dtype=np.float32)
    prev_actions = np.full(n_agents, Action.STAY, dtype=np.int64)
    prev_actions[1] = Action.LOAD

    food_pos = np.array([[5.4, 5.0], [19.0, 19.0]], dtype=np.float32)
    food_lvls = np.array([3, 1], dtype=np.int64)
    food_active = np.array([True, True], dtype=bool)

    step_obs = build_step_observation(
        agent_positions=pos,
        agent_velocities=vel,
        agent_levels=lvls,
        agent_collisions=collisions,
        lidar_scans=lidar,
        prev_actions=prev_actions,
        food_positions=food_pos,
        food_levels=food_lvls,
        food_active=food_active,
        step_count=10,
        cfg=cfg,
    )
    step_obs.validate(expected_n=n_agents)
    assert step_obs.obs.shape == (n_agents, obs_dim)
    assert step_obs.idqn_obs.shape == (n_agents, idqn_obs_dim)
    assert step_obs.edge_feats.shape == (n_agents, n_agents, edge_dim)

    assert step_obs.adj[0, 1] and step_obs.adj[1, 0]
    assert np.all(np.diag(step_obs.adj))
    # Edge 1 -> 0 encodes neighbor 1's intent bit and positive level diff (2 - 1) / 2 = 0.5
    assert np.isclose(step_obs.edge_feats[0, 1, 3], 0.5)
    assert np.isclose(step_obs.edge_feats[0, 1, 4], 1.0)

    # First food slot for agent 0 is within pickup_radius and visible
    food_offset = 11 + cfg.robot["lidar_beams"]
    assert step_obs.obs[0, food_offset + 4] == 1.0
    assert step_obs.obs[0, food_offset + 5] == 1.0

    # Ablating use_comm_intent_bit zeroes the intent signal everywhere
    no_comm_cfg = deepcopy(cfg)
    no_comm_cfg.raw["model"]["use_comm_intent_bit"] = False
    no_comm_obs = build_step_observation(
        agent_positions=pos,
        agent_velocities=vel,
        agent_levels=lvls,
        agent_collisions=collisions,
        lidar_scans=lidar,
        prev_actions=prev_actions,
        food_positions=food_pos,
        food_levels=food_lvls,
        food_active=food_active,
        step_count=10,
        cfg=no_comm_cfg,
    )
    assert no_comm_obs.edge_feats[0, 1, 4] == 0.0
    assert no_comm_obs.idqn_obs[0, obs_dim + 4] == 0.0


def test_greedy_coop_policy_loads_with_nearby_ally() -> None:
    cfg = load_config("configs/default.yaml")
    obs = build_step_observation(
        agent_positions=np.array([[5.0, 5.0], [5.4, 5.0]], dtype=np.float32),
        agent_velocities=np.zeros((2, 2), dtype=np.float32),
        agent_levels=np.array([1, 2], dtype=np.int64),
        agent_collisions=np.zeros(2, dtype=bool),
        lidar_scans=np.full((2, cfg.robot["lidar_beams"]), cfg.robot["obs_radius"], dtype=np.float32),
        prev_actions=np.zeros(2, dtype=np.int64),
        food_positions=np.array([[5.2, 5.0]], dtype=np.float32),
        food_levels=np.array([3], dtype=np.int64),
        food_active=np.array([True], dtype=bool),
        step_count=0,
        cfg=cfg,
    )
    policy = GreedyCoopPolicy(cfg, seed=0)
    actions = policy.select_actions(obs)
    assert actions.tolist() == [int(Action.LOAD), int(Action.LOAD)]


def test_task1_and_task2_integration_episode_on_cave() -> None:
    cfg = load_config("configs/default.yaml")
    cfg.raw["world"]["max_steps"] = 25
    env = LBFIRSimEnv(cfg=cfg, n_agents=4, headless=True, seed=0)
    try:
        obs = env.reset(seed=0)
        policy = GreedyCoopPolicy(cfg, seed=0)
        for _ in range(25):
            actions = policy.select_actions(obs)
            out = env.step(actions)
            out.next_obs.validate(expected_n=4)
            obs = out.next_obs
            if out.terminated or out.truncated:
                break
        metrics = env.get_metrics()
        assert 0.0 <= metrics.collection_rate <= 1.0
        assert metrics.makespan >= 1
    finally:
        env.close()
