"""Tests for map preprocessing and LBFIRSimEnv."""

from copy import deepcopy

import pytest

from contract.types import Action, compute_obs_dims, load_config
from task1_map_env.env import LBFIRSimEnv
from task1_map_env.map_loader import load_occupancy_map, sample_free_positions
from pathlib import Path
from scipy import ndimage

import matplotlib.pyplot as plt
import numpy as np

def test_cave_map_hole_filling_and_connected_spawns() -> None:

    world_width = 20.0
    world_height = 20.0
    mdownsample = 5
    spawn_positions = 18

    map_spec = load_occupancy_map("cave", world_width= world_width, world_height=world_height, mdownsample=mdownsample)

    # shapes and types match the contract
    assert map_spec.grid_map.shape == (100, 100)
    assert map_spec.free_spawn_mask.shape == map_spec.grid_map.shape
    assert map_spec.free_spawn_mask.dtype == bool
    assert map_spec.cell_size == (0.2, 0.2)

    # spawn region is one connected piece and never touches an obstacle
    _, n_regions = ndimage.label(map_spec.free_spawn_mask)
    
    assert n_regions == 1
    assert not (map_spec.free_spawn_mask & (map_spec.grid_map > 50)).any()

    rng = np.random.default_rng(42)
    spawn_points = sample_free_positions(map_spec, num_positions=spawn_positions, min_separation=1.0, rng=rng)

    assert spawn_points.shape == (spawn_positions, 2)

    idx = ((spawn_points - np.asarray(map_spec.offset)) / np.asarray(map_spec.cell_size)).astype(int)
    assert map_spec.free_spawn_mask[idx[:, 0], idx[:, 1]].all()

    x0, y0 = map_spec.offset
    extent = (x0, x0 + map_spec.width, y0, y0 + map_spec.height)   # (left, right, bottom, top) in metres

    dists = np.linalg.norm(spawn_points[:, None] - spawn_points[None, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert dists.min() >= 1.0


def test_env_reset_step_shapes_and_collision_stop() -> None:
    cfg = load_config("configs/default.yaml")
    obs_dim, idqn_obs_dim, edge_dim = compute_obs_dims(cfg)

    env = LBFIRSimEnv(cfg=cfg, n_agents=4, headless=True, seed=0)
    try:
        obs4 = env.reset(seed=0)
        obs4.validate(expected_n=4)
        assert obs4.obs.shape == (4, obs_dim)
        assert obs4.idqn_obs.shape == (4, idqn_obs_dim)
        assert obs4.edge_feats.shape == (4, 4, edge_dim)

        out4 = env.step([Action.STAY, Action.NORTH, Action.EAST, Action.SOUTH])
        out4.next_obs.validate(expected_n=4)
        assert out4.rewards.shape == (4,)
        assert env.step_count == 1

        # Rebuilding with a different agent count updates shapes cleanly.
        obs2 = env.reset(seed=1, n_agents=2)
        obs2.validate(expected_n=2)
    finally:
        env.close()

    # Verify ir-sim collision_mode="stop" freezes colliding robots cleanly.
    empty_cfg = deepcopy(cfg)
    empty_cfg.raw["world"]["map_name"] = "empty"
    collision_env = LBFIRSimEnv(cfg=empty_cfg, n_agents=2, headless=True, seed=0)
    try:
        collision_env.reset(seed=0)
        collision_env.robots[0].set_state([5.0, 5.0, 0.0], init=True)
        collision_env.robots[0].reset()
        collision_env.robots[1].set_state([5.8, 5.0, 0.0], init=True)
        collision_env.robots[1].reset()
        collision_env.env.refresh()

        crash_out = collision_env.step([Action.EAST, Action.WEST])
        assert crash_out.info["collisions"].all()
        assert crash_out.info["frozen"].all()

        frozen_pos = collision_env._positions().copy()
        after_out = collision_env.step([Action.NORTH, Action.SOUTH])
        assert after_out.info["frozen"].all()
        assert not after_out.info["collisions"].any()  # new_collisions only fires once
        assert np.allclose(collision_env._positions(), frozen_pos)
    finally:
        collision_env.close()


def test_no_double_downsample_and_arena_boundary_walls() -> None:
    cfg = load_config("configs/default.yaml")
    env = LBFIRSimEnv(cfg=cfg, n_agents=4, headless=True, seed=0)
    try:
        env.reset(seed=0)
        assert env.env._world.grid_map.shape == env.map_spec.grid_map.shape == (100, 100)

        for seed in range(10):
            env.reset(seed=seed, n_agents=4)
            out = env.step([Action.STAY] * 4)
            assert not out.info["collisions"].any()

        # Driving into the x=0 arena border triggers wall collision instead of leaving [0, W].
        env.reset(seed=0, n_agents=2)
        env.robots[0].set_state([0.6, 10.0, 0.0], init=True)
        env.robots[0].reset()
        env.robots[1].set_state([10.0, 10.0, 0.0], init=True)
        env.robots[1].reset()
        env.env.refresh()

        crashed = False
        for _ in range(3):
            out = env.step([Action.WEST, Action.STAY])
            if out.info["collisions"][0]:
                crashed = True
                break
        assert crashed
        assert env._positions()[0, 0] >= 0.0
    finally:
        env.close()
