"""Tests for map preprocessing and LBFIRSimEnv."""

import pytest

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


@pytest.mark.skip(reason="Pending task1_map_env.env implementation")
def test_env_reset_step_shapes_and_collision_stop() -> None:
    raise NotImplementedError
