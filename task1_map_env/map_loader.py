"""Map loading, hole-filling, and safe spawn sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from contract.types import MapSpec


def resolve_map_source(map_name: str) -> Path | None:
    """Resolve map name ('cave', 'hm3d_1'..'hm3d_9', 'empty', or PNG path)."""
    # TODO: check task1_map_env/maps/ first, then irsim built-in maps
    raise NotImplementedError


def load_occupancy_map(
    map_name: str,
    world_width: float,
    world_height: float,
    mdownsample: int = 5,
    robot_radius: float = 0.30,
    safety_margin: float = 0.10,
) -> MapSpec:
    """Load PNG map, downsample, fill obstacle holes, and extract largest free region."""
    # TODO: binary_fill_holes + robot radius dilation + scipy.ndimage.label
    raise NotImplementedError


def sample_free_positions(
    map_spec: MapSpec,
    count: int,
    min_separation: float,
    rng: np.random.Generator,
    max_attempts: int = 5000,
) -> np.ndarray:
    """Sample `count` (x, y) coordinates inside `map_spec.free_spawn_mask`."""
    raise NotImplementedError
