"""Shared data structures, array contracts, and YAML config loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Edge feature layout: [dx/R_comm, dy/R_comm, dist/R_comm, (level_u - level_i)/max_level, prev_load_bit]
EDGE_FEAT_DIM = 5
FOOD_SLOT_DIM = 6       # [dx/R_obs, dy/R_obs, dist/R_obs, level/L_max, in_pickup_range, visible_mask]
TEAMMATE_SLOT_DIM = 5   # [dx/R_obs, dy/R_obs, dist/R_obs, level/L_max, prev_load_bit] (IDQN only)
SELF_FEAT_DIM = 11      # [x/W, y/H, vx, vy, level/L_max, collision, time_left, 4 wall distances]


class Action(IntEnum):
    STAY = 0
    NORTH = 1
    SOUTH = 2
    EAST = 3
    WEST = 4
    LOAD = 5


ACTION_DELTAS: dict[Action, tuple[float, float]] = {
    Action.STAY: (0.0, 0.0),
    Action.NORTH: (0.0, 1.0),
    Action.SOUTH: (0.0, -1.0),
    Action.EAST: (1.0, 0.0),
    Action.WEST: (-1.0, 0.0),
    Action.LOAD: (0.0, 0.0),
}


@dataclass(frozen=True)
class MapSpec:
    name: str
    width: float
    height: float
    grid_map: np.ndarray            # (nx, ny) float64 in [0, 100], >50 is occupied
    free_spawn_mask: np.ndarray     # (nx, ny) bool, largest dilated free component
    cell_size: tuple[float, float]
    offset: tuple[float, float] = (0.0, 0.0)


@dataclass
class StepObservation:
    """Observation and graph batch returned by the environment at each step."""

    obs: np.ndarray         # (N, obs_dim) float32
    idqn_obs: np.ndarray    # (N, idqn_obs_dim) float32
    adj: np.ndarray         # (N, N) bool (includes self-loops)
    edge_feats: np.ndarray  # (N, N, EDGE_FEAT_DIM) float32

    def validate(self, expected_n: int | None = None) -> None:
        if self.obs.ndim != 2:
            raise ValueError(f"obs must be 2D (N, obs_dim), got shape {self.obs.shape}")
        n = self.obs.shape[0]
        if expected_n is not None and n != expected_n:
            raise ValueError(f"Expected N={expected_n} agents, got {n}")
        if self.idqn_obs.ndim != 2 or self.idqn_obs.shape[0] != n:
            raise ValueError(f"idqn_obs shape mismatch: {self.idqn_obs.shape} for N={n}")
        if self.adj.shape != (n, n):
            raise ValueError(f"adj must have shape ({n}, {n}), got {self.adj.shape}")
        if self.edge_feats.shape != (n, n, EDGE_FEAT_DIM):
            raise ValueError(
                f"edge_feats must have shape ({n}, {n}, {EDGE_FEAT_DIM}), got {self.edge_feats.shape}"
            )
        if not np.isfinite(self.obs).all() or not np.isfinite(self.idqn_obs).all():
            raise ValueError("Observation arrays must be finite (no NaN or Inf)")
        if not np.isfinite(self.edge_feats).all():
            raise ValueError("edge_feats must be finite (no NaN or Inf)")


@dataclass
class StepOutput:
    next_obs: StepObservation
    rewards: np.ndarray     # (N,) float32
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeMetrics:
    normalized_return: float
    collection_rate: float
    coop_collection_rate: float
    makespan: int
    collisions: int
    failed_loads: int
    mean_degree: float


@dataclass
class LBFConfig:
    raw: dict[str, Any]

    @property
    def world(self) -> dict[str, Any]:
        return self.raw["world"]

    @property
    def robot(self) -> dict[str, Any]:
        return self.raw["robot"]

    @property
    def lbf(self) -> dict[str, Any]:
        return self.raw["lbf"]

    @property
    def observation(self) -> dict[str, Any]:
        return self.raw["observation"]

    @property
    def reward(self) -> dict[str, Any]:
        return self.raw["reward"]

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def training(self) -> dict[str, Any]:
        return self.raw["training"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self.raw["evaluation"]


def compute_obs_dims(cfg: LBFConfig | dict[str, Any]) -> tuple[int, int, int]:
    """Compute `(obs_dim, idqn_obs_dim, edge_feat_dim)` from config."""
    raw = cfg.raw if isinstance(cfg, LBFConfig) else cfg
    lidar_beams = int(raw["robot"]["lidar_beams"])
    k_foods = int(raw["observation"]["k_nearest_foods"])
    k_agents = int(raw["observation"]["k_nearest_agents"])

    obs_dim = SELF_FEAT_DIM + lidar_beams + k_foods * FOOD_SLOT_DIM
    idqn_obs_dim = obs_dim + k_agents * TEAMMATE_SLOT_DIM
    return obs_dim, idqn_obs_dim, EDGE_FEAT_DIM


def load_config(path: str | Path = "configs/default.yaml") -> LBFConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return LBFConfig(raw=data)
