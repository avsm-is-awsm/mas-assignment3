"""Cooperative Level-Based Foraging rules, credit split, and reward shaping."""

from __future__ import annotations

import numpy as np

from contract.types import LBFConfig


def assign_levels(
    n_agents: int,
    n_foods: int,
    cfg: LBFConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample integer skill levels for agents and food items."""
    # TODO: handle 'mixed' vs 'strict_coop' (ensuring food_level <= sum(agent_levels))
    raise NotImplementedError


def resolve_cooperative_loads(
    agent_positions: np.ndarray,
    agent_levels: np.ndarray,
    actions: np.ndarray,
    food_positions: np.ndarray,
    food_levels: np.ndarray,
    food_active: np.ndarray,
    pickup_radius: float,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Check simultaneous LOAD actions within `pickup_radius`.

    Returns `(collected_indices, coop_rewards, failed_load_mask)`.
    """
    # TODO: collect food j when sum(l_i for i in C_j) >= L_j
    raise NotImplementedError


def compute_step_rewards(
    coop_rewards: np.ndarray,
    failed_load_mask: np.ndarray,
    collisions: np.ndarray,
    prev_nearest_food_dist: np.ndarray | None,
    curr_nearest_food_dist: np.ndarray | None,
    cfg: LBFConfig,
) -> np.ndarray:
    """Combine foraging payoff, penalties, and optional distance shaping."""
    # TODO: support 'sparse' and 'shaped' modes from cfg.reward
    raise NotImplementedError
