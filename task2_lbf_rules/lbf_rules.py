"""Cooperative Level-Based Foraging rules, credit assignment, and reward shaping."""

from __future__ import annotations

import numpy as np

from contract.types import Action, LBFConfig


def assign_levels(
    n_agents: int,
    n_foods: int,
    cfg: LBFConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample feasible integer skill levels for agents and food items."""
    if n_agents < 1:
        raise ValueError(f"n_agents must be >= 1, got {n_agents}")
    if n_foods < 0:
        raise ValueError(f"n_foods must be >= 0, got {n_foods}")

    level_choices = np.asarray(cfg.lbf["agent_levels"], dtype=np.int32)
    agent_levels = rng.choice(level_choices, size=n_agents).astype(np.int32)

    if n_foods == 0:
        return agent_levels, np.zeros(0, dtype=np.int32)

    total_power = int(agent_levels.sum())
    max_food_level = min(int(cfg.lbf["max_food_level"]), total_power)
    max_agent_level = int(agent_levels.max())
    difficulty = str(cfg.lbf["difficulty"])

    if difficulty == "strict_coop":
        min_coop_level = min(max_agent_level + 1, max_food_level)
        food_levels = rng.integers(
            min_coop_level, max_food_level + 1, size=n_foods, dtype=np.int32
        )
    elif difficulty == "mixed":
        food_levels = rng.integers(1, max_food_level + 1, size=n_foods, dtype=np.int32)
        if n_foods >= 2 and max_food_level > max_agent_level:
            # Ensure mixed episodes always include at least one cooperative item.
            if not np.any(food_levels > max_agent_level):
                idx = int(rng.integers(n_foods))
                food_levels[idx] = int(rng.integers(max_agent_level + 1, max_food_level + 1))
    else:
        raise ValueError(f"Unsupported difficulty '{difficulty}'; expected 'mixed' or 'strict_coop'")

    return agent_levels, food_levels


def resolve_cooperative_loads(
    agent_positions: np.ndarray,
    agent_levels: np.ndarray,
    actions: np.ndarray,
    food_positions: np.ndarray,
    food_levels: np.ndarray,
    food_active: np.ndarray,
    pickup_radius: float,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Evaluate simultaneous LOAD actions within `pickup_radius`.

    Each loading agent contributes to its nearest active food within `pickup_radius`.
    Food `j` is collected iff the sum of contributing agent levels >= `food_levels[j]`.
    """
    n_agents = len(agent_positions)
    acts = np.asarray(actions, dtype=np.int64)
    is_loading = acts == int(Action.LOAD)

    coop_rewards = np.zeros(n_agents, dtype=np.float32)
    failed_load_mask = np.zeros(n_agents, dtype=bool)
    active_mask = np.asarray(food_active, dtype=bool)

    if n_agents == 0 or len(food_positions) == 0 or not np.any(active_mask) or not np.any(is_loading):
        failed_load_mask = is_loading.copy()
        return [], coop_rewards, failed_load_mask

    total_food_level = float(np.sum(food_levels))
    if total_food_level <= 0.0:
        total_food_level = 1.0

    dists = np.linalg.norm(
        agent_positions[:, None, :] - food_positions[None, :, :], axis=-1
    )
    masked_dists = np.where(active_mask[None, :], dists, np.inf)

    nearest_food = np.argmin(masked_dists, axis=1)
    nearest_dist = masked_dists[np.arange(n_agents), nearest_food]

    # Only agents pressing LOAD within pickup_radius contribute to their nearest food.
    assigned_food = np.where(is_loading & (nearest_dist <= pickup_radius), nearest_food, -1)
    failed_load_mask = is_loading & (assigned_food < 0)

    collected: list[int] = []
    levels_f = np.asarray(agent_levels, dtype=np.float32)

    for food_idx in np.unique(assigned_food[assigned_food >= 0]):
        loaders = np.flatnonzero(assigned_food == food_idx)
        combined_power = float(levels_f[loaders].sum())
        required_power = float(food_levels[food_idx])

        if combined_power >= required_power:
            collected.append(int(food_idx))
            normalized_value = required_power / total_food_level
            coop_rewards[loaders] += (levels_f[loaders] / combined_power) * normalized_value
        else:
            failed_load_mask[loaders] = True

    return collected, coop_rewards, failed_load_mask


def compute_step_rewards(
    coop_rewards: np.ndarray,
    failed_load_mask: np.ndarray,
    collisions: np.ndarray,
    prev_nearest_food_dist: np.ndarray | None,
    curr_nearest_food_dist: np.ndarray | None,
    cfg: LBFConfig,
) -> np.ndarray:
    """Combine cooperative foraging payoff with penalties and optional potential shaping."""
    reward_cfg = cfg.reward
    mode = str(reward_cfg["mode"])
    if mode not in {"shaped", "sparse"}:
        raise ValueError(f"Unsupported reward mode '{mode}'; expected 'shaped' or 'sparse'")

    rewards = np.asarray(coop_rewards, dtype=np.float32).copy()
    rewards += np.float32(reward_cfg["step_penalty"])
    rewards[np.asarray(failed_load_mask, dtype=bool)] += np.float32(reward_cfg["failed_load_penalty"])
    rewards[np.asarray(collisions, dtype=bool)] += np.float32(reward_cfg["collision_penalty"])

    if (
        mode == "shaped"
        and prev_nearest_food_dist is not None
        and curr_nearest_food_dist is not None
    ):
        prev_d = np.asarray(prev_nearest_food_dist, dtype=np.float32)
        curr_d = np.asarray(curr_nearest_food_dist, dtype=np.float32)
        max_move = (
            float(cfg.robot["max_speed"])
            * float(cfg.world["step_time"])
            * float(cfg.world["substeps"])
        )
        # Skip shaping on steps where nearest-food distance jumps due to a food disappearing.
        continuous_target = (
            (coop_rewards <= 0.0)
            & (prev_d > 0.0)
            & (curr_d > 0.0)
            & (np.abs(curr_d - prev_d) <= max_move + 1e-4)
        )
        shaping = np.where(
            continuous_target,
            float(reward_cfg["shaping_coef"]) * (prev_d - curr_d),
            0.0,
        ).astype(np.float32)
        rewards += shaping

    return rewards
