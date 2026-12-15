"""Local POSG observation vectors and dynamic spatial proximity graph builder."""

from __future__ import annotations

import numpy as np

from contract.types import (
    Action,
    EDGE_FEAT_DIM,
    FOOD_SLOT_DIM,
    LBFConfig,
    SELF_FEAT_DIM,
    StepObservation,
    TEAMMATE_SLOT_DIM,
)


def _pack_food_slots(
    agent_positions: np.ndarray,
    food_positions: np.ndarray,
    food_levels: np.ndarray,
    food_active: np.ndarray,
    k_foods: int,
    obs_radius: float,
    pickup_radius: float,
    max_food_level: float,
) -> np.ndarray:
    """Pack the `k_foods` nearest visible active foods into `(N, k_foods * 6)`."""
    n_agents = len(agent_positions)
    slots = np.zeros((n_agents, k_foods, FOOD_SLOT_DIM), dtype=np.float32)

    active_idx = np.flatnonzero(np.asarray(food_active, dtype=bool))
    if len(active_idx) == 0 or k_foods == 0:
        return slots.reshape(n_agents, -1)

    active_pos = food_positions[active_idx]
    active_lvls = food_levels[active_idx]
    rel = active_pos[None, :, :] - agent_positions[:, None, :]  # (N, F_active, 2)
    dists = np.linalg.norm(rel, axis=-1)

    for i in range(n_agents):
        vis = np.flatnonzero(dists[i] <= obs_radius)
        if len(vis) == 0:
            continue
        order = vis[np.argsort(dists[i, vis])[:k_foods]]
        for slot_idx, f_idx in enumerate(order):
            d = float(dists[i, f_idx])
            slots[i, slot_idx, 0] = rel[i, f_idx, 0] / obs_radius
            slots[i, slot_idx, 1] = rel[i, f_idx, 1] / obs_radius
            slots[i, slot_idx, 2] = d / obs_radius
            slots[i, slot_idx, 3] = float(active_lvls[f_idx]) / max_food_level
            slots[i, slot_idx, 4] = 1.0 if d <= pickup_radius else 0.0
            slots[i, slot_idx, 5] = 1.0

    return slots.reshape(n_agents, -1)


def _pack_teammate_slots(
    rel_agents: np.ndarray,
    agent_dists: np.ndarray,
    agent_levels: np.ndarray,
    load_bits: np.ndarray,
    k_agents: int,
    obs_radius: float,
    max_agent_level: float,
) -> np.ndarray:
    """Pack the `k_agents` nearest visible teammates into `(N, k_agents * 5)` for IDQN."""
    n_agents = len(agent_levels)
    slots = np.zeros((n_agents, k_agents, TEAMMATE_SLOT_DIM), dtype=np.float32)
    if k_agents == 0 or n_agents <= 1:
        return slots.reshape(n_agents, -1)

    for i in range(n_agents):
        vis = np.flatnonzero((agent_dists[i] <= obs_radius) & (np.arange(n_agents) != i))
        if len(vis) == 0:
            continue
        order = vis[np.argsort(agent_dists[i, vis])[:k_agents]]
        for slot_idx, u in enumerate(order):
            slots[i, slot_idx, 0] = rel_agents[i, u, 0] / obs_radius
            slots[i, slot_idx, 1] = rel_agents[i, u, 1] / obs_radius
            slots[i, slot_idx, 2] = agent_dists[i, u] / obs_radius
            slots[i, slot_idx, 3] = float(agent_levels[u]) / max_agent_level
            slots[i, slot_idx, 4] = load_bits[u]

    return slots.reshape(n_agents, -1)


def build_step_observation(
    agent_positions: np.ndarray,
    agent_velocities: np.ndarray,
    agent_levels: np.ndarray,
    agent_collisions: np.ndarray,
    lidar_scans: np.ndarray,
    prev_actions: np.ndarray,
    food_positions: np.ndarray,
    food_levels: np.ndarray,
    food_active: np.ndarray,
    step_count: int,
    cfg: LBFConfig,
) -> StepObservation:
    """Build `StepObservation(obs, idqn_obs, adj, edge_feats)` matching `compute_obs_dims(cfg)`."""
    pos = np.asarray(agent_positions, dtype=np.float32)
    vel = np.asarray(agent_velocities, dtype=np.float32)
    levels = np.asarray(agent_levels, dtype=np.float32)
    collisions = np.asarray(agent_collisions, dtype=np.float32)
    n_agents = len(pos)

    width = float(cfg.world["width"])
    height = float(cfg.world["height"])
    max_steps = max(int(cfg.world["max_steps"]), 1)
    max_speed = max(float(cfg.robot["max_speed"]), 1e-6)
    obs_radius = max(float(cfg.robot["obs_radius"]), 1e-6)
    comm_radius = max(float(cfg.robot["comm_radius"]), 1e-6)
    pickup_radius = float(cfg.robot["pickup_radius"])
    lidar_beams = int(cfg.robot["lidar_beams"])

    max_agent_level = float(max(int(v) for v in cfg.lbf["agent_levels"]))
    max_food_level = float(max(int(cfg.lbf["max_food_level"]), 1))
    k_foods = int(cfg.observation["k_nearest_foods"])
    k_agents = int(cfg.observation["k_nearest_agents"])
    use_intent = bool(cfg.model.get("use_comm_intent_bit", True))

    # 1. Self features (11D)
    self_feats = np.zeros((n_agents, SELF_FEAT_DIM), dtype=np.float32)
    x_norm = np.clip(pos[:, 0] / width, 0.0, 1.0)
    y_norm = np.clip(pos[:, 1] / height, 0.0, 1.0)
    self_feats[:, 0] = x_norm
    self_feats[:, 1] = y_norm
    self_feats[:, 2] = np.clip(vel[:, 0] / max_speed, -1.0, 1.0)
    self_feats[:, 3] = np.clip(vel[:, 1] / max_speed, -1.0, 1.0)
    self_feats[:, 4] = levels / max_agent_level
    self_feats[:, 5] = collisions
    self_feats[:, 6] = max(0.0, 1.0 - float(step_count) / float(max_steps))
    self_feats[:, 7] = x_norm
    self_feats[:, 8] = 1.0 - x_norm
    self_feats[:, 9] = y_norm
    self_feats[:, 10] = 1.0 - y_norm

    # 2. Normalized Lidar2D scans
    lidar_norm = np.clip(
        np.asarray(lidar_scans, dtype=np.float32).reshape(n_agents, lidar_beams) / obs_radius,
        0.0,
        1.0,
    )

    # 3. Nearest visible food slots
    food_slots = _pack_food_slots(
        agent_positions=pos,
        food_positions=np.asarray(food_positions, dtype=np.float32),
        food_levels=np.asarray(food_levels, dtype=np.float32),
        food_active=np.asarray(food_active, dtype=bool),
        k_foods=k_foods,
        obs_radius=obs_radius,
        pickup_radius=pickup_radius,
        max_food_level=max_food_level,
    )

    obs = np.concatenate([self_feats, lidar_norm, food_slots], axis=1).astype(np.float32)

    # 4. Pairwise agent geometry, IDQN teammate slots, and GNN spatial field graph
    rel_agents = pos[None, :, :] - pos[:, None, :]  # rel_agents[i, u] = p_u - p_i
    agent_dists = np.linalg.norm(rel_agents, axis=-1)
    if use_intent:
        load_bits = (np.asarray(prev_actions, dtype=np.int64) == int(Action.LOAD)).astype(np.float32)
    else:
        load_bits = np.zeros(n_agents, dtype=np.float32)

    teammate_slots = _pack_teammate_slots(
        rel_agents=rel_agents,
        agent_dists=agent_dists,
        agent_levels=levels,
        load_bits=load_bits,
        k_agents=k_agents,
        obs_radius=obs_radius,
        max_agent_level=max_agent_level,
    )
    idqn_obs = np.concatenate([obs, teammate_slots], axis=1).astype(np.float32)

    adj = (agent_dists <= comm_radius).astype(bool)
    edge_feats = np.zeros((n_agents, n_agents, EDGE_FEAT_DIM), dtype=np.float32)
    edge_feats[:, :, 0] = rel_agents[:, :, 0] / comm_radius
    edge_feats[:, :, 1] = rel_agents[:, :, 1] / comm_radius
    edge_feats[:, :, 2] = agent_dists / comm_radius
    edge_feats[:, :, 3] = (levels[None, :] - levels[:, None]) / max_agent_level
    edge_feats[:, :, 4] = load_bits[None, :]
    edge_feats[~adj] = 0.0

    step_obs = StepObservation(
        obs=obs,
        idqn_obs=idqn_obs,
        adj=adj,
        edge_feats=edge_feats,
    )
    step_obs.validate(expected_n=n_agents)
    return step_obs
