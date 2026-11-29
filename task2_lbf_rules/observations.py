"""Local observation vectors and spatial proximity graph builder."""

from __future__ import annotations

import numpy as np

from contract.types import LBFConfig, StepObservation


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
    # TODO: fill 11D self state + lidar + K_f food slots, K_a teammate slots for idqn_obs,
    # and comm_radius adjacency/edge features; call result.validate(expected_n=N)
    raise NotImplementedError
