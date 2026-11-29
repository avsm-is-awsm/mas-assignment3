"""Replay buffer for multi-agent graph transitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from contract.types import StepObservation


@dataclass
class TransitionBatch:
    obs: torch.Tensor              # (B, N_max, obs_dim)
    idqn_obs: torch.Tensor         # (B, N_max, idqn_obs_dim)
    adj: torch.Tensor              # (B, N_max, N_max) bool
    edge_feats: torch.Tensor       # (B, N_max, N_max, edge_dim)
    actions: torch.Tensor          # (B, N_max) int64
    rewards: torch.Tensor          # (B, N_max) float32
    next_obs: torch.Tensor         # (B, N_max, obs_dim)
    next_idqn_obs: torch.Tensor    # (B, N_max, idqn_obs_dim)
    next_adj: torch.Tensor         # (B, N_max, N_max) bool
    next_edge_feats: torch.Tensor  # (B, N_max, N_max, edge_dim)
    done: torch.Tensor             # (B,) bool
    agent_mask: torch.Tensor       # (B, N_max) bool


class GraphReplayBuffer:
    """Ring buffer supporting fixed-N and variable-N padded mini-batches."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)

    def push(
        self,
        obs: StepObservation,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: StepObservation,
        done: bool,
    ) -> None:
        raise NotImplementedError

    def sample(self, batch_size: int, device: torch.device) -> TransitionBatch:
        # TODO: pad tensors to max N in batch and build agent_mask on device
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
