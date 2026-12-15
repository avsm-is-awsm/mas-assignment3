"""Replay buffer for multi-agent graph transitions."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from random import Random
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
        self._data = deque(maxlen=capacity)
        self.rng = Random(seed)

    def push(
        self,
        obs: StepObservation,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: StepObservation,
        done: bool,
    ) -> None:
        # save the step
        self._data.append(deepcopy((obs, actions, rewards, next_obs, done)))

    def sample(self, batch_size: int, device: torch.device) -> TransitionBatch:
        rows = self.rng.sample(self._data, batch_size)
        current, actions, rewards, future, done = zip(*rows)
        counts = [len(x.obs) for x in current]
        width = max(counts)

        def pad(arrays, dtype=torch.float32, graph=False):
            # pad another bot
            shape = list(arrays[0].shape)
            shape[0] = width
            if graph:
                shape[1] = width
            result = torch.zeros(batch_size, *shape, dtype=dtype)
            for i, array in enumerate(arrays):
                n = counts[i]
                if graph:
                    result[i, :n, :n] = torch.as_tensor(array)
                else:
                    result[i, :n] = torch.as_tensor(array)
            return result.to(device)

        mask = torch.zeros(batch_size, width, dtype=torch.bool)
        for i, n in enumerate(counts):
            mask[i, :n] = True

        return TransitionBatch(
            obs=pad([x.obs for x in current]),
            idqn_obs=pad([x.idqn_obs for x in current]),
            adj=pad([x.adj for x in current], torch.bool, graph=True),
            edge_feats=pad([x.edge_feats for x in current], graph=True),
            actions=pad(actions, torch.long),
            rewards=pad(rewards),
            next_obs=pad([x.obs for x in future]),
            next_idqn_obs=pad([x.idqn_obs for x in future]),
            next_adj=pad([x.adj for x in future], torch.bool, graph=True),
            next_edge_feats=pad([x.edge_feats for x in future], graph=True),
            done=torch.as_tensor(done, dtype=torch.bool, device=device),
            agent_mask=mask.to(device),
        )

    def __len__(self) -> int:
        return len(self._data)
