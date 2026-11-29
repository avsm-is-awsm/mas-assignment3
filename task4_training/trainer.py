"""Double-DQN trainer with Polyak target updates and KL attention regularization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from contract.types import LBFConfig, StepObservation


class MARLTrainer:
    """Trainer supporting both `gnn_dqn` and `idqn`."""

    def __init__(self, cfg: LBFConfig, device: torch.device | None = None) -> None:
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # TODO: init online/target networks, Adam optimizer, and GraphReplayBuffer

    def select_actions(
        self,
        step_obs: StepObservation,
        epsilon: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return `(actions, mean_attention_or_None)`."""
        raise NotImplementedError

    def store_transition(
        self,
        obs: StepObservation,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: StepObservation,
        done: bool,
    ) -> None:
        raise NotImplementedError

    def train_step(self) -> dict[str, float]:
        """Run one Double-DQN gradient step (plus KL attention loss for GNN-DQN)."""
        raise NotImplementedError

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | None = None,
    ) -> "MARLTrainer":
        raise NotImplementedError
