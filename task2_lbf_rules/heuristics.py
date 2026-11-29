"""Simple rule-based baseline policy."""

from __future__ import annotations

import numpy as np

from contract.types import LBFConfig, StepObservation


class GreedyCoopPolicy:
    """Greedy heuristic baseline using local food visibility and LiDAR."""

    def __init__(self, cfg: LBFConfig) -> None:
        self.cfg = cfg

    def select_actions(self, step_obs: StepObservation) -> np.ndarray:
        """Return discrete action array of shape `(N,)`."""
        raise NotImplementedError
