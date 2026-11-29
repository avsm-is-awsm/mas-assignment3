"""LBF environment wrapper built on ir-sim."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from contract.types import (
    Action,
    EpisodeMetrics,
    LBFConfig,
    MapSpec,
    StepObservation,
    StepOutput,
    load_config,
)


class LBFIRSimEnv:
    """Level-Based Foraging environment wrapping `irsim.EnvBase`."""

    def __init__(
        self,
        cfg: LBFConfig | None = None,
        n_agents: int | None = None,
        headless: bool = True,
        save_ani: bool = False,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        self.n_agents = int(n_agents if n_agents is not None else self.cfg.lbf["n_agents"])
        self.headless = headless
        self.save_ani = save_ani
        self.seed = seed
        self.map_spec: MapSpec | None = None
        self.env: Any = None
        self.step_count = 0

    def reset(
        self,
        seed: int | None = None,
        n_agents: int | None = None,
    ) -> StepObservation:
        """Reset arena, respawn robots and food items, and return initial observation."""
        # TODO: use load_occupancy_map, assign_levels, and build_step_observation
        raise NotImplementedError

    def step(self, actions: np.ndarray | Sequence[int | Action]) -> StepOutput:
        """Run `world.substeps` physics ticks, resolve LOAD actions, and return StepOutput."""
        # TODO: step irsim, call resolve_cooperative_loads, delete_objects, compute_step_rewards
        raise NotImplementedError

    def render(self, attention_weights: np.ndarray | None = None) -> None:
        """Render current frame and optionally overlay GNN communication edges."""
        # TODO: call env.render() first, then draw_trajectory(..., refresh=True) for edges
        raise NotImplementedError

    def get_metrics(self) -> EpisodeMetrics:
        """Return summary metrics for the episode."""
        raise NotImplementedError

    def close(self, save_gif_path: str | None = None) -> None:
        """Close the simulator and optionally export GIF animation."""
        raise NotImplementedError
