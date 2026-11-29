"""GNN-DQN and IDQN Q-networks."""

from __future__ import annotations

import torch
import torch.nn as nn


class SpatialEdgeGATLayer(nn.Module):
    """Multi-head graph attention layer with spatial edge features."""

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        edge_feats: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(updated_h, attn_weights)` with shapes `(B, N, D)` and `(B, H, N, N)`."""
        # TODO: condition keys/messages on [h_u || e_{u -> i}] and mask non-neighbors
        raise NotImplementedError


class GNNQNetwork(nn.Module):
    """Graph attention dueling DQN shared across agents."""

    def __init__(
        self,
        obs_dim: int,
        edge_dim: int,
        num_actions: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dueling: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.edge_dim = edge_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dueling = dueling

    def forward(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        edge_feats: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return `(q_values, attn_per_layer)`."""
        # TODO: MLP encoder -> residual SpatialEdgeGATLayers -> dueling head on [h0 || hL]
        raise NotImplementedError


class IDQNNetwork(nn.Module):
    """Independent dueling DQN baseline (no message passing)."""

    def __init__(
        self,
        idqn_obs_dim: int,
        num_actions: int,
        hidden_dim: int = 64,
        dueling: bool = True,
    ) -> None:
        super().__init__()
        self.idqn_obs_dim = idqn_obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.dueling = dueling

    def forward(self, idqn_obs: torch.Tensor) -> torch.Tensor:
        """Return Q-values of shape `(B, N, num_actions)`."""
        raise NotImplementedError
