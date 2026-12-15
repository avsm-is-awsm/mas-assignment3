"""GNN-DQN and IDQN Q-networks."""

from __future__ import annotations

import torch
import torch.nn as nn


class _QHead(nn.Module):
    def __init__(self, width: int, hidden: int, actions: int, dueling: bool):
        super().__init__()

        self.advantage = nn.Sequential(
            nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, actions)
        )
        self.dueling = dueling
        if dueling:
            self.value = nn.Sequential(
                nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )

    def forward(self, x):
        advantage = self.advantage(x)
        if not self.dueling:
            return advantage
        value = self.value(x)
        mean_advantage = advantage.mean(dim=-1, keepdim=True)
        return value + advantage - mean_advantage


class IDQNNetwork(nn.Module):
    # single dueling DQN
    def __init__(
        self,
        idqn_obs_dim: int,
        num_actions: int,
        hidden_dim: int = 64,
        dueling: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(idqn_obs_dim, hidden_dim), nn.ReLU())
        self.head = _QHead(hidden_dim, hidden_dim, num_actions, dueling)

    def forward(self, idqn_obs: torch.Tensor) -> torch.Tensor:
        """Return Q-values of shape `(B, N, num_actions)`."""
        features = self.encoder(idqn_obs)  # 55 → 64
        return self.head(features)         # 64 → 6


class SpatialEdgeGATLayer(nn.Module):
    """Multi-head graph attention layer with spatial edge features."""

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.message = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        edge_feats: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(updated_h, attn_weights)` with shapes `(B, N, D)` and `(B, H, N, N)`."""
        
        b, n, d = h.shape
        senders = h.unsqueeze(1).expand(b, n, n, d)
        pairs = torch.cat([senders, edge_feats], dim=-1)

        q = self.query(h).reshape(b, n, self.num_heads, self.head_dim)
        k = self.key(pairs).reshape(b, n, n, self.num_heads, self.head_dim)
        v = self.message(pairs).reshape(b, n, n, self.num_heads, self.head_dim)

        scores = (q.unsqueeze(2) * k).sum(dim=-1) / self.head_dim**0.5
        if agent_mask is not None:
            adj = adj & agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2)
        allowed = adj.unsqueeze(-1)
        scores = scores.masked_fill(~allowed, -1e9)
        weights = scores.softmax(dim=2).masked_fill(~allowed, 0)

        mixed = (weights.unsqueeze(-1) * v).sum(dim=2)
        update = self.output(mixed.reshape(b, n, d))
        return update, weights.permute(0, 3, 1, 2)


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
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.layers = nn.ModuleList(
            SpatialEdgeGATLayer(hidden_dim, edge_dim, num_heads) for _ in range(num_layers)
        )
        self.head = _QHead(2 * hidden_dim, hidden_dim, num_actions, dueling)

    def forward(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        edge_feats: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return Q-values of shape `(B, N, num_actions)`."""
        h0 = self.encoder(obs)
        h = h0
        attention = []
        for layer in self.layers:
            update, weights = layer(h, adj, edge_feats, agent_mask)
            h = h + torch.relu(update)
            attention.append(weights)
        features = torch.cat([h0, h], dim=-1)
        q = self.head(features)
        if agent_mask is not None:
            q = q.masked_fill(~agent_mask.unsqueeze(-1), 0)
        return q, attention
