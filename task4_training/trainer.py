"""Double-DQN trainer with Polyak target updates and KL attention regularization."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from contract.types import Action, LBFConfig, StepObservation, compute_obs_dims
from task3_gnn_model.networks import GNNQNetwork, IDQNNetwork
from task3_gnn_model.replay_buffer import GraphReplayBuffer


class MARLTrainer:
    """Trainer supporting both `gnn_dqn` and `idqn`."""

    def __init__(self, cfg: LBFConfig, device: torch.device | None = None) -> None:
        self.cfg = LBFConfig(raw=deepcopy(cfg.raw))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.algo = str(self.cfg.model["algo"])
        self.num_actions = len(Action)

        obs_dim, idqn_obs_dim, edge_dim = compute_obs_dims(self.cfg)
        hidden = int(self.cfg.model["hidden_dim"])
        dueling = bool(self.cfg.model["dueling"])

        self.online_net: nn.Module
        if self.algo == "gnn_dqn":
            self.online_net = GNNQNetwork(
                obs_dim,
                edge_dim,
                self.num_actions,
                hidden_dim=hidden,
                num_layers=int(self.cfg.model["gat_layers"]),
                num_heads=int(self.cfg.model["gat_heads"]),
                dueling=dueling,
            ).to(self.device)
        elif self.algo == "idqn":
            self.online_net = IDQNNetwork(
                idqn_obs_dim, self.num_actions, hidden_dim=hidden, dueling=dueling
            ).to(self.device)
        else:
            raise ValueError(f"Unsupported algo '{self.algo}'")

        self.target_net = deepcopy(self.online_net).to(self.device).eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)

        tr = self.cfg.training
        seed = int(tr.get("seed", 0))
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=float(tr["lr"]))
        self.replay_buffer = GraphReplayBuffer(int(tr["buffer_capacity"]), seed=seed)

        self.batch_size = int(tr["batch_size"])
        self.gamma = float(tr["gamma"])
        self.tau = float(tr["tau"])
        self.kl_reg_lambda = float(tr["kl_reg_lambda"])
        self.grad_clip_norm = float(tr["grad_clip_norm"])
        self.update_steps = 0
        self.metadata: dict[str, Any] = {}

    @torch.no_grad()
    def select_actions(
        self,
        step_obs: StepObservation,
        epsilon: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return `(actions, mean_attention_or_None)`."""
        n = len(step_obs.obs)
        if self.algo == "gnn_dqn":
            q, attns = self.online_net(
                torch.as_tensor(step_obs.obs, dtype=torch.float32, device=self.device)[None],
                torch.as_tensor(step_obs.adj, dtype=torch.bool, device=self.device)[None],
                torch.as_tensor(step_obs.edge_feats, dtype=torch.float32, device=self.device)[None],
            )
            mean_attn = (
                torch.stack(attns).mean(dim=(0, 1, 2)).cpu().numpy().astype(np.float32)
                if attns
                else None
            )
        else:
            q = self.online_net(
                torch.as_tensor(step_obs.idqn_obs, dtype=torch.float32, device=self.device)[None]
            )
            mean_attn = None

        actions = q[0].argmax(dim=-1).cpu().numpy().astype(np.int64)
        if epsilon > 0.0:
            explore = self.rng.random(n) < epsilon
            actions = np.where(explore, self.rng.integers(0, self.num_actions, size=n), actions)
        return actions, mean_attn

    def store_transition(
        self,
        obs: StepObservation,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: StepObservation,
        done: bool,
    ) -> None:
        self.replay_buffer.push(obs, np.asarray(actions, dtype=np.int64), np.asarray(rewards, dtype=np.float32), next_obs, bool(done))

    @staticmethod
    def _kl_attention_loss(
        online_attns: list[torch.Tensor],
        target_attns: list[torch.Tensor],
        adj: torch.Tensor,
        next_adj: torch.Tensor,
        agent_mask: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        valid = (agent_mask & (~done).unsqueeze(-1)).float()
        if not online_attns or valid.sum().item() == 0:
            return torch.tensor(0.0, device=adj.device)

        shared = (adj & next_adj & agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2)).unsqueeze(1)
        shared_f = shared.float()
        eps = 1e-8

        kls = []
        for p, q in zip(online_attns, target_attns):
            p_n = (p * shared_f) / (p * shared_f).sum(dim=-1, keepdim=True).clamp(min=eps)
            q_n = (q.detach() * shared_f) / (q.detach() * shared_f).sum(dim=-1, keepdim=True).clamp(min=eps)
            kl = torch.where(shared, p_n * (p_n.clamp(min=eps).log() - q_n.clamp(min=eps).log()), 0.0)
            kls.append((kl.sum(dim=-1).clamp(min=0.0).mean(dim=1) * valid).sum() / valid.sum())
        return torch.stack(kls).mean()

    def train_step(self) -> dict[str, float]:
        """Run one Double-DQN gradient step (plus KL attention loss for GNN-DQN)."""
        batch = self.replay_buffer.sample(self.batch_size, self.device)

        if self.algo == "gnn_dqn":
            q_all, online_attns = self.online_net(batch.obs, batch.adj, batch.edge_feats, batch.agent_mask)
            with torch.no_grad():
                next_acts = self.online_net(
                    batch.next_obs, batch.next_adj, batch.next_edge_feats, batch.agent_mask
                )[0].argmax(dim=-1, keepdim=True)
                next_q_target, next_attns = self.target_net(
                    batch.next_obs, batch.next_adj, batch.next_edge_feats, batch.agent_mask
                )
                next_q = next_q_target.gather(-1, next_acts).squeeze(-1)
            kl_loss = self._kl_attention_loss(
                online_attns, next_attns, batch.adj, batch.next_adj, batch.agent_mask, batch.done
            )
        else:
            q_all = self.online_net(batch.idqn_obs)
            with torch.no_grad():
                next_acts = self.online_net(batch.next_idqn_obs).argmax(dim=-1, keepdim=True)
                next_q = self.target_net(batch.next_idqn_obs).gather(-1, next_acts).squeeze(-1)
            kl_loss = torch.tensor(0.0, device=self.device)

        q_taken = q_all.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        target = batch.rewards + self.gamma * (~batch.done).float().unsqueeze(-1) * next_q

        mask = batch.agent_mask.float()
        td_loss = (F.smooth_l1_loss(q_taken, target, reduction="none") * mask).sum() / mask.sum().clamp(min=1.0)
        loss = td_loss + self.kl_reg_lambda * kl_loss if self.algo == "gnn_dqn" else td_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        with torch.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                tp.data.lerp_(op.data, self.tau)

        self.update_steps += 1
        return {"loss": float(loss.item()), "td_loss": float(td_loss.item()), "kl_loss": float(kl_loss.item())}

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "cfg": deepcopy(self.cfg.raw),
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "update_steps": self.update_steps,
                "metadata": {**self.metadata, **(metadata or {})},
            },
            save_path,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | None = None) -> "MARLTrainer":
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
        trainer = cls(LBFConfig(raw=ckpt["cfg"]), device=dev)
        trainer.online_net.load_state_dict(ckpt["online_state_dict"])
        trainer.target_net.load_state_dict(ckpt["target_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        trainer.update_steps = int(ckpt.get("update_steps", 0))
        trainer.metadata = dict(ckpt.get("metadata", {}))
        return trainer
