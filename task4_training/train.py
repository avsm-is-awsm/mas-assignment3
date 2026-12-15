"""Training script for GNN-DQN and IDQN."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

from contract.types import LBFConfig, load_config
from task1_map_env.env import LBFIRSimEnv
from task4_training.trainer import MARLTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GNN-DQN or IDQN on LBF in ir-sim.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--algo", type=str, choices=["gnn_dqn", "idqn"], default="gnn_dqn")
    parser.add_argument("--map", type=str, default="cave")
    parser.add_argument("--n-agents", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kl-lambda", type=float, default=0.03)
    parser.add_argument("--gat-layers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/default"))
    return parser


def evaluate(
    trainer: MARLTrainer,
    env: LBFIRSimEnv,
    n_agents: int,
    episodes: int,
    base_seed: int,
) -> dict[str, float]:
    metrics = []
    for i in range(episodes):
        obs = env.reset(seed=base_seed + i, n_agents=n_agents)
        while True:
            actions, _ = trainer.select_actions(obs, epsilon=0.0)
            out = env.step(actions)
            obs = out.next_obs
            if out.terminated or out.truncated:
                break
        metrics.append(env.get_metrics())
    return {
        "normalized_return": float(np.mean([m.normalized_return for m in metrics])),
        "collection_rate": float(np.mean([m.collection_rate for m in metrics])),
        "coop_collection_rate": float(np.mean([m.coop_collection_rate for m in metrics])),
        "makespan": float(np.mean([m.makespan for m in metrics])),
        "collisions": float(np.mean([m.collisions for m in metrics])),
    }


def train(cfg: LBFConfig, out_dir: Path, eval_episodes: int = 10) -> dict[str, float]:
    tr = cfg.training
    seed = int(tr["seed"])
    episodes = int(tr["episodes"])
    warmup = max(int(tr["warmup_steps"]), int(tr["batch_size"]))
    eps_start, eps_end = float(tr["eps_start"]), float(tr["eps_end"])
    eps_decay = max(int(tr["eps_decay_steps"]), 1)
    eval_interval = max(int(tr["eval_interval"]), 1)
    n_agents = int(cfg.lbf["n_agents"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = MARLTrainer(cfg)
    env = LBFIRSimEnv(cfg=cfg, n_agents=n_agents, headless=True, seed=seed)
    eval_env = LBFIRSimEnv(cfg=cfg, n_agents=n_agents, headless=True, seed=seed + 10_000)

    fields = ["episode", "step", "epsilon", "return", "collection_rate", "makespan", "collisions", "td_loss", "kl_loss", "eval_return", "eval_collection_rate"]
    best_ret = -float("inf")
    last_eval: dict[str, float] = {}
    step = 0

    try:
        with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            for ep in range(1, episodes + 1):
                obs = env.reset(seed=seed * 100_000 + ep, n_agents=n_agents)
                td_losses, kl_losses = [], []

                while True:
                    eps = eps_start + min(step / eps_decay, 1.0) * (eps_end - eps_start)
                    actions, _ = trainer.select_actions(obs, epsilon=eps)
                    out = env.step(actions)
                    trainer.store_transition(obs, actions, out.rewards, out.next_obs, done=out.terminated)
                    obs = out.next_obs
                    step += 1

                    if len(trainer.replay_buffer) >= warmup:
                        stats = trainer.train_step()
                        td_losses.append(stats["td_loss"])
                        kl_losses.append(stats["kl_loss"])

                    if out.terminated or out.truncated:
                        break

                m = env.get_metrics()
                row = {
                    "episode": ep,
                    "step": step,
                    "epsilon": round(eps, 4),
                    "return": round(m.normalized_return, 4),
                    "collection_rate": round(m.collection_rate, 4),
                    "makespan": m.makespan,
                    "collisions": m.collisions,
                    "td_loss": float(np.mean(td_losses)) if td_losses else "",
                    "kl_loss": float(np.mean(kl_losses)) if kl_losses else "",
                    "eval_return": "",
                    "eval_collection_rate": "",
                }

                if ep % eval_interval == 0 or ep == episodes:
                    last_eval = evaluate(trainer, eval_env, n_agents, eval_episodes, seed * 100_000 + 50_000)
                    row["eval_return"] = round(last_eval["normalized_return"], 4)
                    row["eval_collection_rate"] = round(last_eval["collection_rate"], 4)
                    if last_eval["normalized_return"] >= best_ret:
                        best_ret = last_eval["normalized_return"]
                        trainer.save(out_dir / "best.pt", metadata={"episode": ep, "step": step, **last_eval})
                    print(
                        f"ep {ep:4d}/{episodes} | eps {eps:.2f} | "
                        f"eval_ret {last_eval['normalized_return']:.3f} | "
                        f"coll {last_eval['collection_rate']:.3f} | "
                        f"makespan {last_eval['makespan']:.1f}",
                        flush=True,
                    )

                writer.writerow(row)
                f.flush()

        trainer.save(out_dir / "final.pt", metadata={"episode": episodes, "step": step, **last_eval})
        return last_eval
    finally:
        env.close()
        eval_env.close()


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    cfg.raw["model"]["algo"] = args.algo
    cfg.raw["model"]["gat_layers"] = args.gat_layers
    cfg.raw["world"]["map_name"] = args.map
    cfg.raw["lbf"]["n_agents"] = args.n_agents
    cfg.raw["training"]["episodes"] = args.episodes
    cfg.raw["training"]["seed"] = args.seed
    cfg.raw["training"]["kl_reg_lambda"] = args.kl_lambda
    train(cfg, args.out)


if __name__ == "__main__":
    main()
