"""Training script for GNN-DQN and IDQN."""

from __future__ import annotations

import argparse
from pathlib import Path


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


def main() -> None:
    args = build_parser().parse_args()
    # TODO: wire LBFIRSimEnv + MARLTrainer episode loop, logging, and checkpoint saving
    raise NotImplementedError(
        f"Training loop not implemented yet (algo={args.algo}, map={args.map}, N={args.n_agents})"
    )


if __name__ == "__main__":
    main()
