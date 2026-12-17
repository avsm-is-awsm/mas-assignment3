"""Render ir-sim episodes and export GIFs with communication edges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from contract.types import load_config
from task1_map_env.env import LBFIRSimEnv
from task2_lbf_rules.heuristics import GreedyCoopPolicy
from task4_training.trainer import MARLTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render an LBF episode in ir-sim.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--map", type=str, default="cave")
    parser.add_argument("--n-agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-gif", type=Path, default=None)
    parser.add_argument("--no-display", action="store_true")
    return parser


def render_episode(
    checkpoint: Path | None,
    map_name: str,
    n_agents: int,
    seed: int,
    save_gif: Path | None,
    display: bool,
) -> None:
    """Run one episode in `LBFIRSimEnv` with rendering enabled."""
    if checkpoint is None:
        cfg = load_config("configs/default.yaml")
        trainer = None
        policy = None
    else:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        trainer = MARLTrainer.load(checkpoint)
        cfg = trainer.cfg
        policy = None

    cfg.raw["world"]["map_name"] = map_name
    cfg.raw["lbf"]["n_agents"] = n_agents

    if save_gif is not None:
        save_gif = Path(save_gif)
        save_gif.parent.mkdir(parents=True, exist_ok=True)

    env = LBFIRSimEnv(
        cfg=cfg,
        n_agents=n_agents,
        headless=not display,
        save_ani=save_gif is not None,
        seed=seed,
    )
    try:
        obs = env.reset(seed=seed, n_agents=n_agents)
        if trainer is None:
            policy = GreedyCoopPolicy(cfg, seed=seed)
            policy.reset()

        while True:
            if trainer is None:
                actions = policy.select_actions(obs)
                attention = None
            else:
                actions, attention = trainer.select_actions(obs, epsilon=0.0)
            if attention is not None:
                attention = np.asarray(attention, dtype=np.float32)
                if attention.shape != (n_agents, n_agents):
                    attention = None
            env.render(attention_weights=attention)

            out = env.step(actions)
            obs = out.next_obs
            if out.terminated or out.truncated:
                break
        env.render(attention_weights=attention)
    finally:
        env.close(save_gif_path=str(save_gif) if save_gif is not None else None)


def main() -> None:
    args = build_parser().parse_args()
    render_episode(
        checkpoint=args.checkpoint,
        map_name=args.map,
        n_agents=args.n_agents,
        seed=args.seed,
        save_gif=args.save_gif,
        display=not args.no_display,
    )


if __name__ == "__main__":
    main()
