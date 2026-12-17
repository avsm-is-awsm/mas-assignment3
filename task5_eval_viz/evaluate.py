"""Multi-scale evaluation and plot export."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contract.types import EpisodeMetrics, load_config
from task1_map_env.env import LBFIRSimEnv
from task2_lbf_rules.heuristics import GreedyCoopPolicy
from task4_training.trainer import MARLTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained MARL agents across scales N.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--map", type=str, default="cave")
    parser.add_argument("--eval-scales", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results/eval"))
    return parser


def evaluate_checkpoint(
    checkpoint: Path | None,
    map_name: str,
    eval_scales: list[int],
    episodes: int,
    seed: int,
    out_dir: Path,
) -> None:
    """Run scaling evaluation across `eval_scales` and save metrics and figures."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint is None:
        cfg = load_config("configs/default.yaml")
        trainer = None
    else:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        trainer = MARLTrainer.load(checkpoint)
        cfg = trainer.cfg

    cfg.raw["world"]["map_name"] = map_name

    metric_names = (
        "normalized_return",
        "collection_rate",
        "coop_collection_rate",
        "makespan",
        "collisions",
        "failed_loads",
        "mean_degree",
    )
    rows: list[dict[str, float | int]] = []

    for n_agents in eval_scales:
        episode_metrics: list[EpisodeMetrics] = []
        policy_reset = None
        env = LBFIRSimEnv(cfg=cfg, n_agents=n_agents, headless=True, seed=seed + n_agents)
        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + n_agents * 100_000 + episode, n_agents=n_agents)
                if trainer is None:
                    policy_reset = GreedyCoopPolicy(cfg, seed=seed + episode)
                    policy_reset.reset()

                while True:
                    if trainer is None:
                        actions = policy_reset.select_actions(obs)
                    else:
                        actions, _ = trainer.select_actions(obs, epsilon=0.0)
                    out = env.step(actions)
                    obs = out.next_obs
                    if out.terminated or out.truncated:
                        break
                episode_metrics.append(env.get_metrics())
        finally:
            env.close()

        row: dict[str, float | int] = {"n_agents": n_agents}
        for name in metric_names:
            values = np.asarray([getattr(metric, name) for metric in episode_metrics], dtype=np.float64)
            row[f"{name}_mean"] = float(values.mean()) if len(values) else 0.0
            row[f"{name}_std"] = float(values.std(ddof=0)) if len(values) else 0.0
        row["episodes"] = episodes
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else ["n_agents"]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    scales = np.asarray([int(row["n_agents"]) for row in rows], dtype=np.int64)
    plots = (
        ("collection_rate", "Collection rate", "collection_rate_vs_scale.png"),
        ("normalized_return", "Normalized return", "normalized_return_vs_scale.png"),
        ("makespan", "Makespan (steps)", "makespan_vs_scale.png"),
        ("collisions", "Collisions", "collisions_vs_scale.png"),
        ("coop_collection_rate", "Cooperative collection rate", "coop_collection_rate_vs_scale.png"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes_flat = axes.ravel()
    for ax, (name, label, filename) in zip(axes_flat, plots):
        means = np.asarray([row[f"{name}_mean"] for row in rows], dtype=np.float64)
        stds = np.asarray([row[f"{name}_std"] for row in rows], dtype=np.float64)
        ax.plot(scales, means, marker="o", linewidth=2)
        ax.fill_between(scales, means - stds, means + stds, alpha=0.15)
        ax.set_title(label)
        ax.set_xlabel("Number of agents (N)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)

        single, single_ax = plt.subplots(figsize=(6.4, 4.2))
        single_ax.plot(scales, means, marker="o", linewidth=2)
        single_ax.fill_between(scales, means - stds, means + stds, alpha=0.15)
        single_ax.set_title(label)
        single_ax.set_xlabel("Number of agents (N)")
        single_ax.set_ylabel(label)
        single_ax.grid(alpha=0.25)
        single.tight_layout()
        single.savefig(out_dir / filename, dpi=200)
        plt.close(single)

    axes_flat[-1].axis("off")
    fig.suptitle(f"Scaling evaluation on {map_name}")
    fig.tight_layout()
    fig.savefig(out_dir / "scaling_summary.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    evaluate_checkpoint(
        checkpoint=args.checkpoint,
        map_name=args.map,
        eval_scales=args.eval_scales,
        episodes=args.episodes,
        seed=args.seed,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
