"""Multi-scale evaluation and plot export."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained MARL agents across scales N.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--map", type=str, default="cave")
    parser.add_argument("--eval-scales", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results/eval"))
    return parser


def evaluate_checkpoint(
    checkpoint: Path,
    map_name: str,
    eval_scales: list[int],
    episodes: int,
    seed: int,
    out_dir: Path,
) -> None:
    """Run scaling evaluation across `eval_scales` and save metrics and figures."""
    # TODO: evaluate MARLTrainer.load(checkpoint) (or GreedyCoopPolicy) across scales and save plots
    raise NotImplementedError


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
