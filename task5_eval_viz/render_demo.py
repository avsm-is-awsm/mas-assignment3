"""Render ir-sim episodes and export GIFs with communication edges."""

from __future__ import annotations

import argparse
from pathlib import Path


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
    # TODO: run policy and call env.render(attention_weights=attn) each step
    raise NotImplementedError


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
