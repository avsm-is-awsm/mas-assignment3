"""Plot and combine Task 5 scaling summaries for report figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    ("collection_rate", "Collection rate"),
    ("normalized_return", "Normalized return"),
    ("makespan", "Makespan (steps)"),
    ("collisions", "Collisions per episode"),
    ("coop_collection_rate", "Cooperative collection rate"),
    ("mean_degree", "Mean communication degree"),
)


def read_summary(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {path}")

    scales = np.asarray([int(row["n_agents"]) for row in rows], dtype=np.int64)
    means = {
        metric: np.asarray([float(row[f"{metric}_mean"]) for row in rows], dtype=np.float64)
        for metric, _ in METRICS
    }
    stds = {
        metric: np.asarray([float(row[f"{metric}_std"]) for row in rows], dtype=np.float64)
        for metric, _ in METRICS
    }
    return scales, means, stds


def plot_comparison(
    summaries: list[tuple[str, Path]],
    out_dir: Path,
    title_suffix: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = [(label, *read_summary(path)) for label, path in summaries]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (metric, label) in zip(axes.ravel(), METRICS):
        for policy_label, scales, means, stds in loaded:
            ax.plot(scales, means[metric], marker="o", linewidth=2, label=policy_label)
            ax.fill_between(
                scales,
                means[metric] - stds[metric],
                means[metric] + stds[metric],
                alpha=0.12,
            )
        ax.set_title(label)
        ax.set_xlabel("Number of agents (N)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(loaded), frameon=False)
    fig.suptitle(title_suffix)
    fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.96))
    fig.savefig(out_dir / "scaling_comparison.png", dpi=220)
    plt.close(fig)

    for metric, label in METRICS:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for policy_label, scales, means, stds in loaded:
            ax.plot(scales, means[metric], marker="o", linewidth=2, label=policy_label)
            ax.fill_between(
                scales,
                means[metric] - stds[metric],
                means[metric] + stds[metric],
                alpha=0.12,
            )
        ax.set_title(f"{label} - {title_suffix}")
        ax.set_xlabel("Number of agents (N)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{metric}_vs_scale.png", dpi=220)
        plt.close(fig)


def plot_training_curves(metrics_path: Path, out_dir: Path, title: str) -> None:
    with open(metrics_path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {metrics_path}")

    episode = np.asarray([int(row["episode"]) for row in rows], dtype=np.int64)
    curves = (
        ("eval_collection_rate", "Evaluation collection rate"),
        ("eval_return", "Evaluation normalized return"),
        ("td_loss", "TD loss"),
        ("kl_loss", "KL loss"),
        ("makespan", "Training makespan"),
        ("collisions", "Training collisions"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (column, label) in zip(axes.ravel(), curves):
        values = np.asarray(
            [np.nan if row[column] == "" else float(row[column]) for row in rows],
            dtype=np.float64,
        )
        valid = np.isfinite(values)
        ax.plot(episode[valid], values[valid], linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel("Episode")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=220)
    plt.close(fig)


def plot_training_comparison(runs: list[tuple[str, Path]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for label, metrics_path in runs:
        with open(metrics_path, "r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        episode = np.asarray([int(row["episode"]) for row in rows], dtype=np.int64)

        normalized_return = np.asarray(
            [np.nan if row["eval_return"] == "" else float(row["eval_return"]) for row in rows],
            dtype=np.float64,
        )
        collection_rate = np.asarray(
            [
                np.nan if row["eval_collection_rate"] == ""
                else float(row["eval_collection_rate"])
                for row in rows
            ],
            dtype=np.float64,
        )

        return_valid = np.isfinite(normalized_return)
        collection_valid = np.isfinite(collection_rate)
        axes[0].plot(episode[return_valid], normalized_return[return_valid], label=label)
        axes[1].plot(episode[collection_valid], collection_rate[collection_valid], label=label)

    axes[0].set_title("Validation normalized return")
    axes[1].set_title("Validation collection rate")
    axes[0].set_ylabel("Normalized return")
    axes[1].set_ylabel("Collection rate")
    for axis in axes:
        axis.set_xlabel("Episode")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot Task 5 scaling summaries.")
    parser.add_argument("--summary", nargs="+", required=True, help="LABEL=PATH pairs")
    parser.add_argument("--title", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summaries: list[tuple[str, Path]] = []
    for item in args.summary:
        label, separator, path = item.partition("=")
        if not separator:
            raise ValueError(f"Expected LABEL=PATH, got '{item}'")
        summaries.append((label, Path(path)))
    plot_comparison(summaries, args.out, args.title)


if __name__ == "__main__":
    main()
