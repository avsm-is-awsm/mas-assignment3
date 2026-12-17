"""Tests for evaluation metrics and plotting."""

from pathlib import Path

from task5_eval_viz.evaluate import evaluate_checkpoint
from task5_eval_viz.plot_results import plot_comparison


def test_evaluate_checkpoint_generates_summary_and_plots(tmp_path: Path) -> None:
    evaluate_checkpoint(
        checkpoint=None,
        map_name="empty",
        eval_scales=[2],
        episodes=1,
        seed=3,
        out_dir=tmp_path,
    )
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "scaling_summary.png").exists()


def test_plot_comparison_generates_report_figures(tmp_path: Path) -> None:
    summary = tmp_path / "summary.csv"
    summary.write_text(
        "n_agents,collection_rate_mean,collection_rate_std,normalized_return_mean,"
        "normalized_return_std,makespan_mean,makespan_std,collisions_mean,"
        "collisions_std,coop_collection_rate_mean,coop_collection_rate_std,"
        "mean_degree_mean,mean_degree_std\n"
        "4,0.5,0.1,0.4,0.1,80,5,1,0.5,0.3,0.1,1.2,0.2\n",
        encoding="utf-8",
    )
    plot_comparison(
        [
            ("GNN", summary),
        ],
        tmp_path,
        "Test",
    )
    assert (tmp_path / "scaling_comparison.png").exists()
