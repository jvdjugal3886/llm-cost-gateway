import asyncio

from eval.benchmark import render_markdown_report, run_benchmark
from eval.dataset import build_golden_dataset


def test_golden_dataset_has_balanced_categories() -> None:
    dataset = build_golden_dataset()
    assert len(dataset) == 50
    categories = {c.category for c in dataset}
    assert categories == {"simple", "repeat_exact", "repeat_semantic", "mid", "hard"}
    ids = [c.case_id for c in dataset]
    assert len(ids) == len(set(ids))


def test_ablation_shows_monotonic_cost_reduction_and_high_precision() -> None:
    report = asyncio.run(
        run_benchmark(
            provider_mode="dry_run",
            similarity_threshold=0.75,
            simulate_latency=False,
        )
    )
    baseline, routing_only, full = report.modes

    assert baseline.total_cost_usd > routing_only.total_cost_usd > full.total_cost_usd
    assert baseline.savings_pct == 0.0
    assert routing_only.savings_pct > 60.0
    assert full.savings_pct > routing_only.savings_pct
    assert full.token_matched_savings_pct > 40.0
    assert full.exact_cache_hits >= 6
    assert full.semantic_cache_hits >= 4
    assert full.cache_precision_pct == 100.0
    assert full.routing_adequacy_pct >= 95.0

    md = render_markdown_report(report)
    assert "Ablation Results" in md
    assert "Full Optimized Gateway" in md
