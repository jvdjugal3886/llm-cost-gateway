import argparse
import asyncio
import json
from pathlib import Path

from eval.benchmark import render_markdown_report, report_to_dict, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Baseline vs. Routing-Only vs. Full Gateway ablation benchmark."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live OpenAI-compatible provider configured in .env (incurs API cost).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Semantic cache cosine similarity threshold (default: 0.75).",
    )
    parser.add_argument(
        "--no-latency",
        action="store_true",
        help="Disable simulated sleep latency in dry_run mode.",
    )
    parser.add_argument(
        "--out-dir",
        default="eval/results",
        help="Directory to write benchmark_report.md and benchmark_results.json.",
    )
    args = parser.parse_args()

    provider_mode = "live" if args.live else "dry_run"
    report = asyncio.run(
        run_benchmark(
            provider_mode=provider_mode,
            similarity_threshold=args.threshold,
            simulate_latency=not args.no_latency,
        )
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "benchmark_report.md"
    json_path = out_dir / "benchmark_results.json"

    markdown = render_markdown_report(report)
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(report_to_dict(report), indent=2), encoding="utf-8")

    print(markdown)
    print(f"Saved report: {md_path}")
    print(f"Saved JSON:   {json_path}")


if __name__ == "__main__":
    main()
