# Benchmark Report — Smart LLM Cost & Latency Gateway

- **Generated:** `2026-12-27T13:24:48.438847+00:00`
- **Mode:** Simulated Dry-Run (zero API spend; pricing from `app/pricing.py`)
- **Workload:** `50` mixed queries (simple, exact repeats, paraphrased repeats, medium, hard/code)
- **Semantic similarity threshold:** `0.75`

## Ablation Results

| Mode | Total Cost (USD) | End-to-End Savings | Token-Matched Savings | Avg Latency | p50 | p95 | Exact Hits | Semantic Hits | Cache Precision | Prompt-Cache Hits | Routing Adequacy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (All-Frontier)** | `$0.253335` | **0.00%** | `0.00%` | `235.7 ms` | `237.4 ms` | `284.3 ms` | `0` | `0` | `100.0%` | `0` | `100.0%` |
| **Routing Only** | `$0.061114` | **75.88%** | `43.48%` | `105.1 ms` | `55.5 ms` | `270.3 ms` | `0` | `0` | `100.0%` | `0` | `100.0%` |
| **Full Optimized Gateway** | `$0.059179` | **76.64%** | `45.26%` | `86.5 ms` | `51.5 ms` | `231.4 ms` | `9` | `6` | `100.0%` | `32` | `100.0%` |

## Headline Summary (Full Gateway vs. All-Frontier Baseline)

- **End-to-end cost reduction:** `76.64%` (`$0.253335` → `$0.059179` per `50`-query run)
- **Token-matched cost reduction:** `45.26%` *(compares each served request against frontier pricing at the same token count)*
- **Average latency reduction:** `63.3%` (`235.7 ms` → `86.5 ms`)
- **Median (p50) latency reduction:** `78.3%` (`237.4 ms` → `51.5 ms`)
- **p95 latency reduction:** `18.6%` (`284.3 ms` → `231.4 ms` — tail reflects legitimate frontier queries)
- **Cache precision:** `100.0%` *(zero cross-topic false positives)*
- **Routing adequacy:** `100.0%` *(served tier ≥ expected min tier, or matching cached intent)*
- **Tier split (Full Gateway):** cheap=`28`, mid=`11`, frontier=`11`

> **Methodology note:** In `dry_run` mode, token counts and tier latencies are simulated deterministically/realistically and priced via `app/pricing.py`. Run `python -m eval.run_eval --live` with your API key in `.env` to benchmark real provider latency and token billing.
