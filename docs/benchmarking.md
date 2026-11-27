# Benchmark Thecla

Start the model server from the [quick start](../README.md). Run the same briefs in each profile with matched seeds and a fixed shuffled execution order:

```sh
uv run python -m thecla.benchmark run benchmarks/writing.json \
  configs/raw.toml configs/single.toml configs/rolling.toml configs/few-shot.toml \
  --seeds 41 42 --out benchmark-runs/experiment
```

## What the run produces

| File | Contents |
| --- | --- |
| `manifest.json` | Resolved settings |
| `results.jsonl` | Labeled documents and metrics |
| `review.jsonl` | Drafts in randomized order for review |
| `summary.json` | Aggregate measurements |

The built-in adherence checks are case-sensitive substring and word-count checks. Use the review export to rate writing quality and adherence independently. For quality, score coherence, prose and structure from 1 (largely unusable) to 5 (consistently effective). For adherence, use 1 (largely ignored) to 5 (all material constraints satisfied), including factual grounding where relevant.

## Cost estimates

Cost estimates require `input_usd_per_million` and `output_usd_per_million` on the provider plus usage data from every call. Prompt tokens include the context resubmitted on rolling calls. Rates are configured list prices and the estimate excludes cache discounts, detector fees, and local hardware or electricity. Unmeasured values appear as `null`.

## Import review scores and detector decisions

Use the document ID to match each JSONL row to its draft.

```json
{"id":"trial-0000","quality":4,"adherence":3}
```

```json
{"id":"trial-0000","detector":"example-detector","version":"version-used","flagged":true}
```

```sh
uv run python -m thecla.benchmark report benchmark-runs/experiment/results.jsonl \
  --reviews reviews.jsonl --predictions predictions.jsonl
```

The detector audit uses provenance from the results file and reports test coverage and false-positive or false-negative rates by detector version, domain, and group. Use a consistent rule for mapping detector labels to `flagged`, including any mixed label, and record the rule and minimum document length with the run. The CLI accepts decisions from any detector through this import and makes no detector network requests.

## Add control samples

A dataset can include `controls` alongside `cases`. Each control has `id`, `case_id`, `group`, `authorship` (`human` or `ai`), `source`, and `text`. Use this for verified human control samples and attributable HALO outputs on the same briefs. Include optional `metrics` in the same format as a generated result when the baseline's measurements are available. Keep controls comparable in domain and length. The audit uses recorded authorship as ground truth and runs independently of generation.

See [research and experiment notes](../RESEARCH.md) for the design rationale and local measurements.
