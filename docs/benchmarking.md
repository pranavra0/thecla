# Benchmark Thecla

The [prose research harness](experiments.md) uses the same trial runner with frozen development and holdout sets, blinded pairwise review, and task-level regression gates. The commands below reproduce the historical long-form benchmark and run independent detector audits on compatible results.

The [long-form suite](../benchmarks/long-form.json) asks for complete 1,200–1,600-word pieces across fiction, science explanation, reported features, and policy memos. The briefs are shared across five profiles. Raw, template, intelligent compilation, and rolling use the same base checkpoint. The instruction baseline uses the corresponding post-trained checkpoint in chat mode.

Start the [matched model server](model-setup.md#qwen3-8b-long-form-benchmark) and run the suite from the project root.

```sh
uv run --locked python -m thecla.benchmark run benchmarks/long-form.json \
  configs/long-form/{raw,template,intelligent,rolling,instruct}.toml \
  --controls benchmarks/controls/historical.json \
  --seeds 41 --out benchmark-runs/matched
```

The benchmark executes case/profile/seed combinations serially in a fixed shuffled order. Use additional seeds to replicate the comparison. Each profile has a 3,000-token draft cap, the same temperature and top-p, and the same starting seed. The compiler has a separate inference budget. When a writer tokenizer is configured, the opening is charged against the draft cap. Rolling uses four requests at most and consumes the budget only as calls are made. Preserve early stops and failures in the comparison.

| File | Contents |
| --- | --- |
| `manifest.json` | Dataset, profiles and seeds |
| `results.jsonl` | Draft text, AI or human provenance, checks, end-to-end and per-stage metrics |
| `review.jsonl` | Shuffled review inputs with opaque IDs, drafts, briefs and criteria |
| `summary.json` | Aggregate generation measurements before importing reviews or predictions |

## Writing quality, adherence and factual accuracy

Deterministic checks cover requested length, literal inclusions and exclusions, exact phrase counts, and the order and uniqueness of requested heading lines. Semantic criteria cover requirements such as story resolution, the scientific explanation, and source grounding. Keep those scores separate from prose quality and the deterministic pass rate.

Send the blind export to reviewers. Score writing quality from 1 (unusable or fragmentary) to 5 (finished, coherent, and effective) and judge criteria individually using evidence from the draft. For comparisons across reviewers, preregister criteria and preserve reviewer coverage. Factual scores measure accuracy against the supplied notes and reference facts, including unsupported additions where the case forbids them. Fiction has no factual score.

The optional model judge produces the same review input to `report`. Its results cite numbered draft passages, which the benchmark resolves to the original text. It validates criterion IDs and passage references and prints errors for rejected reviews. Record model and revision, and check a sample against independent readers.

```sh
uv run --locked python -m thecla.benchmark judge benchmark-runs/matched/review.jsonl \
  configs/long-form/judge.toml --out benchmark-runs/matched/reviews.jsonl
```

Manual review rows can use `{"id":"trial-0000","quality":4,"adherence":3}` or fractions such as `"adherence_fraction":0.75` and `"factual_fraction":1.0`. Historical controls are included only in the detector audit. Each names its author, source and excerpt.

## Latency, usage and cost

The run records wall-clock latency, time to first visible text, provider time to first text per call, requested output ceilings, usage returned by each provider, and per-stage duration. Generation time covers the first writer call and any rolling calls. Total time includes compilation, assembly and evaluation. Independent judging has its own timings in the reviews file.

Set both token prices on a provider to estimate API spend for its calls. Rolling prompt tokens include the resubmitted draft. Totals are null when any call lacks usage or prices. API estimates exclude cache discounts, detector fees, and local hardware and electricity. For local cost studies, the result timestamps can be joined with power samples and a stated electricity price.

## Independent detector audit

The audit uses recorded authorship as ground truth and runs on completed documents after generation. Review and detection take document text without its transport-level disclosure label. Use the historical samples as a small control set for this suite. A broader audit needs contemporary, length- and topic-matched human controls and multiple detectors.

The Open Pangram audit uses the pinned `pangram/editlens_roberta-large` checkpoint on CPU with PyTorch and Transformers from the separate vLLM environment. Sign in to Hugging Face, accept the checkpoint's access terms, and run `uv run hf auth login`. The weights are licensed CC BY-NC-SA 4.0. [Open Pangram release](https://www.pangram.com/blog/introducing-open-pangram), [checkpoint](https://huggingface.co/pangram/editlens_roberta-large)

EditLens assigns scores to text windows. The audit covers the whole draft in nonoverlapping windows of at most 512 tokens, including the tokens for framing each window. It averages the normalized expected bucket scores, weighted by content-token count. This benchmark uses a fixed 0.5 cutoff and a 50-word minimum. The prediction export records the checkpoint revision and document protocol version and binds each classification to a SHA-256 hash of the draft text. [EditLens inference](https://github.com/pangramlabs/EditLens)

```sh
.venv-vllm/bin/python benchmarks/detect_pangram.py \
  benchmark-runs/matched/results.jsonl benchmark-runs/matched/open-pangram
uv run --locked python -m thecla.benchmark report benchmark-runs/matched/results.jsonl \
  --reviews benchmark-runs/matched/reviews.jsonl \
  --predictions benchmark-runs/matched/open-pangram/predictions.jsonl \
  --detectors benchmark-runs/matched/open-pangram/protocols.jsonl
```

A custom detector produces `{"id":"trial-0000","detector":"example","version":"version-used","flagged":true}`. Use null for an abstention. A protocol row records the detector, version, rule for ambiguous and mixed labels, and minimum document length. The report gives tested and eligible counts and error rates for human and AI cohorts and the flag rate for mixed-authorship cohorts by domain and profile. The detector has no connection to the generation pipeline.

The [original short suite](../benchmarks/writing.json) and earlier profiles remain available for compatibility checks. See the [research notes](../RESEARCH.md) for run results and limitations.
