# Generation quality evaluation

The versioned [task corpus](../evaluation/tasks.jsonl) contains 12 original briefs spanning creative, expository, technical, argumentative, correspondence, source-grounded, editing, and strict-format writing. It covers short and long documents. Literal checks measure observable constraints such as headings, counts, required terms, and forbidden phrases. Repeated trigram share and mean word length are descriptive measures. They provide no direct measure of coherence, readability, or factual accuracy.

## Run a paired experiment

Start the local base model using the usual vLLM command. The runner calls the configured providers directly and can run independently of the frontend and API server.

```bash
THECLA_FRONTIER_MODEL=gpt-6-luna THECLA_CODEX_EFFORT=low \
  uv run python -m evaluation.run \
  --strategies frontier,base,legacy,paper,registry \
  --task creative-01 --task grounded-02 --task correspondence-01 \
  --seed 41271 --sample-budget 2 --base-token-budget 420 \
  --frontier-token-budget 4096 --gpu-memory --timeout 120 \
  --provider-revision qwen3-8b-base-q4_k_m-vllm-0.32.0-codex-0.172.0
```

Omit the task selectors to use the full corpus. Each strategy sees the same brief and source. The frontier-only baseline asks for a direct draft. The base-only baseline uses a two-example continuation prompt, takes one sample of at most 400 tokens, and stops the exported draft at the next example marker if one appears. HALO profiles share the sampling and generation ceilings, but may use different numbers of calls. `--copy-target` overrides corpus targets for all HALO profiles. The `paper` profile uses the Appendix B sample defaults with a word-to-token approximation and excludes the brief from the creative copy pool. The original offset loop is available as `legacy` and can be checked at commit `905981f`. [Paper settings and deviations](AUDIT.md#paper-fidelity-matrix).

Results append to `evaluation/results.jsonl`. The runner reuses completed records for matching task content, strategy, budgets, serving labels, and implementation fingerprint. It retains failures and retries them on a later invocation. `evaluation/report.md` summarizes the current selection. Choose a distinct output file for independent repetitions. The local sample seed controls vLLM where supported. Codex sampling remains stochastic, and GPU kernels, caching, runtime or model version changes can affect outcomes. Label any provider changes beyond the model name with `--provider-revision`.

The report identifies missing or failed comparisons and gives deltas on task-matched successes. Latency includes frontier and base calls. Provider-reported usage includes Codex's harness overhead where returned. GPU peaks are sampled every 0.5 seconds with `nvidia-smi`. They include resident model weights, the reserved KV cache, and other processes on the observed devices. Treat peak measurements as sampled lower bounds and compare them on the same hardware and serving configuration.

## Blinded review

```bash
uv run python -m evaluation.review evaluation/results.jsonl \
  --reference registry --pairs /tmp/thecla-pairs.jsonl --key /tmp/thecla-pair-key.json
```

Give independent reviewers the pairs file, keeping the key separate until scores are recorded. With public or synthetic input, add `--judge-output /tmp/thecla-ratings.jsonl` and pin the reviewer through `THECLA_FRONTIER_MODEL` to run the configured model on the pairs. Its rubric covers instruction following, accuracy and grounding, coherence and consistency, clarity, and overall quality. Pair order and labels are shuffled reproducibly. The ratings are sensitive to evaluator bias, author-model familiarity, and answer position. Use human review to resolve disagreements and record examples. Keep private user material local.

The corpus borrows task types from Mythos, FACTS Grounding, and IFEval. The passed-check counts only apply to this corpus. They cannot be compared directly to scores on those released benchmarks. HealthBench and clinical judgment are outside the current corpus.

## IFEval subset

Use a pinned checkout of the public IFEval release to select a reproducible subset and retain its original prompts and instruction metadata. The runner stores generation results. The official evaluator computes strict and loose IFEval scores in a separate environment. An export requires one completed run per selected task and strategy so failed or ambiguous rows cannot silently change the denominator. [IFEval data and license](https://huggingface.co/datasets/google/IFEval) · [Official evaluator](https://github.com/google-research/google-research/blob/master/instruction_following_eval/README.md).

```bash
uv run python -m evaluation.ifeval prepare /path/to/input_data.jsonl /tmp/ifeval-tasks.jsonl --limit 10
THECLA_FRONTIER_MODEL=gpt-6-luna THECLA_CODEX_EFFORT=low \
  uv run python -m evaluation.run --tasks /tmp/ifeval-tasks.jsonl \
  --strategies frontier,legacy,registry --output /tmp/ifeval-results.jsonl \
  --report /tmp/ifeval-run-report.md
uv run python -m evaluation.ifeval export /tmp/ifeval-tasks.jsonl /tmp/ifeval-results.jsonl \
  registry /tmp/ifeval-registry
```

From the pinned upstream checkout and its own environment, run the official module with `--input_data=/tmp/ifeval-registry/input_data.jsonl`, `--input_response_data=/tmp/ifeval-registry/responses.jsonl`, and `--output_dir=/tmp/ifeval-registry`. Rows from this subset show zero built-in checks because their constraints are scored by the upstream evaluator.
