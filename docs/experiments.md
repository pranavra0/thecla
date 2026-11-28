# Prose research

The first suite has 14 development briefs spanning original writing, naturalization, rewriting,
editing, style adaptation, and continuation. It includes short and long work across fiction,
public information, nonfiction, and workplace prose. Some briefs combine source grounding,
length limits, ordered headings, and other explicit constraints. The 12-case private holdout
covers the same six tasks with new topics, source material, and instructions. Development uses
one seed for screening. The holdout uses two different seeds for confirmation. The case counts
make this a small evaluation.

## Run a hypothesis

1. Write a proposal stating what should improve and why. Use the retained incumbent or a
   capable single-call chat model as the baseline. Keep model, serving configuration, budget,
   and sampling fixed when testing prompt or pipeline changes.
2. Implement a single change in a distinct candidate profile or Python pipeline component.
   Agents can replace the compiler, writer binding, continuation strategy, or assembler
   through the existing pipeline interface. Generation in this harness receives
   only the prompt. Evaluation reads the benchmark rubrics after generation.
3. Preregister the hypothesis, source snapshot, profiles, deployment description, and frozen
   suite. Generate once per run with a new output directory. Keep failed trials and retain the
   completed artifacts, including runs that disqualify a candidate.
4. Gather blinded votes, score the candidate, and use development diagnostics to propose the
   next hypothesis. The held-out evaluation is reserved for a candidate that passes
   development. Preserve and review changes to the incumbent and shared runtime alongside
   candidate changes.

The pilot compares an editorial system message with direct chat on the same Qwen3-8B instruct
checkpoint. Start the [local model server](model-setup.md#qwen3-8b-long-form-benchmark) with
thinking disabled and both the Qwen and Gemma aliases available. Warm the writer before timed
work when measuring warm inference.

```sh
export THECLA_QWEN_TOKENIZER="$PWD/benchmark-runs/models/qwen3-tokenizer.json"
run_dir=benchmark-runs/prose-v1-editorial-01
serving='llama.cpp b12816, Q4_K_M, one slot, 8192 context, thinking/cache off, warm writer'
uv run --locked python -m thecla.experiment prepare configs/research/qwen-pilot.toml \
  --serving "$serving" --out "$run_dir"
uv run --locked python -m thecla.experiment generate "$run_dir"
uv run --locked python -m thecla.experiment judge "$run_dir/pairs.jsonl" \
  configs/long-form/judge.toml --serving 'llama.cpp b12816, Gemma 3 4B IT Q4_K_M' \
  --out "$run_dir/model-votes.jsonl"
uv run --locked python -m thecla.experiment score "$run_dir" "$run_dir/model-votes.jsonl"
```

Specify `--pause-s` at preparation time to allow fixed pauses between trials on thermally
limited hardware. Pauses fall outside per-trial time. Use the same server version, context,
quantization, accelerator, cache policy, and comparable load when reproducing timings.
The harness hashes tokenizer files and stores provider checkpoint IDs and serving conditions.
The inference server controls the weights actually loaded and the degree of determinism.

An interrupted run keeps each completed trial in `generation/results.jsonl`. Use
`python -m thecla.experiment generate RUN --resume` with the frozen source and the same
serving setup. The harness checks the manifest and resumes at the first missing trial.
Completed failures stay in the record. Use a fresh directory for a new attempt or a full
replication. Missing, failed, and unreviewed pairs block promotion.

## Review and report

Give reviewers only `pairs.jsonl` and the prose rubric in
[pairwise.py](../thecla/pairwise.py). Each row contains a prompt, two drafts and criterion IDs.
The harness independently shuffles orientations and gives rows opaque IDs. For human review,
assign opposite orientations to different readers where possible. Readers evaluate prose
quality first, then score each draft independently against the criteria. A panel coordinator
collects one verdict per row. For example, for a pair with one adherence criterion:

```json
{"id":"<copy the pair ID>","winner":"left","reason":"The opening sets up the decision and the ending resolves it.","left":{"adherence-1":true},"right":{"adherence-1":false}}
```

Use `"tie"` for a close call. Human votes omit the inference field. Reviewers should record
source-sensitive passages or omissions in the reason where they drive the decision. Import
with `score RUN path/to/human-votes.jsonl --human-panel "Panel name and collection date"`.
Model judging makes two independent calls per matched pair and records reviewer configuration,
rubric, usage, and latency. Use a judge from a different model family where possible. Model
reviews are provisional evidence for development.

### Calibrate a model reviewer

The [calibration pairs](../benchmarks/research/judge-calibration-pairs.jsonl) include
mirrored orders, close factual errors, omissions, and weak prose with intact facts. Keep
the [answer key](../benchmarks/research/judge-calibration-key.jsonl) away from the reviewer.
Measure coverage, preference accuracy, false passes on planted errors, false failures
on correct passages, and mirrored-order disagreement before reviewing candidates.

```sh
uv run --locked python -m thecla.experiment judge \
  benchmarks/research/judge-calibration-pairs.jsonl configs/long-form/judge.toml \
  --evidence passages --serving 'llama.cpp b12816, Gemma 3 4B IT Q4_K_M' \
  --out benchmark-runs/calibration-evidence.jsonl
uv run --locked python benchmarks/research/score_calibration.py \
  benchmark-runs/calibration-evidence.jsonl
```

The evidence protocol records a short excerpt and explanation for each criterion on each
draft. Factual and fidelity judgments also cite the brief. Passage numbers resolve against
the cited document. With a schema-capable provider, `bounded-passages` constrains the
reviewer to the available passage numbers. The `quotes` option verifies literal excerpts
after whitespace normalization. A missing excerpt can support an omission.
Rejected reviews reduce coverage. Audit whether the cited passage actually supports the
verdict and retain disagreements for an independent reader. The prose rubric and score
thresholds for the frozen suite still govern promotion.

The score report shows prose preference, mirrored-order disagreement, deterministic pass rates,
semantic adherence, source fidelity, factual accuracy, first-text and total latency, usage, and
estimated API cost. Task, length, and genre slices expose uneven results. Factual criteria check
frozen reference facts and supplied notes. They cover the claims specified in each case's rubric.
The headline preference gives equal weight to each task. A tie counts as half a win. The interval
resamples cases within tasks and keeps all seeds and orderings for each case together. It is
descriptive on the small development set.

Promotion requires complete paired review, a gain of at least five percentage points in
task-balanced prose preference, and no drop in prose preference, adherence, fidelity, factual
accuracy, or deterministic pass rates in any task or length band. Latency can increase by up to
35% and cost by up to 25% in each task and length band. With unpriced inference, the gate uses
observed input plus output tokens as a usage budget and leaves dollars unmeasured. Treat that
budget as a resource count when comparing different models or hardware.

## Confirm and retain

The development suite, holdout fingerprint, seeds, and thresholds are recorded in
[prose-v1.toml](../benchmarks/research/prose-v1.toml). Keep the holdout pack and all holdout
outputs in a separate account or machine controlled by a benchmark steward. The initial pack
was provisioned outside the checkout at `~/.local/share/thecla/holdout/prose-v1.json`. Preserve
a private copy. A fresh checkout contains the commitment, and the steward supplies the file.
On a shared account, filesystem permissions cannot enforce separation from another process
running as that user.

The steward reviews the frozen source and protects suite, scorer, baseline, and reviewer
inputs from candidate edits. Use the same proposal and serving description that passed
development. `confirm` checks that the source, normalized profiles, suite, tokenizer
fingerprints, and trial pause match. The holdout reviews require a human panel and the lower confidence bound
must exceed 50% preference.

```sh
holdout_dir="$HOME/.local/share/thecla/holdout/editorial-01"
uv run --locked python -m thecla.experiment confirm configs/research/qwen-pilot.toml \
  --development "$run_dir" --holdout "$HOME/.local/share/thecla/holdout/prose-v1.json" \
  --serving "$serving" --out "$holdout_dir"
uv run --locked python -m thecla.experiment generate "$holdout_dir"
uv run --locked python -m thecla.experiment score "$holdout_dir" path/to/human-votes.jsonl \
  --human-panel 'Independent writing panel'
uv run --locked python -m thecla.experiment retain "$holdout_dir"
```

`retain` recomputes the score and writes an adoption record with the exact candidate
configuration, source fingerprint, and development and holdout evidence. Keep the source archive
and register the adopted profile as the baseline for subsequent experiments. Release the
decision or aggregate metrics to the coding agent. To rotate the private set, commit a new suite
TOML with its development dataset filename, fingerprints and seeds. Use `--suite path/to/suite.toml`
for preparation and confirmation.

## Audit detectors independently

Run the [detector audit](benchmarking.md#independent-detector-audit) on
`RUN/generation/results.jsonl`. Audit inputs include generated documents with recorded model
provenance and known human controls with source citations. A mixed-authorship control can
record both contributions in its source description. Reports show its flag rate. False
positive and false negative rates apply to the verified human and AI cohorts. Detector outputs
play no role in the prose score or promotion decision. Historical excerpts are a small control
sample with topic and era differences.
