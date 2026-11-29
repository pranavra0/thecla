# Thecla implementation audit

**Scope.** Audit of the original baseline at commit `905981f`, with emphasis on `thecla/halo.py`, `thecla/providers.py`, `thecla/server.py`, `scripts/serve-vllm.sh`, the React client, tests, README, and the cited HALO paper including its appendices. The baseline findings here come from static inspection. Live results are recorded separately. Findings labeled **Verified** follow directly from code, tests, or paper text. **Hypothesis** marks a risk that needs measured confirmation.

## Summary

Thecla implements the central HALO mechanism: a frontier model requests base-model continuations, then submits a draft containing source pointers, which the backend resolves and tokenizes for a copy-rate report. It has useful strict input validation, bounded sample calls, provider protocols, explicit source labels, and Unicode-safe byte-span accounting. The GGUF Qwen3-8B-Base path is a deliberate local-compute configuration.

The audited baseline implements the generation loop. It predates the benchmark harness, fixed corpus, baseline suite, detector scorer, and quality evaluation added in this work. The orchestration prompt and several safeguards also differ materially from the paper. Therefore no paper-level claims about quality, detector evasion, or benchmark scores can be inferred from the current app.

## Findings

| ID | Severity | Status | Finding |
| --- | --- | --- | --- |
| A1 | High | Verified | No empirical evaluation or reproducibility harness exists. |
| A2 | High | Verified | Frontier prompt reconstruction sends the entire current sample pool on every decision, with no frontier context-budget check. |
| A3 | Medium | Verified | Token “copy rate” is span-overlap attribution, not a complete provenance or watermark-signal metric. |
| A4 | Medium | Verified | Sampling defaults/budget semantics differ from Appendix B and are partly hard-coded. |
| A5 | Medium | Verified | The app presents one constrained, compact HALO variant and it does not implement paper benchmark task prompts, tool workflow, or long-form evaluation. |
| A6 | Low | Verified | Sampling interface labels a token limit while prompt instructions describe word counts. |
| A7 | Low | Hypothesis | Fixed vLLM memory/context settings may fail or throttle on hardware unlike the assumed deployment. No compatibility matrix or runtime telemetry is provided. |

### A1 — No empirical evaluation or reproducibility harness

**Evidence.** Repository files include application code and unit tests (`tests/test_halo.py`, `tests/test_providers.py`, `tests/test_server.py`), but no evaluation corpus, experiment configuration, JSONL result schema, resumable runner, paired comparison, generated report, or baseline implementations. The README explicitly says the app “implements HALO generation, not the paper's benchmark harness or detector and watermark experiments.” Existing tests exercise pointer resolution, provider protocol behavior, server streaming/auth, and edge cases. Those checks establish software behavior.

**Impact.** Thecla's quality, grounding, instruction adherence, speed, sample utilization, and resource consumption relative to frontier-only/base-only/paper-style variants are unknown. Paper metrics cannot be attributed to this application or its Qwen3-8B quantized model.

**Proposed resolution.** Preserve a versioned baseline before changing the architecture. Add an independent evaluation runner with fixed briefs and provider/config metadata, seeded settings where supported, resumable structured results, paired baseline comparisons, resource/call/token accounting, and Markdown summaries. Begin with a small local corpus and deterministic checks. Treat model-judged quality as a separately labeled, blinded measure. Keep detector research separate from product generation and do not claim detector performance without separately authorized and documented evaluation.

### A2 — Prompt grows with every sample and has no context-capacity check

**Evidence.** `_control_prompt` in `thecla/halo.py` serializes the full brief and context and `_render_sources` serializes every sampled continuation into every frontier request. Only observations are truncated to the last 16 entries. `RunRequest` permits a 10,000-character brief and 30,000-character context. Sampling permits up to 30 calls, each with up to 8 outputs of up to 400 tokens. No tokenizer-based frontier prompt-size estimate or provider context limit is checked before `decide`. The Codex provider starts a new ephemeral thread for each decision, so it also does not carry conversation state. Provider-side prompt caching can still apply to repeated prefixes.

**Impact.** Later requests can become much larger than early ones, potentially exceeding a frontier provider's context limit, increasing latency/cost, and repeatedly transmitting rejected or unused source text. The precise failure point depends on selected provider/model, so this is a verified unbounded-growth design risk, not a claim that a particular normal request fails.

**Proposed resolution.** Track actual prompt tokens where tokenizer support is available, enforce configurable provider context budgets with output reserve, and retrieve only relevant source spans plus compact run state. Retain a complete deterministic source registry for pointer validation while separating it from the text sent on each decision. Record prompt-token counts, decisions, and truncation/retrieval choices in the evaluation trace. Measure persistent frontier sessions against explicit reconstruction before selecting a session strategy.

### A3 — Reported token fraction is useful but narrower than provenance

**Evidence.** `_copy_counts` tokenizes the final assembled text with `o200k_base` and counts a token as copied if any of its UTF-8 bytes overlap a base or user segment. The UI exposes this as “Copy rate” (`frontend/src/App.tsx`), and the backend returns only aggregate copied/total token counts plus output segments. It does not report base versus user fractions, frontier fraction, exact copied bytes, boundary-straddling counts, span statistics, selected/unused/rejected sample counts, requested-versus-achieved rate, or tokenizer identity in the result event. User text is classified as `user`, not as verified human-authored content, which is appropriate.

**Paper comparison.** Appendix B says the paper counts with `o200k_base` because the orchestrator tokenizer is unavailable and treats tokens straddling an agent/copy boundary as not watermarked due to corrupted context. The implementation's any-byte-overlap rule is a clear, deterministic span-attribution convention, but it must not be presented as the paper's watermark-signal fraction. A token crossing a copied/frontier boundary is marked copied here even though the paper's watermark analysis excludes corrupted-context tokens from effective watermark positions. In addition, copied user text and copied base-model text are combined in the app's headline rate.

**Impact.** The current metric is adequate as an approximate copy-span target, but cannot substantiate claims about authorship, source-specific contribution, watermark detection, or detector robustness. UI label “Copy rate” should be read strictly as the backend's overlap-based `o200k_base` measure.

**Proposed resolution.** Keep this paper-compatible aggregate for continuity, document its exact boundary convention, and return source-specific token/byte attribution and boundary-crossing counts. Report user-origin material as user-provided provenance, never as verified human writing. Include tokenizer/version and actual/requested rate in machine-readable output. Add Unicode, adjacent spans, repeated/overlapping references, whitespace, and boundary cases to deterministic tests.

### A4 — Sampling control is bounded, but not paper Appendix B defaults

**Evidence.** `RunRequest.sample_budget` caps calls from 1 to 30. Each call allows `n` 1–8 and temperature 1.0–2.0. Omitted values become `n=4`, temperature `1.05`, and `max_tokens=150`. vLLM fixes `top_p=0.95`. The loop limits calls per normalized prefix to two, requires a candidate after two calls once samples exist, and stops after repeated stalled decisions. The actual collected source count can be much higher than the call budget because `n` is per call. Samples are stripped only for blank/duplicate detection. The original continuation is retained for copying.

Appendix B specifies 30 sampling **calls**, agent-selected 1–8 samples (table default 1), temperature default 1.1, max sample length default 150 **words** and up to 400, and top-p .95. Its accompanying text notes actual practice mostly used n=4 and T=1.05, with 150–400 output lengths. The paper also allowed up to 125 turns and unlimited copy-rate checks. Thecla's call budget ceiling and typical n/T/top-p align with observed practice, but its max length is an API token count (up to 400), it uses 150 tokens by default, and its decision/check cadence and total frontier turns are deliberately much more restrictive.

**Impact.** The smaller constrained loop is a reasonable compute/product choice, but the application cannot reproduce the paper's orchestration trajectory or generation budget. Sample call count alone also understates base-model output volume and inference cost.

**Proposed resolution.** Keep lightweight limits as defaults. Make a paper-compatible profile explicit and versioned (including the selected default interpretation, output token/word conversion, per-call n, check cadence, and turn cap) rather than silently changing current behavior. Log calls, candidates, generated tokens, effective settings, and sample usage. Resolve the Appendix B discrepancy explicitly in configuration notes: the table lists defaults n=1/T=1.1 while its prose reports observed practice n=4/T=1.05.

### A5 — Current task and architecture are narrower than evaluated HALO

**Evidence.** The frontier receives one generic orchestration prompt plus a user's brief/context, and may choose among sample/check/submit actions. Samples are raw text continuations from a plain text-completions endpoint. There is no structured outline, persistent document state, claims/evidence ledger, semantic planner, retrieval index, or revision history. The app allows copying brief and optional context for all requests. The paper used benchmark-specific pools (base samples for Mythos, base samples plus prompt for IFEval and HealthBench, and all sources for FACTS). It also used task-specific system prompts, including specialized instructions for creative, factual, and health tasks.

**Impact.** This is not a correctness bug: a general-purpose writing app has a broader interaction and different compute target. It does mean paper task performance and fidelity do not follow from a shared pointer mechanism alone. Generic orchestration can under-serve constraints and long documents, particularly where factual grounding or multi-section coherence matters.

**Proposed resolution.** Add experimental task profiles with task-specific instructions and copy-pool controls, leaving the current generic flow as a baseline. Evaluate structured planning/state only as a paired strategy against the baseline under matched generation budgets. Introduce document state when measured quality or context savings justify it. Quality claims require empirical checks.

### A6 — “Words” in prompt, tokens in API

**Evidence.** The orchestration instructions refer to “about 280 tokens for 200 words,” say to allow enough tokens for a complete passage, and request samples up to 400 in `_Decision.max_tokens`. `VllmProvider.sample` passes that value as the OpenAI-compatible `max_tokens` parameter. Appendix B describes sample length defaults and maxima in words, while the app uses tokens.

**Impact.** The frontier can confuse a word target with an API token cap, particularly across languages and genres. This is a reproducibility/fidelity mismatch rather than a provider bug.

**Proposed resolution.** Name controls consistently as output tokens in the app, explain that the paper reports word-oriented settings, and use a measured tokenizer-based conversion only when reproducing word targets. Treat EOS and provider truncation metadata as explicit if available.

### A7 — Fixed vLLM deployment profile needs hardware validation

**Evidence.** `scripts/serve-vllm.sh` launches a pinned Q4_K_M GGUF with half precision, eager execution, max model length 2048, max sequences 8, max batched tokens 256, GPU utilization 0.84, and a fixed 402,653,184-byte KV cache. The README pins vLLM 0.32.0 and GGUF plugin 0.0.5, and describes a CUDA 13.0 install. There is no hardware detection, startup benchmark, peak-memory capture, or alternative documented profile in this script.

**Impact.** These settings make the intended local footprint concrete, but portability/performance across VRAM sizes and vLLM/GGUF combinations is unverified. Failure on a machine outside the tested configuration is plausible but not established by static inspection.

**Proposed resolution.** Preserve this known compact GGUF configuration as the supported baseline. Add configurable settings and a documented startup diagnostics path for VRAM, model/context fit, throughput, and peak memory before recommending alternatives. Record environment and exact checkpoint/tokenizer revisions with experiments.

## Lifecycle and architectural trace

1. **Request.** The React form posts brief, optional context, copy target, sampling-call budget, and optional Codex model selection to `/api/run`. `RunRequest` constrains text lengths and scalar ranges. `server.py` validates selected Codex models and same-origin browser writes.
2. **Frontier decision.** `halo.run` starts a fresh in-memory run and calls `FrontierProvider.decide` with a newly reconstructed prompt and strict JSON schema. Codex provider starts an ephemeral thread per decision. The OpenAI-compatible provider sends one chat-completion request.
3. **Base sampling.** On a `sample` action, the loop validates parameters and prefix repetition limits, streams a sampling event, then calls vLLM completions. The provider checks response choice count/indexes and preserves choice ordering. Unique non-empty continuations become in-memory sample sources with stable integer IDs.
4. **Assembly.** The frontier emits literal prose and `<copy gen=...>` / `<copy user=...>` pointers. `_materialize` rejects malformed markers, unknown IDs, empty/out-of-range spans, and empty outputs. Valid spans use Python Unicode code-point indices and end-exclusive slices. It produces typed `frontier`, `base`, and `user` segments.
5. **Validation and reporting.** The loop rejects one class of duplicated title-case words at joins, computes `o200k_base` token overlap, optionally streams a check result, and allows a one-time reviewed shortfall before final submission. Final event contains text, aggregate copy counts, sample-call count, and source segments. The frontend renders the text and metrics and can display sample trace.

This is deterministic assembly around a stochastic frontier/sample process. The test suite validates important mechanics, but static tests do not prove generation quality, context fit, exact claimed model behavior, or detector outcomes.

## Paper fidelity matrix

| Paper method/detail | Thecla implementation | Assessment |
| --- | --- | --- |
| Strong orchestrator with task-specific system prompts under Opus 5 and the Agent SDK | Codex app-server or configurable OpenAI-compatible provider with one generic prompt plus user brief/context | Necessary provider flexibility. The generic prompt differs from the paper. |
| Base-model continuation tool with prompt, n, temperature, max length | vLLM `/completions` with a per-decision prefix, n, temperature, and token cap. Fixed top-p .95. | Core method retained. Qwen3-8B-Base Q4_K_M is intentional local-compute substitution for OLMo-2-32B BF16. |
| 30 calls per example with n 1–8. Typical n=4, T=1.05, top-p=.95. | Up to 30 calls with n 1–8, default 4, T default 1.05, and top-p=.95. | Matches observed typical settings and call ceiling. Uses stricter cadence and a smaller turn limit. |
| Appendix B max sample length default 150 words, up to 400 words | Legacy default 150 tokens, max 400 tokens | A paper-calibrated profile needs an explicit conversion to API tokens. |
| Pointer spans stored and later spliced | In-memory IDs and deterministic Python-code-point spans validated before assembly | Faithful mechanism with stricter runtime validation and no disk-backed tool filesystem. |
| Check copy rate and submit | Deterministic local check, limited frontier decision loop | Preserved function with a smaller turn budget. |
| Copy target 0.60/0.75/0.90 with task-specific source pools | User chooses continuous 0–1 target with both brief and context always available as user sources | Flexible app behavior, not paper task parity. At zero, direct frontier-only output is supported. |
| Copy fraction computed with o200k_base. Boundary tokens have a watermark-context caveat. | Same tokenizer family. Counts any token with copied-byte overlap | Similar aggregate convention, but no effective watermark positions or detector experiments. Boundary interpretation differs for watermark analysis. |
| Four benchmark subsets, 100 examples each, quality and Pangram metrics, baselines and uncertainty intervals | No benchmark runner or baseline results | Not reproduced. |
| Paper OLMo2-32B BF16, 4096 context, 2xA6000. Appendix A studies Qwen3-8B base | Qwen3-8B-Base GGUF Q4_K_M and tokenizer, vLLM serving max length 2048 | Deliberate constrained configuration. Appendix A's Qwen detection observation does not establish performance of this quantized deployment or task quality. |
| Appendix F prompt boxes and benchmark user-turn formats | No benchmark-specific prompt presets. Uses generic brief/context input. | Appendix F prompt presets remain a replication gap. |

## Evidence limits and follow-up

- The baseline findings rely on code, test inspection, and the paper. The live evaluation measures the local deployment with synthetic and public briefs.
- Static inspection establishes the named bounds and behaviors, not the latency, memory use, quality impact, provider context threshold, or rate of invalid frontier output.
- The paper is a research attack/evasion study. This audit describes implementation fidelity and provenance accounting. Detector results require a separate benchmark.


## Implemented changes

[Live experiments and limitations](EXPERIMENTS.md).

- `registry` retains a run-local store of exact source text, stable sentence and paragraph spans, and the last validated draft. It prioritizes sources selected by that draft and up to twelve recent sample candidates, subject to an estimated input-token budget. Legacy code-point offsets remain valid when their source is in the run's copy pool.
- The writing brief is excluded by default in `registry`. A live regression demonstrated that allowing the frontier to copy instructions can make it hit the numerical target with irrelevant text. A budget-exhausted run can return a draft with an explicitly measured shortfall when no useful passages are available.
- `paper` preserves the offset workflow and uses Appendix B sampling defaults of one continuation and temperature 1.1. It approximates the reported 150/400-word sample lengths with 200/540-token defaults and ceilings. The harness excludes the narrative brief from the creative copy pool. Shared budget limits, task-neutral prompts, the smaller quantized model, and the local JSON decision protocol remain implementation differences.
- `legacy` retains the baseline prompt and offset policy for paired evaluation. Shared input-budget checks and instrumentation apply to the experimental runner.
- The result retains the aggregate copy rate and adds token shares weighted by byte overlap, exact byte coverage, boundary-straddling tokens, span statistics, and sample utilization. The API distinguishes estimated prompt tokens from provider-reported usage available in an evaluation run.
- The benchmark harness, IFEval adapter, and blinded review tool are separate from production. The detector scorer evaluates recorded scores and has no network path. [Evaluation guide](EVALUATION.md) · [Detector study design](DETECTORS.md).


## November 29 follow-up

The project now records complete public-benchmark generation traces and explicit frontier fallback reasons. Expanded budgets exposed a logic stall in the default registry. The fix completed two matched reruns that previously failed, with an honest zero local contribution. Optional planned, staged, and selective workflows test document structure, source conditioning, passage selection, and exact revision edits. [Generation evidence](EXPERIMENTS.md#november-29-generation-experiments).

The paper comparison now allows 125 decisions and omits the two-call draft pause. It keeps the paper's offset pointers, gives different instructions for creative, grounded, and strict-format tasks, and bounds the visible sample pool. It uses the 8 GB deployment's Qwen3-8B-Base GGUF and 2,048-token context. The paper used OLMo-2-32B at BF16 on two A6000 GPUs, a 4,096-token context, and a different frontier model and harness. [Paper setup](https://arxiv.org/html/2609.31876v1#A2).
