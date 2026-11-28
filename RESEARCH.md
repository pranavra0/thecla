# Research and design

- HALO uses a frontier orchestrator to construct partial documents, sample several native continuations from a base checkpoint, and assemble them with copy references. In the reported experiments, OLMo-2-32B generally performed better than the smaller alternatives. Prompt forms varied by task. The agent usually started a document in the target format, and few-shot examples appeared in fewer than 5% of the prompts inspected. The direct base-model baseline scored much lower on several task rubrics. The reported cost increase of up to 30× covers the orchestrator relative to its agent baseline at API list prices. Base-model inference was additional. [HALO paper, §§2–4 and appendices](https://arxiv.org/html/2609.31876v1)
- Gwern treats the desired continuation as a consequence of the text immediately before it. His examples use recognizable document forms, retry with examples when the initial pattern is ambiguous, and inspect outputs to find where the pattern breaks. The default compiler uses a short assignment and a manuscript boundary. The configurable example and opening let an experiment supply stronger form or voice cues. [Effective Prompt Programming](https://gwern.net/gpt-3#effective-prompt-programming)
- Gwern's simulation proposal uses an in-context character or persona to judge continuations. It also points out framing effects, context limits, and the cost of ranking alternatives. His later writing notes describe explicit style guides, concrete examples, and feedback experiments. These suggest testing authored prompt context before adding a model-driven planner or candidate-selection loop. [Sampling Within LLM Simulations](https://gwern.net/idea#sampling-within-llm-simulations), [Towards Better LLM Creative Writing](https://gwern.net/blog/2025/better-llm-writing)
- HIP finds that base and instruction-tuned variants can receive very different classifier labels for generated continuations. The authors connect this to post-training and local context and propose iterative paraphrasing. HALO's evaluation found important task-specific quality losses for paraphrasing. These results motivate preserving generator provenance and auditing by model, domain and detector version. Thecla starts with direct generation from the brief. [HIP paper, §§2–5](https://arxiv.org/html/2605.19516v1), [HALO paper, §4](https://arxiv.org/html/2609.31876v1#S4)
- Pangram's technical report describes a supervised classifier, matched synthetic counterparts to reduce topic and style confounds, and hard-negative mining to lower false positives on held-out sets. Its 2024 evaluations cover a different classifier generation than HALO's Pangram 4 results. For this app, use independently labeled human and AI samples with comparable lengths and topics. Keep detector version, coverage, false positives, and false negatives explicit. [Pangram technical report, §§3–4](https://arxiv.org/html/2402.14873v3), [Pangram 4 model card](https://www.pangram.com/research/model-card/pangram-4)
- Open Pangram releases EditLens checkpoints for noncommercial research. Thecla's offline audit uses the 355M-parameter RoBERTa-large release and derives a score from its predicted edit buckets. This checkpoint and the benchmark's document aggregation rule differ from the Pangram 4 evaluation in HALO. [Open Pangram](https://www.pangram.com/blog/introducing-open-pangram), [EditLens paper](https://arxiv.org/abs/2510.03154), [pinned checkpoint](https://huggingface.co/pangram/editlens_roberta-large/tree/f93e1ace74528cfb48f337ab2fe946fb71a728cb)

## Architecture and testable trade-offs

The template baseline and the optional instruction compiler share the native completion writer. The compiler supplies document form, constraints, a short outline, and an opening in the target form. The prefix also retains the original brief so the writer can see source notes and constraints directly. Streaming includes the short opening in the final AI-labeled draft and charges it to the draft budget when a writer tokenizer is configured.

Single pass keeps the whole draft in one decode. Rolling resubmits the compiled prefix and recent text when a call reaches its output limit. Independent provider settings allow a different checkpoint or context window for continuation. Tokenizer budgeting bounds the prompt and decode together while preserving the brief. These changes make the variants comparable in the existing typed pipeline. The model-based evaluator can score a brief or a list of criteria with evidence. The benchmark runs its judge separately and passes it shuffled, unlabeled drafts.

The experiment isolates document-context compilation from HALO's candidate sampling and copy-reference assembly. A direct comparison with HALO would need common briefs, checkpoint and output conditions, and shared graders. HALO's base-model comparison includes Qwen3-8B and OLMo 2 32B in the same agent framework and favors the larger OLMo checkpoint on the two sampled tasks. Checkpoint choice and orchestration both vary across HALO and Thecla. [HALO, §§4.2–4.4 and Table 5](https://arxiv.org/html/2609.31876v1#S4)

## Historical 0.5B smoke experiment

I ran all four bundled briefs with seed 41, a 1,200-token draft budget, and the Qwen2.5-0.5B base checkpoint quantized to Q4_K_M. The server was llama.cpp b12816 on a Ryzen 7 6800H CPU, with six inference threads, an 8,192-token context, and one slot. The few-shot profile ran in a second batch on the same setup. Wall times are descriptive for this machine and its cache state. [Pinned GGUF](https://huggingface.co/tinyopsec/Qwen2.5-0.5B-GGUF/blob/90fa7cf635e8c7d17456ccb2a5399620af2edda4/model-Q4_K_M.gguf), [llama.cpp b12816](https://github.com/ggml-org/llama.cpp/releases/tag/b12816)

| Profile | Mean calls | Mean input tokens | Mean output tokens | Mean generation time | All adherence checks passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 1.0 | 64.5 | 1,022.3 | 19.5 s | 0/4 |
| Single | 1.0 | 72.5 | 751.3 | 15.6 s | 0/4 |
| Rolling | 2.5 | 961.3 | 959.3 | 20.6 s | 0/4 |
| Few-shot | 1.0 | 285.5 | 656.3 | 13.1 s | 0/4 |

The short examples made several drafts begin directly in the desired form. The explainer, for example, now attempted an explanation, but gave an incorrect account of heat transfer. Other outputs repeated sentences, invented reporting details, or drifted from the requested format. Rolling used about 13× the input tokens of the same compiled prompt in one call. Its longer generations account for some of the wall-time difference. These measurements characterize a functioning 0.5B smoke test. The model’s limitations make this run unsuitable for choosing a writing architecture.

The experiment used automatic adherence checks and an informal inspection of the drafts. It did not include independent writing scores, matched HALO runs, live detector decisions, or a priced inference endpoint. It establishes that the configurations run and measures their local overhead. Relative writing quality against HALO remains an open empirical question.

## Qwen3-8B long-form experiment

The [long-form suite](benchmarks/long-form.json) asks for 1,200–1,600 words across fiction, science explanation, reported features, and policy memos. The five profiles use the same briefs, a 3,000-token draft ceiling, temperature 0.8, and top-p 0.95. Raw, template, intelligent, and rolling use Qwen3-8B-Base Q4_K_M. Intelligent compilation and the instruction baseline use Qwen3-8B Q4_K_M in chat mode with reasoning disabled. The compiler uses a separate greedy call and charges the draft opening against the writer's budget. Rolling requests up to 750 tokens per call and advances the seed after each length-limited call. [Pinned profiles](configs/long-form/), [checkpoint and server setup](docs/model-setup.md#qwen3-8b-long-form-benchmark)

Inference used a single 8 GiB RTX 3070 Ti Laptop GPU with llama.cpp b12816 CUDA 12.8, one slot, an 8,192-token context, and prompt caching disabled. The first batch shuffled two seeds before the host crashed. The primary comparison uses seed 41. The five completed seed-42 drafts are retained as partial replication data. After recovery, each writing trial started at or below 66 °C. Timings include model swaps and exclude the cooldown between trials. GPU power samples from before the crash were lost. The two thermal regimes and the one-model router limit the latency comparison.

Gemma 3 4B IT Q4_K_M scored the shuffled prose and criterion judgments. An initial quotation-based pilot rejected four of seven reviews. The scored run uses constrained JSON with numbered references to draft passages and the same rubric for all profiles. Factual criteria cover the supplied notes and reference facts in the three nonfiction briefs. Length, phrase counts, and heading checks are deterministic and appear separately from semantic adherence.

### Results

All 20 matched drafts completed. **One draft met the requested word range, and none passed every deterministic check.** The intelligent memo met the word range and missed the required headings. All four instruction-model drafts stopped below 1,200 words.

| Profile | Mean words | In range | Mean time to first text | Mean total time | Mean input tokens | Mean GPU Wh (drafts sampled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 1,176 | 0/4 | 1.29 s | 83.2 s | 182 | 0.663 (1) |
| Template | 1,050 | 0/4 | 1.18 s | 40.5 s | 190 | 1.167 (3) |
| Intelligent | 550 | 1/4 | 21.31 s | 54.6 s | 811 | 0.446 (2) |
| Rolling | 1,035 | 0/4 | 0.30 s | 38.0 s | 1,721 | 0.961 (4) |
| Instruction-tuned | 1,070 | 0/4 | 4.74 s | 46.2 s | 194 | 0.856 (3) |

Intelligent compilation averaged 15.3 seconds for its own stage and used about 296 compiler output tokens. Template and rolling produced byte-for-byte identical drafts on three briefs. On the memo, rolling used four calls and 5,408 input tokens versus one call and 227 input tokens. Both drafts repeated the same unrelated university transcript. Thermal conditions and varying output lengths affect wall time, so the call and token counts offer a clearer measure of rolling overhead.

GPU board energy is a trapezoidal estimate from roughly 500 ms power samples. Across the 13 sampled drafts, the profile averages correspond to about $0.00009–$0.00023 per draft at an assumed $0.20/kWh. These figures cover the sampled GPU during generation, including checkpoint loads. Cooling, CPU, and other system costs fall outside this figure. API charges were unmeasured.

| Profile | Blind Gemma prose score / 5 | Blind Gemma semantic adherence | Focused source checks |
| --- | ---: | ---: | ---: |
| Raw | 3.50 | 100% | 1/3 |
| Template | 3.00 | 25% | 0/3 |
| Intelligent | 4.00 | 100% | 3/3 |
| Rolling | 3.00 | 25% | 0/3 |
| Instruction-tuned | 3.75 | 100% | 2/3 |

The blind judge returned all 20 reviews, but it marked every factual criterion as passed, even for the unrelated transcript. It also rated the intelligent memo 5/5 despite a second draft and editorial commentary in the output. Treat the prose and adherence scores as model observations with limited validity. A separate Codex inspection with profile labels visible checked one source-sensitive criterion per nonfiction brief: the core heat-transfer explanation, invented sources or quotes in the library feature, and correct, consistent cost comparisons in the memo. The intelligent library draft kept its examples hypothetical. The instruction-tuned, raw, template, and rolling versions invented attributed sources or quotations. These focused checks measure specific errors across profiles, with broader factual accuracy still open.

**Open Pangram** scored all 24 eligible documents using the pinned EditLens checkpoint and fixed window aggregation protocol. It flagged 9/20 known AI drafts and 0/4 verified historical human excerpts, yielding 11/20 false negatives and 0/4 observed false positives. The audit measures this checkpoint and cutoff on a small set. The control excerpts are similar in length to the brief targets and differ in date and topic. [Audit protocol](docs/benchmarking.md#independent-detector-audit), [per-trial results and judgments](benchmarks/results/qwen3-8b-2026-11-27.json)

Keep both compilation strategies available and leave rolling optional. This run shows a cost for repeated context and gives a reason to test length control and source checks before adding a candidate-selection layer. The same briefs on a larger base checkpoint with independent human review would help distinguish model limitations from prompt design. A matched HALO comparison remains open.

## General-purpose prose benchmark

- WritingBench motivates testing multiple domains with task-specific criteria. Thecla freezes
  authored checks before running candidates. IFEval motivates checking verifiable instructions
  such as length, counts, and required headings directly. [WritingBench](https://arxiv.org/html/2503.05244v4#S3), [IFEval](https://arxiv.org/abs/2311.07911)
- Style-transfer evaluation distinguishes how strongly the style changes, how naturally the
  result reads, and how much content survives. Thecla scores these through task adherence,
  prose preference, and fidelity. Factual checks compare specific claims against frozen notes
  and reference facts, following the premise in FActScore that supported and unsupported
  claims can coexist in a draft. [Mir et al.](https://aclanthology.org/N19-1049/), [FActScore](https://aclanthology.org/2023.emnlp-main.741/)
- MT-Bench documents position, verbosity, and self-preference biases in model judges.
  Thecla records both orders, keeps word counts visible in the score report, and reserves
  holdout decisions for human readers. Length-Controlled AlpacaEval quantifies the effect of
  response length on preferences. Thecla's small suite reports length by task and enforces
  the requested word ranges, with no fitted length correction. [MT-Bench](https://arxiv.org/html/2306.05685#S3), [Length-Controlled AlpacaEval](https://arxiv.org/html/2404.04475#S3)
- RAID reports comparable detectors varying across domains, checkpoints, and decoding
  conditions. Provenance is the reference label in Thecla's audit. Model revision and
  document aggregation identify a detector result. [RAID](https://aclanthology.org/2024.acl-long.674/)

The local baseline uses Qwen3-8B Instruct Q4_K_M with the original brief sent directly in
one chat call. It isolates changes to the application on a checkpoint that fits the available
accelerator. A pinned GPT-5.2 snapshot is available as a hosted reference configuration.
Its rates are standard uncached token prices. The hosted configuration requires a separate
API credential and has no results in this run. [Local baseline](configs/research/qwen-direct.toml), [Hosted reference](configs/research/gpt-5.2-direct.toml), [GPT-5.2 model and pricing](https://developers.openai.com/api/docs/models/gpt-5.2)

### Editorial system message pilot, November 27, 2026

A preregistered comparison tested whether one editorial system message could improve the direct
chat baseline without changing the checkpoint, sampling, or 2,300-token output ceiling.
Both profiles used Qwen3-8B Instruct Q4_K_M with thinking and prompt caching off, seed 41,
and the same warm single-slot server. A cold-start attempt was stopped and archived before
the timed run. Trials ran in shuffled order with eight seconds between requests. [Proposal](configs/research/qwen-pilot.toml), [suite and thresholds](benchmarks/research/prose-v1.toml), [recorded results](benchmarks/results/prose-v1-qwen-pilot-2026-11-27.json)

Gemma 3 4B IT judged all 14 pairs in both orders. The editorial candidate earned **41.7%
task-balanced preference** with a descriptive case-clustered interval of 34.4%–50.0%.
Its preference was highest in copyediting (75%) and lowest in continuation (12.5%).
Eight of 14 pairs received different decisions after the two drafts changed positions,
including changes between a preference and a tie. Semantic adherence fell for original
writing and continuation. Direct chat remains the benchmark reference.

| Measure | Direct chat | Editorial message |
| --- | ---: | ---: |
| Drafts within requested word range | 7 / 14 | 7 / 14 |
| Drafts passing every deterministic check | 5 / 14 | 5 / 14 |
| Mean time to first text | 302 ms | 365 ms |
| Mean total latency | 5.85 s | 5.51 s |
| Mean input plus output tokens | 448 | 560 |

The model judge passed all fidelity and factual criteria for both profiles. Its factual scores
overstated accuracy in the puddle explainer. One draft said that a floating layer of ice helps
the puddle cool further. The other said that water loses heat faster because there is less
of it, after stating that similar exposed areas lose heat at about the same rate. The supplied
notes support a shorter cooling time for a smaller volume under comparable conditions.
This pilot used one seed and a model judge. It failed the development gates and did not advance
to independent human holdout review. Dollar cost was unmeasured for local inference.

The independent EditLens audit flagged 21 of 27 eligible AI drafts and none of five human
controls. One AI draft fell below the detector's 50-word minimum. That gives six observed
false negatives and zero observed false positives in this sample. The controls are historical
and small, so the observed rates describe this particular checkpoint, protocol and collection.
[Versioned detector classifications](benchmarks/results/prose-v1-qwen-pilot-2026-11-27.json)

The subsequent [writing hillclimb ledger](docs/hillclimb-2026-11-27.md) records the public screens,
reviewer calibration, direct comparisons, and independent detector audit.

## Search and recognition experiments, November 28, 2026

The next research round measured which editing and compositional decisions can be recovered from small-model token probabilities. It includes runnable sparse copyediting and sentence-insertion searches, direct-generation controls, replayable causal probes, and separate authorship audits. [Research ledger, measured costs and open questions](docs/research-ledger-2026-11-28.md)

The competing-outcome experiment then recovered 10/12 prepared event choices on two development collections. Live search over model-generated events matched direct chat at 6/24 causally sufficient middles, with three usable middles versus one at 4.6 times the request time. A replay with supplied alternatives separated weak proposal coverage from ranking error. The protected holdout remains closed. [Method, measurements and reproducible artifacts](docs/outcome-contrast-2026-11-28.md)
