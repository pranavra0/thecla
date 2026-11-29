# Local experiment results

Runs on November 28, 2026 used GPT-6 Luna through the Codex app-server with low reasoning effort and a local Qwen3-8B-Base Q4_K_M GGUF. The laptop had a Ryzen 7 6800H, 15 GiB of usable RAM, and an RTX 3070 Ti Laptop GPU with 8,192 MiB of VRAM. The base model was served with vLLM 0.32.0, a 2,048-token context, and a 384 MiB KV cache. The run budget was two local sampling calls and 420 reserved generation tokens. vLLM received seed 41271 and top-p 0.95. Codex did not expose a seed. [Reproduction commands](EVALUATION.md).

## Five-strategy comparison

Scores count passed literal checks. Each cell is one run. The three briefs were synthetic and paired across strategies. Source-grounded output could use the supplied source without a sampling call. The registry profile in this comparison predates the final fallback changes.

| Brief | Frontier | Base | Legacy | Paper-calibrated | Registry |
|---|---:|---:|---:|---:|---:|
| Lighthouse microfiction | 6/6 | 5/6 | 5/6 | 6/6 | 6/6 |
| Meeting email | 4/4 | 3/4 | 4/4 | 1/4 | 4/4 |
| Source-grounded match result | 5/5 | 5/5 | 5/5 | Stalled | 5/5 |
| Completed runs | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 |

| Strategy | Mean latency | Mean base output tokens | Mean frontier input tokens | Mean frontier output tokens |
|---|---:|---:|---:|---:|
| Frontier | 2.4 s | 0 | 7,033 | 61 |
| Base | 19.5 s | 186 | 0 | 0 |
| Legacy | 32.8 s | 216 | 45,331 | 481 |
| Paper-calibrated | 21.8 s | 112 | 27,188 | 276 |
| Registry | 41.6 s | 280 | 55,676 | 545 |

Means cover completed runs. Device-wide GPU usage peaked at 7,596 MiB during this comparison. The model remained loaded during every strategy, including frontier-only runs. Some diagnostics and API smoke calls overlapped with timed runs, so the latencies are approximate comparisons. The vLLM prefix cache counters showed 160 hits over 616 queried tokens at one observation. Those are service-wide counters and do not establish the speed-up of caching for any strategy.

Registry passed one more literal check than legacy and matched the direct frontier on all three tasks. It took 8.8 seconds more per brief on average in this comparison. The two sample-using registry drafts each selected one of three candidates and came in below the requested copy fraction. The paper-calibrated meeting email achieved a 95% copy rate while passing only one of four checks. Copy rate and writing quality need separate evaluation.

## Grounding and failure analysis

A later two-brief comparison exposed stochastic variation. Registry passed all five grounding checks and quoted the exact source sentences. Legacy passed four and omitted the score. A blinded GPT-6 Luna review preferred the registry grounding draft, rating it 5/5 overall and the legacy draft 1/5. This is a single pair judged by the same model family used for generation.

The creative registry run in that comparison stalled on repeated pointers to a nonexistent user source. A separate live API trace showed a draft copying language from its writing instructions after an off-topic base continuation. The final registry excludes the brief from copying by default and gives the frontier one pointer-free recovery attempt after exhausted sampling and repeated pointer failures. In an API recheck after removing the brief from the copy pool, Luna returned three complete sentences about the lighthouse keeper and dog. The app reported a 0% achieved rate against a 45% target and credited the entire draft to the frontier.

## Final registry checks

The final registry passed 6/6 checks on the creative repeat using a frontier-only recovery draft after two local sampling calls. It passed 5/5 grounding checks without sampling. In that result, the headline copy rate was 100% while the byte-weighted supplied share was 99.4%. The intervening space came from the frontier and shared a token with copied text.

Both the frontier-only and final registry runs passed 5/5 checks on a five-paragraph Mars story. The frontier-only run took 8.4 seconds. The registry run took 67.4 seconds, used all 420 local generation tokens, and returned a draft at 0% achieved copy rate. These results show the cost of searching for usable local prose under a small sampling budget. The cached rerun of the completed registry checks reused both records without adding rows.

[Generation records](../evaluation/experiments/luna-2026-11-28.jsonl) · [Session probe data](../evaluation/experiments/luna-session-probe-2026-11-28.json).

## Fresh turns, persistent threads, and planning

A one-brief probe asked for a three-sentence library newsletter item. Each plan specified the constraints and the role of each sentence. The persistent run reused an ephemeral Codex thread between planning and drafting. The reconstructed run passed the compact plan and brief to a fresh thread. A direct run drafted in a single fresh turn.

| Workflow | Turns | Frontier input tokens | Cached input tokens | Elapsed |
|---|---:|---:|---:|---:|
| Direct draft | 1 | 7,009 | 0 | 2.29 s |
| Fresh turn with reconstructed plan | 2 | 14,103 | 0 | 4.65 s |
| Persistent thread with plan | 2 | 14,155 | 6,912 | 3.90 s |

Both planning workflows returned the same three sentences and all three workflows met the brief's literal constraints. Persistent history saved uncached input in this short probe. Production keeps fresh ephemeral turns with bounded explicit state because their prompt size and source visibility can be controlled per decision. This probe did not measure cache behavior or failure recovery over a long generation. It also did not establish a quality gain from a mandatory planning call, so the production loop uses its existing sampling and draft-check decisions.

## External benchmark and detector scope

The IFEval adapter round-tripped one public prompt with a no-comma constraint. Luna's frontier-only answer passed the official strict and loose checks at scorer revision `215d34f3e54ac2151a866002fdbe6243a6a04631`. This validates the data path for that case. [Official IFEval scorer](https://github.com/google-research/google-research/blob/215d34f3e54ac2151a866002fdbe6243a6a04631/instruction_following_eval/evaluation_main.py).

The detector scorer was exercised on labeled fixtures. No commercial detector or local detector checkpoint was run, so there are no detector performance or evasion results. The generation experiments cover four original briefs and cannot establish parity with the paper's models, benchmarks, or quality judgments. [Detector study design](DETECTORS.md) · [HALO paper](https://arxiv.org/html/2609.31876v1).

## November 29 generation experiments

The runs below used the same Qwen3-8B-Base Q4_K_M checkpoint and 2,048-token vLLM deployment on the 8 GB RTX 3070 Ti Laptop GPU. GPT-6 Luna wrote the frontier drafts. GPT-6.2 Sol reviewed shuffled pairs with the brief and sources visible and strategy identifiers hidden. Free-form task quality comes from the blinded rubric and manual trace inspection. Literal checks measure the recorded surface constraints.

### Base-model prompting and completion

A fixed two-sample probe used five briefs and four prefix forms with seed 451, temperature 1.05, top-p 0.95, and 120 output tokens per choice. The briefs covered fiction, exposition, technical explanation, argument, and grounding. Identical settings across the four prefix forms isolate the input change within the limits of vLLM repeatability.

| Prefix | Choices | Length limit | Provider stop |
| --- | ---: | ---: | ---: |
| Direct instruction | 10 | 8 | 2 |
| Two-example brief and draft | 10 | 9 | 1 |
| Short topical opening | 10 | 10 | 0 |
| Native prose with a specific continuation point | 10 | 7 | 3 |

- Direct instructions sometimes elicited the requested form, including both attempts at a library-index explanation. The same format yielded a response about feeding an undernourished person and a Chinese-language bicycle-lane argument for the English bicycle brief. The two-example prompt sometimes restarted at another `Brief:` or `Draft:` field.
- The short string “The garden on Mars” led one sample into a triangle-coordinate problem. A bare `## Purpose` heading led both samples into unrelated software documentation. Giving the model a named botanist, a split irrigation tube, and an unfinished action elicited two immediate continuations of that action. One later switched into multiple-choice questions. Complete first passages were more useful than blindly extending the output token cap.
- Appending to greenhouse prose alone produced the wrong sale amount in both choices. Putting the source notes ahead of the same unfinished report yielded **$860 in both choices**. One of the two still invented additional greenhouse features. The staged prompts now include the source notes when supplied, and the frontier explicitly reviews factual support.
- With EOS ignored on the context probe, vLLM generated **7 of 12 requested tokens** after a 2,041-token prefix and labeled the finish `length`. At 2,048 input tokens it returned HTTP 400. A requested token budget can therefore exceed the effective remaining generation budget. Staged base prefixes have a 1,250-byte limit with output-token headroom. The experiment artifacts retain the full input, output, and provider metadata.

[Prefix probe](../evaluation/experiments/2026-11-29/prefix-probe.jsonl.gz) · [Source-conditioning probe](../evaluation/experiments/2026-11-29/source-probe.jsonl.gz) · [Context probe](../evaluation/experiments/2026-11-29/context-probe.jsonl.gz).

### Problems reproduced in end-to-end traces

1. **Sampling and submission deadlock.** The original registry paused sampling after two calls and rejected a pointer-free candidate while telling the frontier to sample again. The Mars story and database-index drafts both stalled in the expanded-budget baseline. The current registry reopens sampling after the first clean draft without usable copied text and can accept a reviewed original draft. The result explicitly identifies the fallback.
2. **An empty field looked like a grounding constraint.** The first planned and staged rain-garden drafts interpreted an empty source field as a prohibition on ordinary knowledge. The blinded reviewer gave both 1/5 overall. Passing source material only when present allowed the revised planned workflow to give a complete rain-garden explanation. The revision prompt also reports measured draft length and paragraph count.
3. **Useful local wording could survive while its provenance disappeared.** Structured unit output exposed one lighthouse run where the reviewer selected the base clause “the dog ran up the steps to him.” The writer joined it without a needed space. The revision supplied the space and kept the whole clause verbatim, but emitted ordinary text, so the early experiment credited 0% local tokens. The final implementation carries the original span and offsets into a revision when the previously selected text survives as a unique exact match. It also retains the earlier draft when revision produces malformed pointers.
4. **A copy budget cannot compel grounded or publishable prose.** The first staged bicycle argument repeated a Portland claim from a sample without evidence. The blind reviewer marked it down for accuracy. The revision now explicitly checks named factual claims and marks invented examples as hypothetical. The paper-calibrated comparison keeps its original pointer workflow and reports failed runs when the frontier repeatedly submits drafts with no valid credited text.

### Matched registry regression

Both reruns used the original comparison's seed 41271, ten-call ceiling, and 3,500 reserved base tokens. The frontier provider remains stochastic. The original orchestration code was read from the trace-only snapshot at `4f6de52`.

| Brief | Original registry | Updated registry | Updated base calls |
| --- | --- | --- | ---: |
| Mars garden, five paragraphs | Stalled after two base calls | 5/5 checks, frontier fallback | 1 |
| Database index, three headings | Stalled after two base calls | 6/6 checks, frontier fallback | 1 |

A greenhouse run through the updated registry passed 8/8 checks by reusing supplied notes. It used zero local samples. This is source reuse. The Mars and database reruns are real reliability gains and are counted as frontier fallbacks.

### Longer writing

The 450–650-word ferry story and 350–500-word board briefing use new synthetic briefs. On the medium-effort repetition, direct frontier and planned drafting each passed every check on both documents. Planned drafting returned 586 and 396 words, respectively. The low-effort repetition included a plan that returned a 431-word ferry story and a 349-word board briefing and missed both minimums. The longer base-only control used a direct instruction prefix and a 900-token cap. It stopped the ferry story after 304 output tokens, producing 196 words of loosely related fragments. Its source-grounded briefing gave the recorded figures but used bullet labels instead of the three required headings, described an opt-in survey as surveyed visitors, and suggested considering expansion. Those substantive issues go beyond its three failed heading checks.

### Selected passage and revision

An offline replay of the lighthouse draft with a missing space retained one exact base span in the same final text, crediting 14.6% of the output's weighted tokens to the base model. A separate real run of the final selective workflow passed all six checks and credited 14.5% to the base model against a 55% target. The reviewer scored that draft 4/5 overall and the paired direct frontier draft 5/5, citing a more developed reunion in the direct draft.

> At dusk, a lost dog reached the lighthouse, its paws muddy from the long road. In the keeper’s warm window, the dog spotted a familiar red scarf. It knew it was home.

The final five words, “It knew it was home.”, were selected from the local continuation. The revision proposed an edit that did not match the draft exactly, so the system retained the valid version. This run demonstrates local-text assembly and revision recovery. The frontier-only candidate remains the stronger story in this pair. [Replay with original markup and segments](../evaluation/experiments/2026-11-29/revision-replay.json).

### Paper calibration and frontier capability

The calibrated profile uses the Appendix B defaults of one sample, temperature 1.1, top-p 0.95, and an approximately 150-word output allowance. The tool accepts one to eight choices and up to 540 tokens per choice. The experimental ceiling was 30 calls and 24,000 reserved local tokens in this comparison. Two low-effort Luna runs stopped after one and three calls because the frontier repeatedly submitted drafts without usable pointers. The budget was still open in both cases.

With GPT-6.2 Sol at medium effort as a separate configuration, the lighthouse task passed 6/6 checks after three local calls and credited 56.7% of weighted tokens to local text. Its headline copy rate was 57.9% against a 60% target. The paper profile also passed 8/8 greenhouse checks with 84.6% headline copy from the supplied notes and zero local samples. The stronger-frontier results cover two briefs. Model, effort, and realization differ from the earlier runs. [Paper generation setup](https://arxiv.org/html/2609.31876v1#A2).

### Blinded quality results

The first staged prototype beat base-only in both rated comparisons and split two direct-frontier comparisons. Every staged draft in that prototype came from the frontier. In 15 pairs of direct frontier and planned frontier drafts, the judge preferred direct in five, planned in four, and tied six. Within the later staged comparisons, the direct frontier won three, staged won one, and two tied. These small model-judged samples show where the workflows help and where their drafting constraints cost quality. The comparisons include different implementation snapshots and avoid pooling them into a single architecture effect.

One selective database explanation passed 6/6 checks and used 78.1% weighted local tokens against a 55% requested target. The blinded reviewer preferred the direct draft 5/5 to 4/5. It carried the library analogy through the example and explained the write-performance trade-off. The selective draft also missed a sentence-ending period after a copied passage. Candidate preparation now clips a trailing fragment when a completed sentence precedes it. The raw continuation still appears in the trace.

The greenhouse draft from the earlier registry passed 8/8 literal checks and received 2/5 overall in a blind comparison. Byte-accurate source offsets had split “serves” and “irrigation” across bullets. The new registry's word-boundary guard rejects the original captured pointers when replayed. In the independent live rerun, it returned intact bullets, passed 8/8 checks, and reused the supplied notes with zero base calls.

The matched staged briefing rerun allocates the requested word range across units, adjusting the remaining allowance after each accepted section. It went from **297 words and 12/13 checks to 359 words and 13/13 checks**. The blinded overall score improved from 4/5 to 5/5. The final revision rewrote the selected passages, so the result counts as frontier fallback. The same judge separately scored the clipped and intact greenhouse registry drafts **3/5 and 5/5**. Both passed all eight literal checks.

The stronger frontier configuration also produced a selective greenhouse result with **42.2% weighted local tokens**, 86.2% headline copy across local and supplied text, and 8/8 checks. The stronger-frontier comparison used GPT-6.2 Astra for review. It scored the paper lighthouse draft 4/5 and both the direct and selective alternatives 5/5. It tied the paper and direct greenhouse drafts at 5/5. These results show successful local assembly alongside cases where direct writing was preferred.

The matched ferry-story rerun moved from a failed structured-unit response to a complete 540-word draft with 9/9 checks after adding unit recovery and per-section length guidance. It used five local calls and ultimately published a frontier fallback. The ending met the requested physical-action constraint. The blinded paired review tied the staged and direct drafts at 4/5. Both met the brief, and each left some ambiguity in how the signal looked on earlier nights.

> Nessa lowered her flashlight, then climbed down from the bow and crossed to the mooring line. She pulled the loose line tight and secured its wet loop around the cleat.

The next database explanation passed 6/6 checks and removed the earlier duplicate spacing and punctuation at its source joins. It retained 19.7% weighted local text. The direct draft still scored higher in the blinded pair. The selective draft overgeneralized index maintenance to every data change. Literal checks missed that distinction.

[Full generation records, blinded pairs, review keys and ratings](../evaluation/experiments/2026-11-29/README.md).

### Run outcomes

The archive contains **144 live generation records**, including 15 failures, plus 40 prefix-probe choices and the separate source and context probes. The completed records cover eight writing briefs across five genres, repeated seeds, and separate frontier-effort configurations. Device-wide memory peaked at **7,593 MiB** across the recorded generation runs. Concurrent jobs shared the server, so elapsed times are descriptive.

| Strategy | Recorded | Local-assisted | Supplied source only | Frontier fallback | Failed | Met copy target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original registry | 5 | 1 | 1 | 0 | 3 | 1 |
| Updated registry | 8 | 0 | 2 | 6 | 0 | 2 |
| Legacy offsets | 5 | 0 | 2 | 0 | 3 | 2 |
| Original paper calibration | 5 | 0 | 2 | 0 | 3 | 2 |
| Revised paper calibration | 7 | 1 | 2 | 0 | 4 | 2 |
| Staged variants | 19 | 0 | 0 | 18 | 1 | 0 |
| Selective variants | 15 | 5 | 3 | 6 | 1 | 4 |

All 39 direct frontier, 31 planned frontier, and 10 base-only attempts returned text. Their quality varies. In the updated registry, all six fallbacks followed a run that selected no usable local or supplied passage. Sixteen staged fallbacks selected no passage and two dropped all passages in revision. Five selective fallbacks dropped all passages in revision and one selected none. Local-assisted means a base span was retained in the published document. The copy target can also be reached using supplied text. These counts span versions, briefs, and frontier settings and are descriptive. Use the matched pairs for comparisons.

The archive records 20 of 36 scheduled instances of the secondary expanded-budget sweep. That sweep was stopped at the reporting cutoff during the expository staged attempt. It did not produce a complete trace for that attempt. The later targeted sweeps, the 30-call comparison, and the original five-strategy sweep have their recorded outcomes. The measured improvements are fewer default-registry stalls, cleaner assembly, and better length adherence on the targeted reruns. The blinded comparisons leave overall quality superiority over direct frontier writing unestablished. The registry remains the default and the alternative workflows remain opt-in.
