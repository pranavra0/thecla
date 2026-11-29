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
