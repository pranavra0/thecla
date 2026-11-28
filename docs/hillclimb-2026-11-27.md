# Writing hillclimb, November 27, 2026

The direct Qwen3-8B chat profile was the starting development incumbent. The public screen
used six frozen prose-v1 cases at seed 41, including the market memo, puddle explainer,
train scene, tentative research update, radio notice, and lighthouse-letter continuation.
The cases were chosen to expose constraint misses, repeated story choices, factual drift,
and overexplained endings from the initial pilot. The brief was the only benchmark input
visible to the writer. The public [extension](../benchmarks/research/hillclimb-extension.json)
adds eight cases across personal correspondence, technical writing, French, source-bounded
editing and style transfer, continuation, and domestic fiction. Its criteria were recorded
before candidate trials.

Gwern's examples suggest that the context has to establish what kind of text comes next.
The writing guide also gives a more demanding test of specificity than counting concrete
nouns. A detail should affect the action or argument. On the train-platform brief, cold air
and a frayed coat can occur in almost any station scene. What the passenger does with the
ticket can make this cancellation matter. The prompt tests below examine these choices
without prescribing one prose style for every brief.
[Effective Prompt Programming](https://gwern.net/gpt-3#effective-prompt-programming),
[Manual of Style](https://gwern.net/style-guide#distinctiveness-and-anti-collapse),
[My 2025 LLM System Prompts](https://gwern.net/system-prompts-2025),
[Towards Benchmarking LLM Diversity & Creativity](https://gwern.net/creative-benchmark),
[Towards Better LLM Creative Writing](https://gwern.net/blog/2025/better-llm-writing)

HALO's document-prefix approach and Gwern's simulation proposal motivated separating form
priming from generation. The Qwen base trials use a short worked form or a task-specific
opening and outline. HIP's comparison of base and instruction-tuned models motivates a
separate authorship audit. The generator, reviewers, and profile decisions use prose
and constraint evidence only.
[HALO](https://arxiv.org/abs/2609.31876),
[HIP](https://arxiv.org/abs/2605.19516),
[Sampling Within LLM Simulations](https://gwern.net/idea#sampling-within-llm-simulations)

## Round A

All profiles used the same Qwen3-8B Instruct Q4_K_M checkpoint, one call, a 2,300-token cap,
top-p 0.95, and a warm llama.cpp b12816 server with thinking and prompt caching off. The
order was fixed and shuffled with a three-second pause between trials. The 8 GiB laptop GPU
throttled during the batch. Wall times describe this run and usage better reflects the
cost of the extra prompt text.

| Profile | Falsifiable hypothesis | Mechanical passes | Mean tokens | Observed result |
| --- | --- | ---: | ---: | --- |
| [Direct chat](../configs/research/qwen-direct.toml) | Reference | 2/6 | 335 | Only the science and station pieces passed. The science causal claim was wrong. |
| [1. Lower temperature](../configs/research/hillclimb/low-temperature.toml) | Lowering 0.8 to 0.4 improves complete, source-faithful drafts. | 4/6 | 350 | The radio notice reached 70 words by inventing an all-day duration. The letter reached its range with familiar sentiment and a weak connection to the cup. |
| [2. Length target](../configs/research/hillclimb/length-target.toml) | A midpoint instruction improves word-range compliance without padding. | 2/6 | 378 | All four misses remained. The science explanation improved the rate/volume distinction, while the station scene presented the announcement as quoted speech. |
| [3. Situated reader](../configs/research/hillclimb/situated-reader.toml) | Giving each paragraph a job for its reader improves specificity and preserves facts. | 2/6 | 424 | The radio notice ended with instructions about the desired style. The memo reached 675 words, still short of 700. |
| [4. Physical consequence](../configs/research/hillclimb/physical-consequence.toml) | Physical consequences make scenes resolve through action with less explanatory closure. | 2/6 | 382 | The platform scene ended by calling the cancellation “a pause, a gift, a quiet promise of rest.” The letter was the shortest at 70 words. |
| [5. Constraint rehearsal](../configs/research/hillclimb/constraint-rehearsal.toml) | Rehearsing requirements silently improves combined compliance. | 1/6 | 362 | The radio draft printed a checklist, and the research update appended an incorrect word count. |

The label-blind reading pass found closely related failures across profiles. Four platform
drafts opened in mist with a threadbare coat. The other two also used the coat.
The keeper already has the chipped cup in the opening. Two drafts put that same cup inside
the parcel without resolving how it got there. The project update repeatedly substituted
“planned” for “scheduled” and compressed the source despite the requested lower bound.
Neither shorter sentences nor instructions to use concrete details gave the variants
meaningfully different reasons for the characters' decisions.

The length-target science draft says, “The tray has less water, so it can cool down faster.”
Direct chat says, “The surface of the tray loses heat faster than the surface of the bucket,
which has more water below it.” The former better expresses the supplied mechanism.
The same length-target profile repeated the rescheduling sentence in the radio notice
and padded the copy with generic promotion.

## Round B

The same six briefs and seed were used. Each profile ran in a separate batch with five
seconds between trials. Timing includes on-demand checkpoint loads and varies with
temperature. Six direct-chat baseline drafts reproduced the previous pilot byte for byte.

| Profile | Falsifiable hypothesis | Mechanical passes | Mean tokens | Observed result |
| --- | --- | ---: | ---: | --- |
| [6. Generic assembly revision](../configs/research/hillclimb/qwen-revision.toml) | A second call that repairs layout and joins yields a cleaner deliverable. | 2/6 | 956 | Three drafts reproduced the original verbatim. The radio output shortened to 48 words with “Cleanup continues all day.” The explainer kept the faulty heat-loss claim. |
| [7. Worked native context](../configs/research/hillclimb/native-exemplar.toml) | A short example before the brief primes a clean manuscript boundary. | 0/6 | 271 | The radio draft kept the walk open in 37 words. The memo ended after 55 words, and the letter repeated the opening situation. |
| [8. Compiled native context](../configs/research/hillclimb/native-compiled.toml) | A brief-specific outline and opening resolve the limitations of a fixed example. | 0/6 | 1,081 | One compiler response failed validation. The letter ran to 330 words after repeating the supplied passage. The science and policy drafts added claims beyond the sources. |
| [9. Gemma 3 direct chat](../configs/research/hillclimb/gemma-direct.toml) | A different chat checkpoint improves range compliance and quality at the same output ceiling. | 5/6 | 479 | It produced a longer memo and wrote more complete short pieces. Three drafts included preambles. It turned the east-entrance sampling restriction into a claim about where foot traffic concentrated. |

The native example did clarify the desired response boundary in the notice, but one
short demonstration proved inadequate for long structure. The adaptive compiler recovered
an actual memo but missed the length and introduced unsupported “positive feedback.”
The base-model paths do not justify their quality or, for adaptive compilation, their
token overhead on these cases. Gemma's word-count gain was genuine on the memo and
continuation. Its memo and parcel story also show why a passed length test cannot
establish reasoning, continuity, or factual fidelity.

## Round C

| Profile | Falsifiable hypothesis | Mechanical passes | Mean tokens | Observed result |
| --- | --- | ---: | ---: | --- |
| [10. Qwen3.5 direct chat](../configs/research/hillclimb/qwen35-direct.toml) | A newer 9B chat model improves source use and prose at the same one-call ceiling. | 2/6 | 486 | The radio output restores the open walk and omits the invented duration. Four drafts overshot their ceilings. The science example gives the tray and bucket the same water volume, then explains the result by differing volumes. |
| [11. Qwen3.5 bounded planning](../configs/research/hillclimb/qwen35-planning.toml) | A 512-token planning allowance improves explicit constraints and source reasoning on the same checkpoint. | 1/2 | 1,549 | The radio draft adds unsupported weather intensity and safety claims. The station draft reached the 2,300-token ceiling after printing the exact opening six times along with revisions and a checklist. |
| [12. Llama 3.1 direct chat](../configs/research/hillclimb/llama-direct.toml) | A different 8B chat family produces stronger finished pieces with the same one-call budget. | 5/6 | 380 | The notice keeps the walk open, the letter ties the delivery to a practical choice, and the station announcement is indirect. The science draft invents a difference in air temperature. |

The planning screen stopped after two completed failures. An earlier two-draft attempt
ran with the router's global reasoning setting overriding the alias. It was archived
locally and excluded from the planning observations. The corrected model alias used
`reasoning = on`, `reasoning-budget = 512` and `reasoning-format = deepseek`. The station
draft took 32 seconds to show the first text and 165 seconds end to end on the
thermally limited host.

## Conditional candidate selection

A retrospective diagnostic re-ran selection on the saved round A drafts. The selector
used only a word range explicitly stated in the user request and the draft's measured
length. It tried the 0.4-temperature draft after a length miss and replaced the first
draft only when the alternate fell within range.

Four of six cases triggered the retry. The selector switched the radio notice and the
lighthouse letter, lifting mechanical passes from two to four. The radio notice kept
the unsupported all-day duration and confused the walk with the event. The letter reached
the range but continued to use general sentiment instead of giving the cup a concrete
role in the decision. The two-decoder policy would use 3,586 tokens versus 2,011, a
78% increase from measured call usage. Its extra cost bought length coverage with
unresolved fidelity and prose problems.
[Selection decisions and source drafts](../benchmarks/results/hillclimb-2026-11-27.json)

## Reviewer calibration

The calibration set contains eight authored contrasts, each shown in both orders. Some
weak drafts keep all factual criteria but write a poor handoff. Others reverse a causal
relationship, erase uncertainty, invent fees or access permissions, or answer a different
brief. Passing a semantic check and winning a prose comparison are distinct judgments.

| Reviewer and protocol | Valid reviews | Correct preferences | False passes on failed criteria | False failures on passed criteria |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 4B IT, legacy | 16/16 | 6/16 | 13/20 | 1/36 |
| Gemma 3 4B IT, literal evidence | 0/16 | — | — | — |
| Llama 3.1 8B Instruct, numbered passages | 9/16 | 8/9 | 2/12 | 1/16 |

The legacy reviewer changed its decision on one of eight mirrored pairs. Its larger problem
was that it routinely passed incorrect content in both orders. The literal mode discarded
all 16 reviews because the cited source text could not be located in the brief. The passage protocol assigns document-local numbers and resolves the cited
evidence in code. It retains the excerpt and reasoning so a reader can spot a passage
that is present but irrelevant. Llama produced more useful judgments, but seven reviews
failed because a passage reference pointed outside its document. Its accuracy on accepted
reviews is conditional on that coverage.

## Independent detector audit

The fixed Open Pangram EditLens protocol flagged 28 of 34 eligible AI drafts in round A,
with six false negatives. Two AI drafts were below its 50-word minimum. It flagged zero
of five eligible historical human documents. The controls cover four historical works, and
two controls overlap in the same Dickens passage. The human and AI groups differ in period,
topic, and length, so the observed rates describe this collection.

Direct chat, lower temperature, and the midpoint prompt each had five flagged drafts out
of six. Their mechanical pass rates and factual errors differed. This is a small matched
example of why a detector score cannot substitute for prose review or establish authorship.
The run retains the AI label and the checkpoint provenance regardless of classification.

Commercial Pangram 4.1 is a different model with a different document protocol. There
was no commercial credential or submission in this run, so the commercial detector has
no measured error rates here. [Pangram 4.1 model card](https://www.pangram.com/research/model-card/pangram-4-1),
[EditLens protocol](benchmarking.md#independent-detector-audit),
[Drafts and classifications](../benchmarks/results/hillclimb-2026-11-27.json)

## Reproduce a screen

Use the [local GPU setup](model-setup.md#qwen3-8b-long-form-benchmark) and keep a single
resident model. Register `llama-3.1-8b-instruct` and `qwen3.5-9b` under their profile
aliases for the cross-model trials. Qwen thinking was disabled on both Qwen chat models.
The comparison archive includes the normalized profiles, their checkpoint revisions,
the source dataset fingerprints, per-call metrics, and the full disclosed drafts.
[Llama 3.1 GGUF revision](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/tree/bf5b95e96dac0462e2a09145ec66cae9a3f12067),
[Qwen3.5 GGUF revision](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5),
[comparison archive](../benchmarks/results/hillclimb-2026-11-27.json)

```sh
export THECLA_QWEN_TOKENIZER="$PWD/benchmark-runs/models/qwen3-tokenizer.json"
uv run --locked python - <<'PY'
import asyncio
from pathlib import Path

from thecla.benchmark import Dataset, run
from thecla.config import load_config

cases = Dataset.model_validate_json(Path("benchmarks/research/development-v1.json").read_bytes())
ids = {"market-pilot", "freezer-explainer", "train-platform", "tentative-findings",
       "rain-shift", "late-delivery"}
screen = Dataset(cases=tuple(case for case in cases.cases if case.id in ids))
baseline = load_config(Path("configs/research/qwen-direct.toml"))
folder = Path("configs/research/hillclimb")
profiles = ["low-temperature", "length-target", "situated-reader", "physical-consequence",
            "constraint-rehearsal"]
asyncio.run(run(screen, [baseline, *(load_config(folder / f"{name}.toml") for name in profiles)],
                [41], Path("benchmark-runs/hillclimb-a-reproduction"),
                include_criteria=False, pause_s=3))
PY
```

Run later screen profiles in separate invocations with a five-second pause. Use a fresh
path for each profile. The benchmark writes each trial to `results.jsonl` as it finishes.
The local run directories under `benchmark-runs/hillclimb/` retain failed drafts,
partial checkpoints, review inputs, and serving conditions. The comparison archive
records finished cohorts.
