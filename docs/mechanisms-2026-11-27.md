# Writing mechanisms, November 27, 2026

The public screen tested four ways to change what a small model has to do. It held
the writer and sampling fixed for comparisons within Qwen chat, and used a base
checkpoint of the same size for the native completion comparison. The source and
revision preference readings used randomized labels with a single Codex reader.
The study has no independent human panel. The private prose-v1 holdout stayed
closed. The eight new briefs and the two planted-error copyedits are public
development data. [Briefs](../benchmarks/research/mechanisms-v1.json),
[Copyedit sources and keys](../benchmarks/research/copyedit-transfer-v1.json)

## Why these experiments

Gwern's prompt-programming examples suggest that a prefix changes the model's
inference about who wrote a document and what kind of text follows. The simulation
proposal adds a caveat: even multiple contenders can interfere when put in one
context, and a frame can imply an unintended genre. The native test holds the
manuscript boundary fixed and changes the implied publication venue. It tests
whether that change is enough to recover coherent prose and useful constraint
following in three short creative tasks.
[Effective Prompt Programming](https://gwern.net/gpt-3#effective-prompt-programming),
[Sampling Within LLM Simulations](https://gwern.net/idea#sampling-within-llm-simulations),
[My 2025 LLM System Prompts](https://gwern.net/system-prompts-2025)

The hierarchical-training proposal and Dramatron suggest separating the choice of
story material from drafting. The material test asks for one causal chain
connecting a required object, what a person stands to lose, and the action that
resolves the scene. The relevant outcome is whether a different action becomes
possible or necessary. It is easy for a model to add distinctive objects and
leave the plot intact. This matters for repeated sampling, where variation in
wording can hide repeated decisions and endings.
[Creativity Meta-Prompts](https://gwern.net/idea#creativity-meta-prompts),
[Hierarchical Training for Writing Novels](https://gwern.net/idea#hierarchical-training-for-writing-novels),
[Dramatron](https://arxiv.org/abs/2209.14958),
[Manual of Style](https://gwern.net/style-guide#distinctiveness-and-anti-collapse),
[Towards Benchmarking LLM Diversity & Creativity](https://gwern.net/creative-benchmark),
[Why Do Writers Still Underestimate LLMs?](https://gwern.net/blog/2023/mode-collapse)

Gwern's use of reversed editing suggestions suggests testing a constrained editor
against full regeneration. HALO gives a separate reason to try programmatic assembly:
preserving selected spans can avoid another round of model rephrasing, and its
reported aggregate costs motivate paying only to change local defects. HIP's
checkpoint comparisons make detector classifications an interesting, separate
measurement. Neither paper's detector metrics establish story quality, editing
precision, or general authorship reliability.
[Towards Better LLM Creative Writing](https://gwern.net/blog/2025/better-llm-writing),
[HALO](https://arxiv.org/html/2609.31876v1),
[HIP](https://arxiv.org/html/2605.19516v1)

## Native manuscript framing

| Writer | In-range drafts | Mean tokens |
| --- | ---: | ---: |
| Qwen3-8B Instruct, direct chat | 3/3 | 313 |
| Qwen3-8B Base, manuscript boundary | 0/3 | 540 |
| Qwen3-8B Base, accepted submission | 0/3 | 540 |

The native comparison fixes the two completion profiles at 550 output tokens.
An earlier submission profile accidentally retained the 2,300-token chat cap.
The archive keeps that batch and the corrected three submission trials. The
manuscript control came from the original batch. The chat profile retains its
2,300-token ceiling as a practical reference. It is a separate base-versus-instruct
comparison with different serving formats and ceilings.

Framing moved the cobbler scene from a cast list and script into narrative prose.
The receipt then changed from a smudged line to a different customer's receipt,
while the cobbler later called it the right time frame. In the library scene the
submission framing produced a loop about keys and ownership. In the letter it moved
from a wholly unrelated essay to a retelling that switches between third person and
the copied first-person opening. The direct-chat letter was in range but recast the
chalk as a symbol of frugality and addressed Marta's brother as “your brother.”
This screen separates some control over document form from control over continuity,
scene causality, and the end of a deliverable.

## Source relationships before drafting

All three profiles wrote the same notice, workshop update and triage handoff, at
seed 41. The two compilers had a 200-token ceiling and returned the same bounded
notes schema. One was asked to prepare useful notes. The other was asked to group
confusable terms, causal claims and triggering conditions. The writer received the
original brief along with the notes. The benchmark criteria were used only in review.

| Profile | First in prose | Factual criteria | Mechanical passes | Mean tokens | Mean time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 1/3 | 2/6 | 2/3 | 272 | 2.37 s |
| General notes | 2/3 | 4/6 | 2/3 | 670 | 4.09 s |
| Relationship notes | 0/3 | 3/6 | 1/3 | 738 | 4.31 s |

The general briefing reaches the observed quality–cost frontier alongside direct
chat. Its sorter draft explains which timestamp the operator sees and preserves
automatic diversion, two failures in direct chat. At 86 words it misses a 135-word
minimum. The relationship briefing is dominated on these cases. Its planner first
invented “The test did not control for ambient conditions” and the writer repeated
it. Its sorter note made a full bin the *only* possible stop trigger, which carried
over into the handoff. General notes moved the key threshold from 9:40 inclusive to
“after 9:40,” and the writer copied that phrase. On the notice, no variant named the
lobby as the desk's old location. An intermediate representation can expose where
an error entered the pipeline, but gives the error another way to enter.

## Repairs to shared drafts

Five saved direct drafts were used as the exact input to each repair treatment.
The editor used the same checkpoint and same objective in both arms. One returned
the entire draft and the other proposed unique exact spans and their replacements.
Both had a 1,000-token ceiling. The observed additional cost averaged 442 tokens
and 2.23 seconds for full revision, and 567 tokens and 3.60 seconds for span
revision. For served-pipeline cost, add the measured cost of the shared writer.
Reusing the drafts saved ten writer calls during the screen.

Full revision made no substantive change on the five cases. Span revision repaired
the time reference in the sorter and removed the invented stop-time logging action.
The draft still omitted automatic diversion and stayed under length. In the workshop
update, span revision sharpened the stated measurement and proposed repeat, kept a
causal overstatement, and made the draft too short. In the notice it copied the
brief's instruction about contact details into the deliverable. Neither edited the
remaining agreement error in the overdue slip. Applying spans directly to three
short original sources was worse than hoped. The inventory correction missed a
verb, the slip acquired doubled periods, and the East Ferry edit deleted the
sentence giving the smaller bell's 1894 date.

## Reproducing and resuming

The laptop run used the RTX 3070 Ti 8 GiB and the existing llama.cpp b12816 router.
It used 8,192 context tokens, one resident Q4_K_M model, one request at a time,
thinking off, and prompt caching off. The first batches paused five seconds
between trials. Later batches also waited for a GPU reading of 76 °C or below
before each trial. Some trials include router model loads. Use token counts within
a checkpoint for the less load-sensitive cost comparison. Tokens count input and
output across all calls. They are usage measures, with no conversion to joules.

Run against a local router with the Qwen3-8B Base, Qwen3-8B Instruct and Gemma 3 4B IT
aliases. Use a new directory for a full repeat and the same directory to resume.
The process lock covers the entire batch, including model swaps. The standalone
repair experiments checkpoint one file per edit. The benchmark runner appends
completed trials, including failures, and resumes at the first missing row.
[Local models](model-setup.md#qwen3-8b-long-form-benchmark),
[Harness](../benchmarks/research/mechanism_screen.py)

```sh
export THECLA_QWEN_TOKENIZER="$PWD/benchmark-runs/models/qwen3-tokenizer.json"
export PYTHONPATH="$PWD"
mkdir -p benchmark-runs
flock benchmark-runs/mechanisms-gpu.lock uv run --locked python \
  benchmarks/research/mechanism_screen.py benchmark-runs/mechanisms-replay \
  native-matched chat-control source-screen cached-repair source-copyedit \
  transfer-qwen transfer-gemma numbered-gemma numbered-qwen action-screen
```
