# Local writing checkpoint

November 28, 2026. All generation used the Ryzen 7 6800H and RTX 3070 Ti Laptop GPU.
The research used public synthetic development sources. The private prose and detector
holdouts stayed closed. [Release thresholds](local-release-evaluation.md)

## What runs through the app

The app accepts a natural-language assignment and optional source, task, exact target,
and output limit. The six task prompts are versioned in code. A locked revision waits
for a complete replacement, then builds the result from the original prefix, replacement,
and original suffix. It preserves supplied bytes outside the target. Full context is
the default. The optional excerpt mode selects exact source blocks and reports their
character offsets. The compiled source leads the prompt so a compatible provider can
reuse the unchanged prefix on a subsequent edit.
[Prompt implementation](../thecla/document.py), [API and configuration](configuration.md)

A fresh local app install used the locked Python and npm dependencies. Chromium verified
context-budget and ambiguous-target errors and retained the submitted source after both.
A live request for each of the six tasks completed against that install. The copyedit
preserved CRLF and trailing spaces and changed only the named sentence. Some generated
prose still falls short of its brief. The notice added obligations that the brief did
not authorize, and the continuation did not explain how the spoon was bracing the
discovered letter. The browser also exercised a disconnected inference endpoint, then
retried the same locked edit on the same page once that endpoint could reach the real
model. The source stayed in the form and the successful retry touched only its target.
The Python application tests, scoped lint and type checks, and the frontend build pass.
The repository-wide checks still report existing lint and type diagnostics in research
and remote notebooks and scripts.
[Browser transcript](../benchmarks/results/local-writing-v1/browser-validation.json),
[Outage and retry transcript](../benchmarks/results/local-writing-v1/browser-recovery.jsonl),
[All six smoke outputs](../benchmarks/results/local-writing-v1/fresh-smoke.jsonl)

## First long-context screen

The pinned Qwen3-8B Instruct Q4_K_M ran in llama.cpp b12816 with all layers on the GPU,
one 40,960-token slot and 4-bit key and value caches. A preliminary 34,180-token chat
request applied facts at the beginning, middle, and end and gave the correct load
revision and ramp identification. That diagnostic used a repetitive synthetic inventory.
[Capacity result](../benchmarks/results/local-writing-v1/initial-capacity.json)

The app screen used a harder dossier with a binding agreement, a failed test, a signed
closeout, an unsigned newer instruction, and an obsolete working draft. The four
lengths are nominal corpus lengths. The table gives the actual first-call input and
visible response times. A repeated request with the same input reused all but one
prompt token. Alternate sampling paths produced different text even with the same
seed. The targeted edit changed the assignment and retained most of the same prefix.

| Actual full input | Cold time to text | Cached time to text | Cached locked edit | Selected excerpt input |
| ---: | ---: | ---: | ---: | ---: |
| 8,631 | 4.27 s | 0.08 s | 1.22 s | 3,000 |
| 16,829 | 11.36 s | 0.13 s | 3.20 s | 3,050 |
| 33,227 | 33.38 s | 0.21 s | 6.34 s | 3,177 |
| 38,449 | 48.66 s | 0.23 s | 7.57 s | 3,106 |

The trial starting at 33,227 tokens used 33.23 s for prefill. The same request with
a cached prefix used 0.047 s for prefill and 9.72 s for decoding 111 tokens. Drawing
from a large cached context still incurs attention cost during decoding. The locked
edit at this length reused 33,087 tokens. The only output event arrived after the
replacement was complete.

All four revised documents passed the protected-byte check and all four retained the
obsolete closure. The twelve short cold, warm, and excerpted notices missed at least
one required fact each. The 16K selected notice got the night rule with the correct
signal but omitted the east gate. The 38K cold notice took the yellow lamp and after-dark
east gate from the unsigned sign and later told the reader to disregard it. In the 1,851-word
combined report, facts from the three signed or verified records appear alongside the
opposite rule. Repetition eventually occupies the proposed verification plan. A long
attention window and fast cache reuse leave source selection and authoritative synthesis
as separate release gates.

The combined continuation processed 33,252 input tokens and reached its 2,400 output
token cap. It shifted from the requested third person to first person, never reached
the far landing, and spent most of its remaining tokens repeating the same sequence
about the failed lamp, the caretaker and the disconnected horn. The large output
count measures the ceiling consumed on this request. The only complete combined
output, the 1,851-word report, also failed source fidelity.

The GPU reached 6,515 MiB and 86 °C in the sampled trace. Software thermal throttling
became active. A trapezoidal estimate from 200 ms board-power samples gives 3.37 kJ for
the 33K cold notice, 0.80 kJ for its cached replay, 0.50 kJ for the cached revision,
and 0.47 kJ for the excerpted notice. The two combined runs used 26.04 and 29.46 kJ
in 376 and 436 seconds respectively. These estimates cover the GPU board.
Treat the per-length
wall times as observations under the measured thermal sequence. A repeat should cool
to a common entry temperature between bands, preserve warm/cold order within a band, and
record power. The evidence justifies a cooled runtime comparison before expanding context
further.
[Full drafts, source hashes, and metrics](../benchmarks/results/local-writing-v1/long-context.json),
[Raw power trace](../benchmarks/results/local-writing-v1/long-context-power.csv.gz)

## Long-output pilot and detectors

With short input and a 6,000-token limit, the one-call writer stopped at 1,589 words for
the essay, 1,478 for the report, and 1,193 for the story. Each brief required
1,800–2,200. The essay kept restating scarcity and uncertainty without distinguishing
a returned tool from one ready to lend. The report treated planning inputs as observed
and invented staffing and shuttle properties. The story staged the handoff of a button
without establishing who could now collect the uniforms or why. These are development
readings by the agent that authored the briefs.
[Full pilot outputs and synthetic provenance](../benchmarks/results/local-writing-v1/detector-pilot-input.jsonl)

| Pilot draft | Open Pangram EditLens | GPT-2 output detector |
| --- | ---: | ---: |
| Essay | 0.814 flagged | 0.841 flagged |
| Report | 0.757 flagged | 0.446 unflagged |
| Fiction | 0.692 flagged | 0.999 flagged |

The pinned detectors get independent document scores at a fixed 0.5 research cutoff.
Both evaluated the entire documents in token windows. None of four historical controls
was flagged. The controls are shorter, and the score difference on the incorrect report
does not supply a prose pass. The public Pangram checker returned a retry error after a
synthetic fiction submission and returned no version, document verdict, or segment labels.
No authorized API credential or native Pangram plugin was available. Actual Pangram 4.1
coverage and joint success remain unmeasured.
[Open Pangram results](../benchmarks/results/local-writing-v1/editlens-pilot.jsonl),
[GPT-2 detector results](../benchmarks/results/local-writing-v1/gpt2-pilot.jsonl),
[Public checker transcript](../benchmarks/results/local-writing-v1/pangram-public-pilot.json)

## Source projection

The projection experiment resolved the source before exposing the old notice to the
model. The first call read about 3K selected source tokens, with the target held back,
and attached source-paragraph IDs to three claims. The second call used exactly the
same complete source and locked edit as the one-call control, with the projected claims
and their source passages added. A separate diagnostic supplied a correct summary.

The learned projection got the original agreement and failed lamp trial right. It
misread the closeout as retaining daylight-only use while citing the exact contradictory
paragraph. All three renders retained the obsolete closure, including the oracle render,
and preserved the protected bytes. The learned arm took 13.14 seconds and 177 decoded
tokens. The single call took 9.07 seconds and 65 decoded tokens. Keep the single
call as the incumbent for this case.
[Projected claims, sources, timings and complete replacements](../benchmarks/results/local-writing-v1/source-projection.json)

Moving the repeated target before the assignment kept the obsolete closure. With both
prompt occurrences replaced by a placeholder, the model dropped the closure and
returned the earlier agreement nearly verbatim. It omitted the verified horn and the
failed lamp inspection. The three arms used 8,618, 8,618, and 8,572 input tokens
respectively, and all preserved unrelated bytes. This is a partial effect in one dossier.
Test it with separately identified authoritative excerpts and other sources before
changing the application default.
[Full outputs and timings](../benchmarks/results/local-writing-v1/revision-order-8192.jsonl)

Masking the target and selecting records whose headings mark them as binding,
signed or inspected yielded a correct revision in both corpus sizes. The writer
received the same three exact records at both lengths. It authorized after-dark
use with the horn, ruled out the lamps due to the failed trial, and retained day
use of the east gate. The model consumed 332 input and 66 output tokens. The two
trials took 1.23 and 1.62 seconds. All protected bytes survived. Masked lexical
excerpts used 2,934 and 3,590 input tokens and omitted the failed trial. An
availability control that supplied the same number of unrelated records invented
a 10 p.m. requirement and the north-yard route. It used 261 input tokens.

The heading rule was constructed with this public fixture visible. Both sizes
therefore give one successful example of choosing source authority before writing.
The next transfer fixtures use different subjects, source records and prose forms,
with the headings available to every arm.
[8K comparisons](../benchmarks/results/local-writing-v1/revision-authority-8192.jsonl),
[32K comparisons](../benchmarks/results/local-writing-v1/revision-authority-32768.jsonl)

## Boolean event search

The event planner proposes at most six positive propositions, fixed facts from the opening,
impossible conjunctions, and sufficient routes to the requested ending. The solver
enumerates legal completions of the unknown facts. It searches partial assignments by size
and keeps a smallest one only if it allows an accepting completion and no rejecting
completion. With (u) unknown facts it checks at most (2^u) complete worlds and (3^u)
partial assignments. Bitsets hold compatible worlds. The solver can enforce the inferred
specification. Its conclusions depend on whether those propositions and routes describe
the actual prose problem.

On six requests across the carbon-copy, permit, and watering cases, one generated model
failed validation and two valid models offered no new sufficient assignment. Two of the
three remaining models treated a restatement of the requested ending as an event.
Only the learned permit-retention passage supplied a sufficient cause, a form signed
and received by noon. It repeated the ending and invented a processing failure.
A direct-only reading found no sufficient middle on these six draws. The prepared
oracle models supplied a sufficient permit cause in both directions, and only the
new-fee passage was ready to insert. In the carbon-copy case the writer reversed
the sheets despite a prepared valid configuration. In the watering case it replaced
a subsurface quantity comparison with a visual impression of damp soil. The prepared
model measures realization capacity with supplied causes.

The five valid planner calls took 13.1–26.3 seconds, before prose realization. The
directs took 1.9–3.5 seconds. The batch ran with a hot GPU, so these wall times
describe this run. The planning failure's attempted latency was omitted from the
archived metrics. This branch gives an executable sufficiency test for a supplied
state. It did not justify deploying learned search for general prose.
[Executable solver](../benchmarks/research/bridge/state_search.py),
[Specifications, cost, and generated passages](../benchmarks/results/local-writing-v1/state-search.jsonl)

## Native completion with a matched exemplar control

Three briefs ask for a bakery story, a ferry notice, and a board recommendation.
Each ran at seeds 41 and 42. Native arms used pinned Qwen3-8B Base Q4_K_M and the same
publication frame. One arm included a brief and completed example in the target
genre. The other omitted the example. Both ended the prompt at the start of the
requested copy and used the same stop rules. Direct Qwen3-8B Instruct chat got the
same briefs. All arms capped decoding at 370 tokens. The versions used the same
GPU, slot size, and cache quantization with prompt reuse disabled.

| Arm | Requested form | In word range | Core facts and actions | Mean decode tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct chat | 6/6 | 4/6 | 1/6 | 186 |
| Native control | 3/6 | 0/6 | 0/6 | 224 |
| Native with example | 6/6 | 1/6 | 0/6 | 135 |

The prewritten examples established form and stopping behavior. Both length-cap
failures occurred in the native control. The illustrated bakery draft stayed in
first person and had natural exchanges, but the apron still held only unspecified
things and the characters contradicted each other about who would leave with the tin.
Another filled the scene with coffee while dropping the apron entirely. The board
example transferred its compressed recommendation and its irrelevant fitter to one
output. None of the predefined example markers appeared. Reading the complete outputs
still exposed the stray role. Both native notice examples ran under half the
105-word minimum and changed an operational detail or scope. Direct chat
also missed most material goals, including the direction of the bakery debt. Its
usable board recommendation conditions the relocation on the combined cost and
asks for the transport quote by Thursday.

One Codex reader saw shuffled labels and wrote the judgments before unmasking them.
There was no independent panel. The two seeds are matched draws on three briefs.
The checkpoints used different serving formats and were run in blocks. The observed
decode counts give a clearer within-base comparison than total latency on the hot
laptop. Native examples remain experimental.
[All drafts and serving metrics](../benchmarks/results/local-writing-v1/native-prefix.jsonl),
[Masked reading](../benchmarks/results/local-writing-v1/native-prefix-votes.json),
[Reading key](../benchmarks/results/local-writing-v1/native-prefix-key.json)

The independent detectors also disagreed on the native screen. EditLens flagged 4/6
eligible chat outputs, 1/5 native controls and 0/4 native examples. The GPT-2 output
detector flagged 2/6, 2/5 and 2/4 respectively. None of the four historical controls was
flagged by either. The only core-fidelity pass, the direct-chat board note, sat at
0.501 on EditLens and 0.00029 on the GPT-2 detector. The samples are all known AI
output and the below-threshold result on a small set of short native examples
does not supply an independently judged prose pass.
[EditLens](../benchmarks/results/local-writing-v1/native-editlens.jsonl),
[GPT-2 detector](../benchmarks/results/local-writing-v1/native-gpt2.jsonl)

## Section-wise fiction realization

The laundromat brief asks for three scenes and a practical decision with the button
that changes who may collect the uniforms. One bounded outline fed both the
one-call writer and the stage-by-stage writer. The latter reserves the same total
decoding budget, divides it among remaining sections, and carries forward the
finalized prose. Application assembly supplies the requested scene breaks.

| Method | Words | Writer calls | Decoded tokens including outline | Wall time including outline |
| --- | ---: | ---: | ---: | ---: |
| Direct composition | 1,193 | 1 | 1,424 | 36 s |
| Shared outline, one call | 1,128 | 1 | 2,014 | 108 s |
| Shared outline, three calls | 2,121 | 3 | 3,293 | 215 s |

The three-call output reached the requested length and structure, and stayed
closer to Edda's viewpoint. It repeated the shop's routine, and the ending still
left the decision about the uniforms unresolved. The shared outline had itself
made the button a clue to a missing customer, leaving no transferable right to
collect the uniforms. Several constrained outline strings also ended mid-sentence.
Distributing the decode improved external structure and length on this draw.
The longer output carried the same planning defect at higher cost. The pilot's
direct result ran earlier under cooler conditions. The hot follow-up's two arms
shared their outline and are more informative about the added token cost than a
direct wall-time comparison.
[Outline, full outputs, and metrics](../benchmarks/results/local-writing-v1/fiction-sections.json)

## Reproduce and resume

Serve the pinned model and tokenizer using the [local setup](model-setup.md#local-long-context-on-8-gib).
Use a warm-cache app and a second app with the same profile, fixed seed 41 and
`provider.cache_prompt = false`. They share one inference process. The commands
below use app ports 18000 and 18001 and inference port 18080. Change the profile's
`provider.base_url` to match. Use separate output directories for protocol changes.

```sh
r=benchmark-runs/local-screen-repeat
mkdir -p "$r"
nvidia-smi --query-gpu=timestamp,power.draw,memory.used,temperature.gpu \
  --format=csv,noheader,nounits -lms 200 > "$r/power.csv" &
sampler=$!
uv run --locked python -m benchmarks.research.long_context "$r" --combined \
  --tokenizer benchmark-runs/models/qwen3-tokenizer.json
kill "$sampler"
```

Use `--length 8192`, `--length 16384`, `--length 32768`, or `--length 38000` to cool
between measurements. The following development runs test whether source projection can
resolve authority, whether a Boolean event specification yields novel sufficient causes,
and whether one outline gives better prose when realized incrementally. The prepared
Boolean specifications are a labeled oracle. They are excluded from the learned arm.

```sh
uv run --locked python -m benchmarks.research.source_projection \
  "$r/8192-source.txt" "$r/source-projection"
uv run --locked python -m benchmarks.research.revision_order \
  "$r/app-cold.toml" "$r/8192-source.txt" "$r/revision-order-8192.jsonl"
uv run --locked python -m benchmarks.research.revision_transfer \
  "$r/app-cold.toml" "$r/revision-transfer" \
  --tokenizer benchmark-runs/models/qwen3-tokenizer.json
uv run --locked python -m benchmarks.research.bridge.state_search \
  benchmarks/research/bridge/state-matching-v1.json "$r/state-search.jsonl" \
  --oracle benchmarks/research/bridge/state-oracles-v1.json
uv run --locked python -m benchmarks.research.long_sections "$r/long-sections"
uv run --locked python -m benchmarks.research.native_prefix "$r/native" --arm chat
# Swap the instruct checkpoint for the pinned base checkpoint under the alias local-base.
uv run --locked python -m benchmarks.research.native_prefix "$r/native" --arm native example --mask
```

The release still needs reliable source authority and continuity at 32K, coherent long
outputs that meet their briefs, an independently reviewed quality advantage at practical
cost, and authorized Pangram 4.1 results from the protected joint test. The next product
candidate depends on the public source-projection and section-realization results.
