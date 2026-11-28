# Can a writer search over causes before choosing words?

Thecla's earlier bridge experiment found a large gap between supplying a cause and asking a small model to invent one. Qwen3-8B Instruct produced a sufficient middle on 3 of 12 targets in one direct call, 5 of 12 after generating a single intermediate event, and 9 of 12 with an experimenter-supplied event. A same-setting incidental detail left it at 3 of 12. The event experiment gives both the opening and the required ending. It measures what happens between known boundaries. [Original controls and readings](bridge-recognition-2026-11-28.md), [single inferred event and reading](../benchmarks/research/bridge/inferred-reading.json)

The direct writer often spends tokens elaborating a choice before there is evidence that the choice serves the piece. This suggests moving some of that computation to a decision with a smaller representation. We tested a competing-outcome readout on short events before committing to sentences. It compares two possible consequences using the same vocabulary tokens in every query. That removes the direct penalty for an improbable phrase in the desired ending. Testing both label orders measures sensitivity to position. The deployment candidate proposes an alternative outcome itself. A separate diagnostic supplies a known alternative.

## Mechanism

Given an opening \(x\) and ending \(y\), ask the model for three short candidate events \(a_1,a_2,a_3\) and a mutually exclusive alternative ending \(z\). For an event \(a\), let \(D(x,a;y,z)\) be the next-token log odds of label A over label B when the two outcomes appear in the order \(y,z\). Score the event by

```text
s(x, a; y, z) = [D(x, a; y, z) − D(x, a; z, y)] / 2
```

The softmax denominator cancels in each log-odds difference. Averaging the two orientations cancels an additive label preference that is independent of the passage. Position can still interact with the wording of the options. Render the highest-scoring event once. The runner falls back to direct generation on an unparseable or empty proposal and retains the original response. It deduplicates identical event strings and records all remaining margins. The scorer requires both one-token labels in the server's pre-sampler top 128. An omitted label causes an explicit error.

One proposal, \(2k\) one-token scorer calls and one renderer operate on a single resident checkpoint. For scorer prompts of at most \(n\) tokens, cost is \(O(kn)\) prefill token positions and \(O(kn^2)\) dense attention work, in addition to the two sampled generations. Serial evaluation needs one model and one context cache with size linear in context length, plus log probabilities for one position at a time. The implementation refills the context each time. An engine could branch from a shared prefix, but this experiment charges the repeated prefill. The expensive learned work is the proposal and the renderer. The two score passes use the quantized writer's own next-token distributions.

Narrative planning already treats actions and effects as search variables. IPOCL uses explicit causal links and character commitments. C2PO constructs and searches a graph of commonsense event relations. Neural Story Planning recursively expands preconditions from an ending. DeLorean uses future text to influence decoding in counterfactual and abductive tasks. Context-aware decoding uses a log-probability contrast with and without evidence. Our narrower combination compares two outcomes at one fixed-label decision, then allocates one prose decode to the selected event. It has no verified planning state, and the comparison judges relative compatibility rather than proving sufficiency. [IPOCL](https://arxiv.org/abs/1401.3841), [C2PO](https://arxiv.org/abs/2009.00829), [Neural Story Planning](https://arxiv.org/abs/2212.08718), [DeLorean](https://aclanthology.org/2020.emnlp-main.58/), [Context-aware decoding](https://arxiv.org/abs/2305.14739)

## Prepared alternatives

On both the archived six cases and six new public development cases, each opening has two opposing endings and two prepared middle events. The paired test scores both endings. A selector that always chooses the same event can get at most one point of two. The two observations share one opening, and swapping the requested ending negates the contrast score for every event. Report case pairs as well as target counts. None of these cases is drawn from the private holdout.

| Checkpoint and scoring rule | Archived targets / 12 | Both endings / 6 | Fresh targets / 12 | Both endings / 6 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B Instruct raw ending likelihood | 6 | 1 | — | — |
| Qwen3-8B Instruct difference of raw ending likelihoods | 6 | 3 | — | — |
| Qwen3-8B Instruct single ending, Yes versus No | 7 | 1 | 8 | 2 |
| Qwen3-8B Instruct competing endings, target displayed first | 9 | 4 | 10 | 5 |
| Qwen3-8B Instruct competing endings, both label orders | 10 | 5 | 10 | 5 |

Subtracting the raw log likelihood of the alternate ending improved reversal consistency and left total accuracy flat on Qwen3-8B Instruct. The same replay gave 4/12 on Qwen3-8B Base and 6/12 on Gemma 3 4B IT. Dividing each full ending score by its token count first gave 6/12, 6/12 and 4/12 on Base, Instruct and Gemma respectively. The stronger readout changes how the model represents the comparison as an answer. Its gain cannot be assigned to subtraction alone. Across the prepared prompts, putting the target first reduced its log-odds margin by an average of 2.23 nats on the archive and 1.64 nats on fresh material, relative to putting it second. The large bias was often shared by both events, so it changed fewer rankings than absolute margins. [Earlier raw scores](../benchmarks/research/bridge/), [fresh cases](../benchmarks/research/bridge/outcomes-v1.json)

The errors are informative. The reader prefers the darkroom causes in reverse order, choosing the red safelight for an entirely black sheet. At the till it also reverses the carbon-paper test. The yellow copy can receive the price only while the relevant sheets are joined. A selector can respond to the ending and still apply a physical relation backwards.

## Generating and realizing events

The fresh run used Qwen3-8B Instruct Q4_K_M on the RTX 3070 Ti Laptop GPU and llama.cpp b12816, one 2,048-token slot, thinking and prompt caching off. The six openings combine a family scene, a gallery encounter, a till sheet, a permit rule, a watering experiment, and a records request. Each has two requested endings. Each target used seeds 41 and 42. Only the requested opening and ending reach the proposal and realization calls. The paired endings in the fixture serve the prepared diagnostic only.

The primary reference is one direct request using the same bridge instruction and sampling. A first-event arm renders the first event from the same proposal pool with the same writer. A direct-pair control samples two full middles (seeds \(s\) and \(s+1000\)) and applies the same log-odds selector with the event arm's generated foil. The two 128-token direct ceilings add up to the proposal's 168 plus the renderer's 88. Actual decode lengths and prefill work vary. The direct-pair cost includes the full request that produced its foil.

One Codex reader received the openings, endings and distinct candidate middles in a randomized order, with arm identifiers, scores and events omitted. Exact duplicates within each comparison occupy one slot. A sufficient middle supplies a causal link consistent with the opening. A usable middle must also be ready to insert, with only the requested prose and no repeated boundaries. Prose preference compares the usable middles in context. The reader wrote the fixtures and had seen the first completed live example during diagnosis, so recognizable outputs can weaken masking. The two seeds and two endings provide repeated observations on six openings.

| Method | Sufficient | Usable | Mean calls | Mean input tokens | Mean decoded tokens | Mean request time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single direct draft | 6/24 | 1/24 | 1.0 | 108 | 47 | 0.75 s |
| Render the first proposed event | 4/24 | 1/24 | 2.0 | 272 | 161 | 3.06 s |
| Render the contrast-selected event | 6/24 | 3/24 | 7.6 | 1,138 | 165 | 3.49 s |
| Select one of two direct drafts | 6/23 | 1/23 | 7.0 | 1,079 | 212 | 4.17 s |

Request time sums the calls each method needs, including any shared calls. It includes HTTP and excludes cool-down, reader work, and the earlier server load. The selected-event method averaged 0.73 s of server prefill and 2.71 s of server decode, compared with 0.06 s and 0.69 s for direct generation. The 8 GiB GPU showed 5,041 MiB allocated during generation. One JSON proposal hit the output ceiling and fell back to direct. The two-draft arm lacks a foil in that case, and its denominator is 23. On one other request all three event strings were identical. No complete prose request hit its cap. [Calls and texts](../benchmarks/results/outcome-contrast-v1/generated.jsonl), [locked reading](../benchmarks/results/outcome-contrast-v1/votes.json)

A separate warm run interleaved both methods at seed 41. All 24 middles repeated the original text exactly. A 200 ms GPU board-power trace, interpolated at request boundaries and integrated over each request, estimated mean energy of 67 J for direct and 414 J for event search. Mean wall times were 0.80 and 3.52 s. The trace reached 5,041 MiB and 82 °C with a 76 °C entry check before each trial. The sample interval is substantial relative to a direct request. These figures estimate GPU board energy only. [Power trace and per-request energy](../benchmarks/results/outcome-contrast-v1/energy/)

Direct and event search each passed three targets at each seed. Across both seeds, two targets passed under both methods, four passed under search alone, four passed under direct alone, and fourteen failed under both. The three usable outputs from event search concerned the father receiving the gallery map, the till printing the price on the yellow copy, and the brother taking the rubbing without looking. Only the gallery passage was already captured by the first-event arm. The direct arm's sole usable passage was another reading of the table removal. Single direct and event search both remain on the observed time/usable-output frontier. The first-event arm uses more time and produces fewer sufficient middles than direct with the same usable count. On the 23 shared targets the two-draft control matches direct on both counts and spends more time. The reading of both direct drafts provides an oracle ceiling of 6/23 sufficient and 1/23 usable for those particular draws. These are descriptive comparisons from a small development fixture.

The permit example shows how fluent prose can hide the failure. The selected event says the clerk accepted a signed form after noon. The writer elaborates that “the signature indicated intent” and “the time discrepancy was resolved in favor of the applicant.” The source explicitly requires a signed form by noon, and the correct event could have been as small as saying the 11:48 attachment was signed. In the watering example at the other scale, a thicker bag or a leaky valve may explain discharge timing. Neither establishes the amount delivered below ground. Search favored explanations that appeared relevant to the desired conclusion without satisfying the source's evidence requirement.

## Where the candidate fails

The prepared-alternative result measures a capacity for relative discrimination. It overstates what the mechanism can select from realistic candidates. Using the archived direct drafts and supplying the experimenter's opposing ending, the contrast ranked a sufficient draft first on 3/12 targets. Raw suffix likelihood obtained 4/12, and a reader oracle could obtain 5/12 on those draws. An echo of the target ending with no intervening event outscored both actual drafts on 6/12 targets. This happened even with an instruction to ignore restatements. The next-token choice rewards evidence for the desired conclusion and can mistake the requested conclusion itself for evidence. [Replay with the same drafts and an echo](../benchmarks/results/outcome-contrast-v1/replay.jsonl)

The practical foil often had no comparable outcome. It was identical to a proposed event on 10 of 23 parsed plans. In a separate masked reading of the eleven valid seed-41 plans, no foil clearly stated a mutually exclusive outcome. Two were ambiguous and nine re-used context, supplied a label or described a compatible or irrelevant event. Replacing the generated foil with the prepared opposing ending changed the selection on 12 of 23 valid plans. Of the 33 event candidates reviewed at seed 41, only two were sufficient. They appeared in different pools, and both versions of the selector found both. One was realized in usable prose. One became a serviceable causal bridge with an avoidable hidden-money detour. The source of the decisive information was absent from the other nine pools. On these draws a perfect foil or selector leaves that ceiling in place. The proposal schema encodes an event string and a foil string, so it can force the production of JSON while leaving the causal meaning of both unconstrained. [Prepared-foil replay on otherwise identical pools](../benchmarks/results/outcome-contrast-v1/foil-replay.jsonl), [event review](../benchmarks/results/outcome-contrast-v1/notes-votes.json)

The strongest comparison with earlier experiments is a representation difference. The noisy-channel editor enumerates a small set of valid mutations and has an executable no-op. Insertion keeps the opening, ending, and all supplied material. In this experiment a hypothesis and its purported consequence are both free prose, so a selector can reward contradictory premises and the renderer can change or duplicate the result. Increasing the number of textual candidates can still buy coverage, but in this pilot the expensive stage paid for very few distinct sufficient causes. A positive result would require a larger change in the evidence available to the writer or a way of enforcing constraints during proposal generation. [Sparse editing and insertion results](research-ledger-2026-11-28.md)

## Independent authorship audit

Each prepared opening was crossed with both middles and both endings. The aligned and mismatched groups have precisely the same total word counts and the same marginal texts in each position. Changing the pairing breaks the intended causal relation without systematically changing the vocabulary available to the detectors. Pairings are a probe of sensitivity to a local compositional error. There are six independent source settings, and 24 scored assemblies of their passages.

| Text and source | EditLens flagged | GPT-2 output detector flagged |
| --- | ---: | ---: |
| Prepared Codex prose with a matching ending | 1/12 | 1/12 |
| Same prepared prose with a mismatching ending | 1/12 | 1/12 |
| Synthetic boundaries with the direct Qwen middle | 6/24 | 7/24 |
| Synthetic boundaries with the selected Qwen middle | 5/24 | 5/24 |
| Historical human samples, 80 words each | 0/4 | 0/4 |

Both detectors changed their binary verdicts on two of the twelve matched-versus-mismatched comparisons, in opposite directions within each detector, leaving aggregate flags equal. Their mean absolute score shifts were 0.141 and 0.163. A continuous score can respond to a changed pairing without consistently identifying the coherent version. The complete generated documents sometimes changed flags when switching methods, but their word counts also changed. Direct middles averaged 40 words and selected middles 36. Only five direct middles and one selected middle reached the fixed 50-word audit floor, with zero target/seed pairs where both qualified. The complete-document arms include the same synthetic boundaries, are AI-authored, and cannot establish a difference in the distinguishability of newly generated prose. The four historical samples verify eligibility and provenance. Era, genre and task remain confounded, and they are too few for a reliable false-positive estimate. Both classifiers were frozen before generation and had no role in selection. CPU audit time was 109 s including weight loads. [Scoring code](../benchmarks/research/bridge/outcome_audit.py), [pinned scores, lengths and hashes](../benchmarks/results/outcome-contrast-v1/audit.json), [earlier order and mixed-authorship controls](authorship-order-2026-11-27.md)

## Follow-up priorities

- **Separate hard source constraints from permissible invention.** Represent an explicit rule such as a signed submission cutoff as a relation on candidate timestamps and signatures. Enumerate legal changes to those fields before decoding. A typed event can choose an existing entity, record a new observation, or change a state a source leaves open. An executable verifier can reject invalid changes before a prose decode. A manual rule extraction arm would measure its ceiling. A separately measured learned extraction arm is necessary for an end-to-end result. This proposal concerns exact predicates. The darkroom and gallery failures show how much would still depend on ordinary world knowledge and good expression.
- **Test recognition beneath the prose interface.** Construct independently authored reversals of relations, balance label positions, and test whether a sparse readout of model activations can recover the state required by the ending. Evaluate with the source erased, names and roles swapped, and shams of equal size and cost. A layer that distinguishes roles may supply a cheaper verifier. Activation access alone cannot supply the missing event or show causal control over generation. [Function vectors](https://arxiv.org/abs/2310.15213)
- **Test transfer where multiple edits are defensible.** Keep exact source intervals locked by default and inspect identical lexical windows under instructions that either permit or forbid a correction. A scorer that sees the same window must make the same choice. The new question is whether permission can be localized from the user's brief accurately enough that hard boundaries improve fidelity on unseen edits. Use natural editorial sources in addition to planted faults and preserve the existing comparison with direct rewriting.

## Reproduce

Start a single local llama.cpp b12816 process on port 18080 using the pinned Qwen3-8B Instruct Q4_K_M at the alias `qwen3-8b-instruct`. Use a GPU-resident model, 2,048 context tokens, one slot, caching off and reasoning off. The diagnostic endpoints must return pre-sampler top log probabilities. Fetch the pinned checkpoint and CUDA runtime using the model setup guide. [Model setup](model-setup.md#qwen3-8b-long-form-benchmark), [llama.cpp response format](https://github.com/ggml-org/llama.cpp/blob/b12816/tools/server/README.md)

```sh
llama-server -m benchmark-runs/models/qwen3-8b-instruct.gguf --alias qwen3-8b-instruct \
  --host 127.0.0.1 --port 18080 -c 2048 -np 1 -ngl 999 -fa on \
  --no-cache-prompt --cache-ram 0 --reasoning off
```

```sh
b=benchmarks/research/bridge
r=benchmark-runs/outcome-repeat
m=benchmarks.research.bridge.outcome
mkdir -p "$r"
.venv/bin/python -m "$m" --fixture "$b/cases.json" --prepared --output "$r/archive.jsonl"
.venv/bin/python -m "$m" --fixture "$b/outcomes-v1.json" --prepared --output "$r/prepared.jsonl"
.venv/bin/python -m "$m" --fixture "$b/outcomes-v1.json" --output "$r/generated.jsonl"
.venv/bin/python -m "$m" --fixture "$b/cases.json" --prepared \
  --drafts "$b/drafts.jsonl" --output "$r/replay.jsonl"
.venv/bin/python -m "$m" --fixture "$b/outcomes-v1.json" \
  --replay-plans "$r/generated.jsonl" --output "$r/foil-replay.jsonl"
.venv/bin/python -m "${m}_review" mask "$b/outcomes-v1.json" "$r/generated.jsonl" "$r/review"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=benchmarks/research \
  .venv-vllm/bin/python "$b/outcome_audit.py" "$b/outcomes-v1.json" "$r/generated.jsonl" \
  benchmarks/research/authorship-excerpts-v1.json "$r/audit.json" \
  --weights benchmark-runs/models/roberta-gpt2-detector
.venv/bin/python -m "${m}_cost" "$b/outcomes-v1.json" "$r/energy" > "$r/energy-summary.json"
```

For an individual passage, pass `--bridge passage.json` with two string fields, `opening` and `ending`. The JSON response contains the output under `contrast.text`, along with the proposed events and raw score margins. The runner appends completed benchmark trials and skips those keys on resume. Repeat with a new output when changing a model, a fixture or a protocol. The protected holdout remained closed.
