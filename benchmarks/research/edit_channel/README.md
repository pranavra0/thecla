# Can a local model recognize a correction in context?

The experiment asks whether small-model next-token probabilities can select the correct spelling or agreement form from a finite set and abstain on clean text. The generated output is an algorithmic edit of a supplied source. The two previously published source fixtures and two newly written clean controls are research materials with no claim to independently verified human authorship. They are excluded from human detector controls.

## Frozen mechanism

At every eligible lexical token, propose its counterpart in the fixed table in `experiment.py`. For candidate word w, let L be up to 24 preceding whitespace-separated words, and R up to five following words with intervening punctuation. Score the original o and candidate c using the same raw pretrained model.

    delta = log P(c R | L) - log P(o R | L)
    accept when delta > 3 nats

The neutral first-word cue is “Document”. The left-only ablation sets R to empty. Each candidate starts at a stable whitespace boundary. The likelihood includes the actual number of subword tokens, with no length normalization. In a two-alternative noisy-channel interpretation, the threshold assigns prior odds of approximately 20:1 to retaining the source. It was selected before measuring results, without fitting a distribution of copyedit errors. It is a modeling assumption. The text likelihood alone can reward common wording or different token lengths.

Each token has at most one alternative and all intervals are disjoint. Evaluate decisions against the original document, then replace accepted intervals from right to left. The computational work is at most four short, bounded teacher-forced sequence evaluations per eligible site including the ablation. The scorer prefills both the left context and the tested suffix, returning summed log likelihood without sampling or autoregressive decoding. Equal windows can be shared. The implementation uses one loaded model and a bounded 512-token context, plus a linear-sized experiment archive. It does not share KV state across distinct records. The reported 418 record costs include clean controls and both arms; a served document would use only its chosen arm and document. Kernighan, Church and Gale separated a language prior from an explicit error channel. Golding and Schabes tested which valid word in a confusion set is supported by context. Here a fixed retention penalty stands in for the error channel, and a quantized language model supplies the contextual distribution. The research question concerns the accuracy and cost of replacing free generation with this established family of decision rules on Thecla’s edits. [Kernighan et al.](https://aclanthology.org/C90-2036/), [Golding and Schabes](https://aclanthology.org/P96-1010/)

## Design and readout

The two source documents, their public corrections and earlier direct and span-patch outputs were available before the candidate table was written. This is a development probe. The proposal function scans source text alone. Given the public keys, the dictionary reaches two of four defects in the pump log and four of five in the linen room. Punctuation repairs and productive verb inflection sit outside this table. This ceiling isolates selection on a tractable candidate set. The clean copies of each fixture probe inappropriate interventions under matched topic and wording. The two fresh clean texts expose additional false positives on a different note and label. Their lexical choices were designed to exercise alternatives. None is a protected holdout.

Count a hit when one proposed replacement alone yields exactly one published correction. Report hits over all nine planted faults and over six reachable faults, with extra edits separately. On clean controls report changed sites over all eligible sites. Public keys may omit valid stylistic alternatives, so any extra edit on a damaged document also merits direct inspection. Unchanged source spans remain byte-for-byte identical. No pretrained writer was instructed to generate a reference and no new human panel was recruited for this screen.

## Reproduction

Build the scorer from the repository root with the bridge build script. Supply a new output filename and the bundled loader with the desired local GGUF. To inspect the workload without using a GPU, omit the last two arguments.

```sh
bash benchmarks/research/bridge/build-scorer.sh
python3 benchmarks/research/edit_channel/experiment.py \
  benchmark-runs/edit-channel/base.json \
  benchmarks/research/bridge/run-scorer.sh benchmark-runs/models/qwen3-8b-base.gguf
```

The sensitivity readout reuses these scores at 0, 1, 2, 3, 4 and 6 nats. Three remains the primary threshold. Run `python3 benchmarks/research/edit_channel/sensitivity.py benchmark-runs/edit-channel/base.json` to print per-document counts and costs.

The JSON archive records each scored continuation, prefix, elapsed scorer time and token count as well as per-document outputs, corrections and substitutions. Compare against the cached copyedit generation arms in the [diagnosis](../../../docs/research-diagnosis-2026-11-27.md). Their seed and decode temperatures do not apply to teacher-forced scoring.

## Results and version history

On the two earlier public texts the lexical editor fixed all six faults its table could propose (6/9 overall) and introduced no changes outside the key. It left both restored versions and two additional clean controls intact. At a zero retention penalty the left-only ablation introduced extras. The full benchmark took 16.83 s of scorer time across 418 distinct requests including both arms and controls. Per-document sums for the two damaged texts give 6.91 s with right context and 5.49 s left-only, excluding load. On the same two texts the existing Qwen span-patch writer fixed 7/9. The bounded search misses the two fused sentences and an inflection outside its table. [Original observations](base-results.json)

The fresh public development fixture contains six damaged texts with eleven intended changes, their six restored equivalents, and four clean stress cases involving quotation, dialogue, medical word choice, and the subjunctive. Codex authored these materials with the lexical table visible. The clean and damaged versions are paired. The table and 3-nat threshold stayed fixed. A proposal bug in the first implementation concerned title casing of contractions. The alternative for sentence-initial “Your” became “You'Re” and “Its” became “It'S”. This defect also prevented the correct capitalized contractions from being recognized as source tokens. The v2 implementation preserves initial capitalization without title-casing the rest of the word. This revision was made after inspecting failures. Its results are post-fix development measurements. V1 result files have no `legacy_case` field. Pass `--legacy-case` to replay them.

| System on the fresh fixture | Exact target substitutions / 11 | Extra changed regions | Entire document exactly matches reference / 16 |
| --- | ---: | ---: | ---: |
| Direct Qwen3-8B Instruct, seed 41 | 9 | 9 | 8 |
| Instruct raw likelihood, v1, with right context | 9 | 4 | 10 |
| Base raw likelihood, v1, left only | 7 | 4 | 9 |
| Base raw likelihood, v1, with right context | 9 | 0 | 14 |
| Base raw likelihood, v2, left only | 7 | 4 | 9 |
| Base raw likelihood, v2, with right context | 11 | 0 | 16 |

Direct generation's “You are asked” is a valid repair with different wording from the keyed contraction. Several extras are optional commas. One changes “We walked farther then I remembered” into two sentences, changing a comparison with the speaker's memory into a succession of events. The v1 instruct scorer regularized deliberately quoted speech and proposed “effect” for the clinical noun “affect.” The base scorer with identical v1 proposals and right context kept both. Right context therefore contributes evidence beyond a smaller edit budget, and the two Qwen checkpoints use it differently. [Fresh cases](fresh.json), [direct drafts](fresh-direct.jsonl), [base v1](fresh-results.json), [instruct v1](fresh-instruct-results.json), [base v2](fresh-base-v2.json)

Serving each document individually while keeping the model resident cost 10.23 s in aggregate for base v2 versus 14.30 s for direct instruct. The first requests take 5.16 and 5.13 s respectively, including loading. Subsequent document times sum to 5.07 and 9.17 s. Timing excludes inter-document cooling and includes the serving protocol each arm really used. The v2 editor evaluated 2,711 token positions in repeated short prefills and sampled zero tokens. Direct chat used 1,234 prompt and 508 completion tokens. The different checkpoint and runtime prevent a clean attribution of the speed gap to editing alone. The same-checkpoint instruct v1 served run took 7.94 s and matched 10 documents. One run per configuration supplies no latency confidence interval. [Base v2 served outputs](fresh-base-served-v2.jsonl), [instruct v1 served outputs](fresh-served.jsonl)

To edit a UTF-8 document, the research CLI reads it verbatim and writes the result to standard output. Its fixed vocabulary and limited context bound the kinds of instructions it can honor. For example, an instruction to preserve a quotation more than 24 words upstream can fall outside its scoring window. Arbitrary semantic rewrites and free composition still use Thecla's existing interface.

```sh
d=benchmarks/research/edit_channel
b=benchmarks/research/bridge
python3 "$d/edit.py" --document my-document.txt "$b/run-scorer.sh" benchmark-runs/models/qwen3-8b-base.gguf
python3 "$d/experiment.py" --fixture "$d/fresh.json" benchmark-runs/copy-repeat.json "$b/run-scorer.sh" benchmark-runs/models/qwen3-8b-base.gguf
python3 "$d/sensitivity.py" --fixture "$d/fresh.json" "$d/fresh-base-v2.json"
```
