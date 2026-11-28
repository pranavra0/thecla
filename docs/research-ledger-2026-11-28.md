# Thecla research ledger, November 28, 2026

**The strongest practical result is sparse copyediting.** An 8B base model corrected eleven planted faults and preserved all ten clean documents on a short, public development screen. The strongest compositional result is narrower. A 0.5B model can arrange supplied sentences more economically by searching insertion positions. The major failure is original invention. On seven of twelve bridge-writing targets, neither of two direct drafts supplied a sufficient causal middle according to the masked development reader. A supplied causal event raised the one-call writer from 3/12 sufficient middles to 9/12. A similarly sized incidental detail left it at 3/12. Improving selection alone cannot fix those draws.

All inference ran on the laptop. The new classifiers, scores, fixtures, raw generations and executable research branches are linked below. Direct chat remains the general writing baseline. The private holdout was kept closed. No new model was trained. The historical excerpts may be present in pretraining, and all new synthetic test materials have disclosed model-assisted provenance.

## Sparse edits

The new editor enumerates reversible word substitutions in a fixed eleven-pair table, scores the alternative plus five words of right context against the original, and retains the original unless the improvement exceeds three nats. The original two long copyedits exposed a proposal ceiling of 6/9 and the base model accepted all six. The earlier span-patch editor reached 7/9 on those texts. The new editor's coverage is narrower but the mechanism gives a direct measurement of selection quality and a byte-for-byte preservation guarantee outside accepted intervals. Neither editor is best across the two experiments.

On six new damaged documents and ten paired or adversarial clean documents, the direct writer exactly reproduced eight of sixteen references. The original base-model lexical implementation reproduced fourteen. A casing fix motivated by its two misses brought the result to sixteen. Fifteen warm documents took 5.07 s for the corrected base editor and 9.17 s for the direct instruct writer, on the same GPU with different runtimes. The matched instruct-score arm also matters. With the original proposal code it regularized the quoted line “The boats is late” and changed clinical “affect” to “effect”. Limiting the editable surface alone did not guarantee editorial restraint.

The eleven alternatives were chosen with the original public error classes visible. The fresh cases were designed to exercise the table. Outcomes measure exact repairs and abstention on those cases. The untouched clean sources include paired copies of the damaged sources, so treating sixteen documents as sixteen independent successful replications would overstate the evidence. The screen has no estimate of prevalence-weighted recall in real writing. [Algorithm, practical CLI, results and reproduction](../benchmarks/research/edit_channel/README.md)

A 500 ms GPU board-power trace covers two standalone scorer batches including model load. The 120-record Qwen base bridge batch used an estimated 0.386 Wh, reaching 5,045 MiB and 69 °C. The 418-record original editing batch used 0.593 Wh, reaching 5,041 MiB and 77 °C. These are trapezoidal board-energy estimates for the full diagnostic batches. CPU consumption, cooling, and per-method energy for the live comparisons were unmeasured. [Raw telemetry](../benchmarks/results/score-telemetry-v1.json)

## Ordering supplied material

Each problem locks an opening and an ending and supplies two to four middle spans in shuffled order. Generate no new words. The objective for a complete permutation is its log probability under Qwen2.5-0.5B FP16 given the opening, including the fixed ending. The reference ordering remains hidden from each search. Exact reconstruction uses the resulting span text, so two indistinguishable repetitions count as the same output. Source order can contain poor writing. Recovering it measures reconstruction only.

The first collection contains 24 windows from twelve documents, including four historical works. Exact search over every full permutation recovered the source order in 18/24. Searching all permutations under adjacent-pair scores recovered 12/24. Random ordering has an expected 2.42 exact matches for these window sizes. Longer context adds discrimination after gross reversals have already become easy. In one scene the local objective moved “I shook my head” inside a dialogue exchange, between the speaker's refusal and Claire's reply. The full-context model restored its position before the refusal. Conversely, there are six windows on which maximizing full likelihood changes an intact source. An unsupervised optimizer with permission to rearrange every paragraph would make those changes too. [Exhaustive oracle and passages](../benchmarks/results/order-search-v1.json)

We tested three ways to avoid factorial search while retaining the same complete-document objective.

- **Append spans.** Maintain a beam of partial prefixes. Raw log probability favors adding a short or commonplace span early. One ablation divides by the number of added tokens only during pruning. A second subtracts each included span's log probability after a neutral end-of-text token. A third uses the actual opening as its baseline and leaves the first step raw to avoid ties. Subtracting any fixed per-span cost from a complete arrangement changes every complete score by the same constant. It can change which paths survive before completion. This is closely related to future-cost heuristics for word ordering. [Schmaltz et al.](https://arxiv.org/abs/1604.08633)
- **Insert spans.** Draw one arrival order for the supplied material. At step j, insert the jth span into every possible position in every surviving arrangement. Keep the best two. Every competitor at that step contains the same spans and has the same token count in this representation. Score the ending on the last step. An ablation includes it at every step. This changes the search space exposed to pruning. It needs no learned insertion model. Span ordering and insertion operations have extensive prior art. [Lapata](https://doi.org/10.3115/1075096.1075165), [sentence ordering as asymmetric TSP](https://aclanthology.org/2021.inlg-1.13/), [Insertion Transformer](https://proceedings.mlr.press/v97/stern19a.html)
- **Enumerate full arrangements.** With m movable spans this costs m! complete evaluations. Insertion with beam width b scores O(bm²) partial arrangements. Without KV sharing, bounded span length gives O(bm³) scored token positions across the search. Attention work per prefill also grows with sequence length. The live insertion routine batches up to four sequences at once and keeps only the current beam for selection. The exhaustive diagnostic runner separately retains all scores. The FP16 four-span exhaustive run used a peak of 1.32 GiB of PyTorch-allocated GPU memory. No scaling experiment beyond four movable spans has been run. [Beam ablations](../benchmarks/research/order_beam.py), [insertion search](../benchmarks/research/order_insert.py), [live runner](../benchmarks/research/order_served.py)

| Width-two search | Archive, correct / 24 | Public transfer collection, correct / 14 |
| --- | ---: | ---: |
| Raw append | 6 | 3 |
| Token-normalized append | 12 | 3 |
| Neutral-reference append | 9 | 5 |
| Opening-reference append | 7 | 3 |
| Insertion, ending scored on completion | 16–17 | 10–11 |
| Insertion, ending scored throughout | 16–18 | 9–10 |
| Exhaustive full-document reference | 18 | 11 |

The insertion ranges use arrival seeds 41 through 44. Four seeds on the same documents are repeated measurements. Width controls the number of survivors, not the number or length of prefills. The 14 transfer texts are all direct Qwen outputs from the earlier public editorial pilot, one window per brief. They contributed no passages to the first collection. They are familiar public development data and share a writer family. Two spans in the room-change item both read “to 1 p.m.”. Index-only scoring would mark an identical text incorrect. The raw indices and scores are preserved. [Transfer inputs](../benchmarks/research/order-transfer.json), [append results](../benchmarks/results/order-beam-transfer.json), [insertion results](../benchmarks/results/order-insert-transfer.json)

For the live width-two comparison we interleaved methods on the 14 transfer items with seed 41. Insertion issued 166 candidate evaluations, used 15,950 unpadded token positions and took 3.58 s. Enumeration issued 234, used 27,238 positions and took 4.92 s. Insertion reconstructed 10/14 texts and enumeration 11/14. These times cover the forward passes and search on a resident GPU after tokenization. The first method also pays the first-call warmup. There was one timing run, with no latency interval. The replayed insertion results match the live results on these items. No extra drafts or external judge enter the operating algorithm. [Measured per-document costs](../benchmarks/results/order-served-transfer.jsonl)

## Composition and authorship

The cross-checkpoint bridge study isolates three questions: whether a model can use a reversible source rule, whether it can recognize a prepared literary consequence, and whether it produced a sufficient alternative worth choosing. All three scorers achieved 6/12 on prepared narrative and nonfiction middles despite markedly different success on explicit bindings. The direct-generation oracle ceiling was only 5/12. A suffix-likelihood editor can prefer a draft that repeats a contradictory ending almost verbatim. [Bridge experiments, controls and readings](bridge-recognition-2026-11-28.md)

On archived matched-length excerpts, the small causal model preferred the original interior order on 23/24 windows. Reversal flipped zero EditLens verdicts and one verdict from a detector trained on GPT-2. In a second test, EditLens flagged zero of 16 known generated continuations of historical openings, while the GPT-2 detector flagged 15. Attaching the 64-word historical openings to the unchanged 64-word model suffixes reduced the latter count to six. These observations separate discourse damage from a change in an authorship classifier. Neither gives evidence that any proposed mechanism produces exceptional prose or human-equivalent distributions. [Authorship controls, errors and provenance](authorship-order-2026-11-27.md)

## Competing outcomes as a selection signal

The new branch scores short events against mutually exclusive endings using position-counterbalanced next-token log odds. With prepared middles and endings it recovered 10/12 choices on each of an archived and a fresh collection. With its own proposals on the fresh cases it matched direct chat on causal sufficiency (6/24) and produced three usable middles versus one in a single masked Codex reading. Request time rose from 0.75 to 3.49 s. A warm reproduction estimated 67 versus 414 J of GPU board energy per output. At seed 41 the two selectors with generated and prepared foils both found the only two sufficient events in eleven readable proposal pools. The gain in discrimination with prepared examples failed to transfer to actual drafts or to create a useful proposal distribution. The branch remains runnable for fixed-boundary infilling and diagnostic replay. [Algorithm, outputs, costs, review and two-detector audit](outcome-contrast-2026-11-28.md)

## Resuming the experiments

The default frontend and application route still provide one natural-language interface. The experimental CLI can accept a UTF-8 source for lexical editing or a JSON array for ordering, consisting of the opening, shuffled movable spans and the ending. Each invocation below uses the cached 0.5B checkpoint in the GPU-capable environment. Archive filenames in the repository hold the original runs. Write repeats to a separate directory.

```sh
r=benchmarks/research
mkdir -p benchmark-runs/order-repeat
HF_HUB_OFFLINE=1 .venv-vllm/bin/python "$r/order_served.py" --passage passage.json
for variant in search beam insert; do
  HF_HUB_OFFLINE=1 .venv-vllm/bin/python "$r/order_$variant.py" \
    "$r/authorship-excerpts-v1.json" "benchmark-runs/order-repeat/$variant.json"
done
HF_HUB_OFFLINE=1 .venv-vllm/bin/python "$r/order_served.py" --fixture "$r/order-transfer.json"
```

## Research frontier

1. **Make source relations executable before searching events.** The causal-fact intervention raised sufficiency to 9/12, and the competing-outcome experiment returned very few sufficient proposals. Begin with source rules that have checkable inputs and outcomes. Compare edits of typed source-preserving states with free-text event generation under measured time budgets. Use deliberately reversed and omitted relations and retain a typed oracle as a diagnostic. Track extraction, proposal coverage, realization and prose separately.
2. **Test permission to edit.** Present the same local word window in two documents. In one it quotes a faulty original verbatim. In the other the user wants it corrected. The lexical model receives identical inputs and must make identical decisions. A source-addressed permission or scope model would have to resolve this before local likelihood can help. Measure separately on independently sourced texts with real errors and rare protected constructions.
3. **Test when arranging known material helps a writer.** A sentence-order benchmark supplies all ideas, exact wording and both boundaries. The next transfer should retain an author's real notes but remove those oracle advantages incrementally. Compare insertion with append at matched wall time, count missing or inverted facts, and ask blinded readers whether any order actually improves the text. Measure edit distance from an intact draft before enabling automatic reordering.
4. **Preserve authorship as an independent measurement.** Expand beyond historical controls using consented contemporary texts matched by task and length. Keep actual provenance and hold classifier settings fixed before new generations. A claim about a joint quality and distributional gain requires paired evidence on both. Detector-guided selection would compromise that test.

[Initial diagnosis and reanalysis](research-diagnosis-2026-11-27.md), [literature synthesis and competing mechanisms](research-literature-2026-11-27.md)
