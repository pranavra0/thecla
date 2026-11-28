# Can a plausible ending select the sentence that causes it?

We held the opening and proposed middle fixed and changed only the supplied ending. A successful selector should change its choice when the ending requires a different event. In the six prose cases the Qwen3-8B base model always preferred the same middle for both incompatible endings. In six controlled settings with arbitrary rules it reacted to every change of the rule or ending. The same checkpoint thus contains evidence for contextual binding that is hard to recover from the likelihood of a literary or explanatory continuation. This experiment establishes a difference between two collections. It does not identify a single feature of prose responsible for it.

## Intervention and cost

For opening A, candidates B₁ and B₂ and supplied ending E, choose the candidate maximizing log P(E | A, Bᵢ). The score sums all suffix-token log probabilities using the raw document as context. Each candidate gets one prefill and no sampled decoding. The vocabulary is normalized at every scored suffix token. The executable clears the KV cache between queries, checks tokenization across the boundary and uses one resident GGUF. For k proposals of sequence length n the implementation processes O(kn) token positions and O(kn²) cumulative attention work with ordinary dense attention. It needs one context cache plus the logits for scored positions. It also needs an actual ending and a proposal source. Neither exists automatically for an open brief. Future-conditioned generation, narrative interpolation and reranking precede this experiment. The contribution here is the paired reversal test and its result. [DeLorean](https://aclanthology.org/2020.emnlp-main.58/), [Narrative interpolation](https://arxiv.org/abs/2008.07466), [scorer](../benchmarks/research/bridge/suffix_score.cpp)

The binding test permuted the meanings of two arbitrary marks, names, places or devices. Every problem has two rules, two middle actions and two possible endings. For each rule and ending the selector must choose the action. An opening-insensitive selector can obtain at most 12/24. The prose test has two prepared middles and two endings per opening. These alternatives were constructed for diagnosis by Codex. In the practical arm Qwen3-8B Instruct wrote two independent candidate middles for each requested ending at seeds 41 and 42. Both saw the opening and that ending. Total generation cost for the 24 candidates was 2,342 prefill and 975 decoded tokens over 72.5 s of request time, including 52.9 s on the first cold request. Ranking two candidates pays for both drafts. [Fixtures, raw drafts, probabilities and reader decisions](../benchmarks/research/bridge/)

| Raw document scorer, Q4_K_M | Rule-bound actions | Prepared prose choices | Both endings correct in a case | Sufficient selected draft | Reader's preferred draft, excluding two ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B Base | 24/24 | 6/12 | 0/6 | 4/12 | 5/10 |
| Qwen3-8B Instruct | 23/24 | 6/12 | 1/6 | 4/12 | 5/10 |
| Gemma 3 4B IT | 17/24 | 6/12 | 1/6 | 4/12 | 5/10 |

All three scorers use raw text, without chat formatting. Each evaluation ran 120 records including deliberately mismatched diagnostic combinations. The accumulated scoring times were 8.26, 8.13 and 10.28 s respectively, excluding model load. Cross-checkpoint likelihood magnitudes are not comparable. The Qwen contrast holds serving format constant, while checkpoints differ in all training differences between their releases. The collections are small, purposely constructed and dependent within a case.

## Reading an actual failure

In the May circular one direct draft says the mail will go to the previous address and then repeats the supplied assurance that this issue will arrive at the new address. The Qwen base scorer preferred this to the other, also defective draft by about 21.7 nats. Repetition can make the target words predictable while leaving their assertion contradictory. In the sensor case, the two seeds produced identical text for each ending. On the negative ending both introduce north and south vents, and neither supplies the missing east reading. Spending more on selecting between these two samples cannot fix that omission.

Across both darkroom endings and both seeds, every direct middle begins with Nina turning and expecting someone. The drafts vary the visitor from a ghost to a janitor to her mother, or leave the room empty. In all four kiln drafts the first action is placing the cups in the kiln. The alternatives vary the packaging, sound of the door and description of the heat. These are examples where changing characters or wording supplies little diversity in the decision needed by the ending. Four draws per setting cannot estimate the frequency of those choices in the larger model distribution.

One Codex reader saw anonymized, randomized pairs, opening and ending, with neither generated seeds, prepared alternatives nor scorer outputs visible. The reader marked 7 of 24 individual drafts sufficient. Direct seed 41 delivered 3/12 sufficient middles, seed 42 delivered 4/12, and an oracle with both drafts and that reader's labels could deliver 5/12. On the remaining seven targets the bottleneck was already present in the proposal pool. This ceiling applies to these draws and this reader. [Locked judgments and reasons](../benchmarks/research/bridge/reading.json)

Two adaptive follow-ups scored the log odds of “Yes” versus “No” on the same Qwen base model. The generic question asks whether the passage supplies a coherent reason for the literal continuation. It chose 9/12 prepared middles and both endings on three of six cases. The other question was written separately for each case by the experimenter, with an explicit polarity map supplied to the selector. It obtained 8/12, correctly pairing both endings on four cases. On generated candidates both readouts still selected only 4/12 sufficient drafts. Handwriting the fact query is an oracle intervention. Success on prepared alternatives overstated the practical gain from selection.

## Reproduction

Use the pinned local llama.cpp installation described in the [model setup](model-setup.md). The scorer build downloads headers for b12816 and uses the existing release libraries. Generation requires the local single-slot router. Release its resident model before running the standalone scorer on the 8 GiB device. To repeat a scoring arm, substitute another pinned GGUF for the final argument.

```sh
b=benchmarks/research/bridge
bash "$b/build-scorer.sh"
PYTHONPATH=. .venv/bin/python "$b/generate.py" benchmark-runs/bridge-drafts.jsonl
python3 "$b/score.py" "$b/drafts.jsonl" benchmark-runs/bridge-score.json "$b/run-scorer.sh" benchmark-runs/models/qwen3-8b-base.gguf
python3 "$b/probe.py" "$b/drafts.jsonl" benchmark-runs/bridge-probe.json "$b/run-scorer.sh" benchmark-runs/models/qwen3-8b-base.gguf
python3 "$b/summarize.py"
```

## Invention versus realization

A further intervention supplied one event that would make the ending possible. For the kiln case, knowing the cups changed places and lost their identifying marks gives the writer a concrete reason the potter cannot identify the blue trial. The control arm received a true-to-setting incidental detail, such as the cups having been made from the same clay. These facts were constructed by the experimenter after examining the original cases. Each was attached in the same position in the original prompt, without changing the writer, sampling settings, seed 41, or output ceiling. The causal and incidental arms used 1,394 and 1,387 prompt tokens across twelve requests, respectively, and decoded 451 and 558 tokens. This control matches the instruction format and nearly matches aggregate input size. It cannot distinguish every effect of specificity from supplying the solution.

| Information available to the writer | Middles judged causally sufficient |
| --- | ---: |
| Opening and ending, direct seed 41 | 3/12 |
| Same brief plus an incidental fact | 3/12 |
| Same brief plus a sufficient event supplied by the experimenter | 9/12 |

The same Codex reader graded all 36 texts individually in randomized order with identities withheld until the ratings were locked. The reader had previously seen the direct passages. Some drafts echoed writer instructions, making their condition partly recognizable. The rating concerns whether the causal link appears in the delivered prose. For example, one kiln output simply copied the experimenter's entire event sentence. Another described cups placed evenly in a kiln and omitted how the identifiers would survive firing despite having been given that fact. The first earns a sufficiency pass and offers little evidence of expressive invention. The second identifies a remaining realization failure even when the material is supplied.

This intervention separates a potentially valuable research target from another expensive editing loop. A causal event in context raised the observed ceiling far beyond choosing between two direct drafts. Discovering an event that is apt, surprising and faithful to a new brief remains the computational problem. An engine that receives these hand-written events would be oracle-assisted. [Fact pairs](../benchmarks/research/bridge/event-facts.json), [generation protocol](../benchmarks/research/bridge/event_oracle.py), [outputs](../benchmarks/research/bridge/event-results.jsonl), [locked readings](../benchmarks/research/bridge/event-reading.json)
