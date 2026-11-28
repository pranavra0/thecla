# Can a detector see a change in discourse order?

We tested a necessary distinction for Thecla's writing experiments. A model can recognize familiar word choice while missing an explanation whose steps appear in the wrong order. We compared two signals on the same passages with the same words before and after an intervention on order.

## Fixed protocol

The inputs are the raw Qwen3-8B base completions, Qwen3-8B instruction-tuned chat completions, and four attributed human controls from the archived seed-41 long-form experiment. Each of four domains contributes one document from each group. We used the first 128 whitespace-delimited words and the 128 words starting at floor((document length − 128)/2). Both conditions flatten whitespace. We split at sentence-final punctuation followed by whitespace, optionally after a closing quote. The intervention reverses the interior spans while leaving the first and last spans in place. This retains the word multiset, number of words, opening, ending and punctuation within each span. A span can be a list number, abbreviation or fragment. The test estimates sensitivity to this particular change in order. It cannot isolate semantic coherence from every other dependency affected by the new adjacencies.

We scored both forms with two frozen CPU models. EditLens supplies a document-independent classifier score, the normalized expected bucket under the repository's lowercase protocol. We retained the repository's 0.5 cutoff. Qwen2.5-0.5B base supplies mean next-token negative log likelihood in nats. This second measurement asks whether a small causal model prefers the observed ordering of the same material. Its training objective and relationship to the Qwen writer family limit any interpretation as an authorship test. There was one independent authorship classifier, and neither its scores nor the base model selected the excerpts.

## Measured results

Reversing the interior spans increased base-model loss on **23 of 24** passages. EditLens changed **none of its 24 binary classifications** at the fixed cutoff. Its continuous scores did respond, with an average absolute movement of 0.046. The detector called all eight historical excerpts human and flagged twelve of the sixteen generated excerpts in their original order.

| Source group | Original mean NLL | Reversal minus original NLL | Original order preferred by base LM | Original mean EditLens | Reversal minus original EditLens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical human | 3.288 | +0.101 | 8/8 | 0.031 | −0.002 |
| Qwen3-8B raw | 2.561 | +0.343 | 8/8 | 0.695 | −0.086 |
| Qwen3-8B instruct | 2.429 | +0.377 | 7/8 | 0.873 | −0.024 |

The instruction-tuned science explainer introduces a material comparison, explains heat transfer, then distinguishes metal and wood. Reversal puts “Others, like wood, are slower” immediately after a question about a bench. The comparison loses its referent. Base-model loss went from 2.314 to 2.821 nats per token. EditLens went from 0.9961 to 0.9951. The one exception for the base model was a memo opening with only two interior spans to exchange. Their reversal improved loss by 0.014 nats per token. Boundary detection can split numbered lists and abbreviations.

The result supports using a small predictive model as a cheap positive control for recognizing gross discourse corruption. The experiment gives the model the original text and a foil with exactly the same words. It cannot establish whether the model can invent the underlying ideas or prefer a subtler revision. Reversal alters many neighboring sentence pairs. Either local transitions or longer context can explain the signal. At the document level, the archived judge's ratings also diverge from detector classifications. It gave both the flagged raw night-operator story and the unflagged raw shuttle memo 3/5. Those judge scores serve as observations of that judge's behavior. [Archived trials](../benchmarks/results/qwen3-8b-2026-11-27.json)

Within each genre and location, EditLens scored each model passage higher than the corresponding historical passage in all 16 comparisons. The base LM also assigned higher loss to the historical passage in all 16. Era, topic, formatting, model family, and brief differ across sources. The perturbation can identify a response to order within an excerpt, whereas comparisons across sources cannot isolate a cause of authorship distinguishability. Equal word count also leaves the perturbation dose unequal. Historical passages averaged 4.1 movable spans, raw passages 8.1, and instruct passages 7.4. Across the 24 windows the number of movable spans correlated with the loss increase (descriptive Pearson r = 0.61). A larger penalty on generated text cannot establish stereotyped discourse. The two windows from a document and the two machine profiles sharing a brief are dependent. This pilot supplies no population error rates, independent holdout, contemporary matched controls, or evidence of increased writing quality.

The score run took 197.6 seconds including model loads on the CPU host. PyTorch used two intra-op threads and FP32, with CUDA disabled. The process reached at least 3.59 GiB resident memory based on its Linux high-water mark during inference. Audit cost is separate from generation cost.

## Provenance

The scored fixture includes two excerpts per document, the original full-text SHA-256, source, profile, location, author or model, and seed where applicable. Programmatic reorderings retain their source label and have a separate treatment field. The generated excerpts include echoed instructions and Markdown where these occurred in the original. No editorial cleaning was applied. The original human works date from 1861 to 1945. For Dickens and Faraday, all sixteen successive eight-word groups in each excerpt appear in a separate Gutenberg transcription after case and punctuation normalization. The opening and center of Bly's and Bush's excerpts can also be checked against published texts. Bly's center falls in the description of her pseudonym and Bush's center in his discussion of employment. [Dickens transcription](https://github.com/GITenberg/Three-Ghost-Stories_1289/blob/master/1289-0.txt), [Faraday transcription](https://github.com/GITenberg/The-Chemical-History-of-a-Candle_14474/blob/master/14474.txt), [Bly text](https://web.english.upenn.edu/~cavitch/pdf-library/Bly_TenDays.pdf), [Bush report](https://emend.press/endless.html)

## Reproduction

From the repository root with both model revisions cached in the existing CPU-capable Transformers environment, run

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  .venv-vllm/bin/python benchmarks/research/authorship_order.py \
  benchmarks/research/authorship-excerpts-v1.json /tmp/authorship-order-v1.json
```

The runner records the weight revisions, per-passage scores and treatment text hashes. Elapsed time includes loading and both scoring passes after imports. [Excerpt fixture](../benchmarks/research/authorship-excerpts-v1.json), [scoring code](../benchmarks/research/authorship_order.py), [measured results](../benchmarks/results/authorship-order-v1.json)

## Follow-up on November 28

We repeated the order comparison with an independent GPT-2-output detector. The frozen RoBERTa-base checkpoint was trained on GPT-2 1.5B outputs and WebText. Its 0.5 “Fake” cutoff flagged 7/16 original Qwen windows and 0/8 original historical windows. One raw Qwen window changed from flagged to unflagged after reversal. The other 23 retained their classification. EditLens flagged 12/16 original Qwen windows and changed no verdicts. Training-family and era mismatch, two windows per document, and the small sample restrict interpretation. Both classifiers miss some known-generated originals, and their responses to degraded discourse give little reason to use either to select an edit. The CPU replication took 21.6 s including load from local storage. [Model card](https://huggingface.co/openai-community/roberta-base-openai-detector), [scoring protocol](../benchmarks/research/authorship_transfer.py), [second detector scores](../benchmarks/results/authorship-gpt2-order-v1.json)

A separate ablation fed Qwen2.5-0.5B only one preceding span when scoring each following span. Both the full model and this adjacent-pair approximation preferred the original over a reversal on 23/24 windows. For swapping just the two central neighboring spans, the figures were 23/24 and 20/24 respectively. Detecting large perturbations admits a largely local solution. The more demanding test of choosing among every permissible ordering is in the [research ledger](research-ledger-2026-11-28.md). [Transition-memory scores](../benchmarks/results/authorship-local-order-v1.json), [runner](../benchmarks/research/authorship_local_order.py)

## Human opening, model continuation

We split each of the eight historical windows at exactly 64 whitespace-delimited words. Qwen3-8B Base received the unframed opening, at temperature 0.8, top-p 0.95 and two seeds. We retained the complete raw generation for provenance and scored the first 64 words. All 16 generations were long enough. Each generated suffix was classified alone, and again with the identical human opening attached. The original historical suffix and the complete 128-word original serve as matched controls. Whitespace was normalized, including the join between spans, so an output starting with punctuation can have a space before that punctuation. The controls and mixed documents have equal length within their respective arms. The suffix-to-whole comparison changes length as well as composition.

| Scored material | Count | EditLens flagged | GPT-2 detector flagged |
| --- | ---: | ---: | ---: |
| Historical suffix, 64 words | 8 | 0 | 0 |
| Historical whole, 128 words | 8 | 0 | 0 |
| Model continuation alone, 64 words | 16 | 0 | 15 |
| Mixed historical opening and model continuation, 128 words | 16 | 0 | 6 |

The GPT-2 detector crossed the 0.5 cutoff on nine paired documents when the historical prefix was included. The underlying generated words in each comparison were identical. EditLens's mean classifier score was 0.069 on generated suffixes and 0.041 on mixed documents. Its mean on historical suffixes was 0.042. These observations concern two specific checkpoints on four works. Repeated seeds and excerpts from the same works are dependent. Under the two protocols the same known model suffixes yield sharply different conclusions about distinguishability. A mixed document has two documented sources irrespective of either classifier's output.

Consider Faraday's passage on miners' candles. The historical continuation gives the small candles' counts per pound, then describes safety lamps. One generated suffix takes “candles made of this” into “wood” and invents an etymology for the wood involving barrels of miners' candles. The generated text sounds like a lecture but introduces claims unsupported by the source. EditLens flagged none of the generated suffixes in this collection. The longest contiguous match to the corresponding historical continuation was two to four case-folded whitespace tokens across the 16 outputs. This check addresses direct continuation copying at that location. It cannot rule out pretraining exposure or copying from elsewhere.

The GPU used 1,206 prompt and 2,880 generated tokens across 16 calls, taking 48.12 s including initial load. The two-classifier CPU audit took 67.26 s after the weights were available locally. The 180-token generation ceiling was charged in full despite the 64-word analysis boundary. [Source and model spans](../benchmarks/results/mixed-continuations-v1.jsonl), [paired classifications](../benchmarks/results/mixed-detectors-v1.json), [generation](../benchmarks/research/mixed_continue.py), [audit code](../benchmarks/research/mixed_audit.py)

With the local router serving the base checkpoint and the two detector revisions available, the following commands reproduce this protocol. For the standalone GPT-2 detector audit on the order intervention, substitute `authorship_transfer.py` and its excerpt fixture for the second command.

```sh
r=benchmarks/research
PYTHONPATH=. .venv/bin/python "$r/mixed_continue.py" "$r/authorship-excerpts-v1.json" benchmark-runs/mixed-repeat.jsonl
CUDA_VISIBLE_DEVICES='' .venv-vllm/bin/python "$r/mixed_audit.py" benchmark-runs/mixed-repeat.jsonl benchmark-runs/mixed-repeat-audit.json
```
