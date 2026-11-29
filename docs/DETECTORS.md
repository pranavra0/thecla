# Detector robustness evaluation

This is a research suite for measuring detector behavior on a labeled corpus. It is not a detector, authorship verifier, or component of Thecla's writing workflow. A score records a detector’s output on a particular text at a particular time. Authorship labels come from documented provenance. Do not use these measurements to accuse or penalize an individual.

## Scope and current integrations

`evaluation/detectors.py` evaluates **already recorded** probabilities locally. It does not call third-party services, load model weights, require credentials, or transmit corpus text. This keeps private material offline by default. Human operators may optionally evaluate a separately approved, non-sensitive public corpus with a service and import its scores. Service checks below were reviewed on 2026-11-28. Availability, terms, pricing, and interfaces can change.

| Candidate | Evidence and access | Evaluation decision |
| --- | --- | --- |
| [RAID](https://github.com/liamdugan/raid) | ACL 2024 benchmark paper and public code and data. The code is MIT licensed. The repository describes >10M documents, multiple generators/domains/decoding strategies/attacks and an optional downloadable dataset. The unlabeled test split is listed at 81 MB without attacks and 1.22 GB with attacks. Offline scoring requires a labeled split, such as a held-out portion of the released train data. [Paper](https://arxiv.org/abs/2405.07940) reports detector vulnerabilities to attacks, sampling strategies, and unseen generators. | Best independently documented benchmark starting point. Dataset is optional and intentionally not auto-downloaded. Check individual dataset/source terms and attribution before redistribution or use. Individual source texts may have different terms. |
| [Binoculars](https://github.com/ahans30/Binoculars) | Public research implementation and paper, zero-shot method based on two language-model probability views. It requires compatible pretrained model weights and thus substantial local compute/storage relative to this lightweight harness. [Paper](https://arxiv.org/abs/2401.12070). | Potential local detector for a separately provisioned machine. The current scorer accepts recorded results. The code is BSD 3-Clause and the default pair is Falcon-7B and Falcon-7B-Instruct. Two 7B models at BF16 require about 26 GiB for weights alone. [Code license](https://github.com/ahans30/Binoculars/blob/main/LICENSE.md) · [Default checkpoints](https://github.com/ahans30/Binoculars/blob/main/binoculars/detector.py). Not included in this offline score reader. |
| [DetectGPT](https://arxiv.org/abs/2301.11305) | Research method requiring repeated perturbations and model likelihood scoring, which requires substantial compute and a suitable reference model. | Useful research baseline, not a lightweight plug-in. No inference implementation is added. |
| [Sapling AI Detector](https://sapling.ai/docs/api/detector/) | Official docs describe a JSON API, free-trial allowance (currently 50,000 characters/day and 250,000/month), then usage-based pricing, and recommend at least 300 characters. API requests send text to Sapling. The docs describe `zero_retention` behavior. | A free trial exists but this is a hosted service, not offline or necessarily free at scale. No API key handling or calls are implemented. Read current terms/privacy and obtain dataset-specific authorization before sending anything. |
| [GPTZero](https://docs.gptzero.me/api-reference/) | Official API requires an account/key, consumes plan credits, has plan-dependent limits (API docs currently state 150,000 characters on API plans), and returns document/paragraph/sentence probabilities. | Not assumed to have a free research API tier. Hosted text processing. Confirm current pricing, retention, and terms before a separately approved evaluation. |
| [Pangram](https://www.pangram.com/) | Public checker currently advertises 20 free credits daily. Public site describes the product and its own accuracy claims. Public free credits apply to the browser checker. | A limited manual free check is available, but no documented free batch/API path was verified. Company performance statements are not independent validation. No automation or calls are implemented. |

Independent evidence should outweigh marketing claims. RAID is a broad third-party benchmark. Its authors document robustness failures and caution against relying on detector outcomes from individual cases. The benchmark is also not a complete proxy for current models, genres, language backgrounds, and assisted writing. Report uncertainty and corpus composition.

## Corpus and labels

Use one JSON object per document in JSONL. Preserve the original text in a controlled local corpus. Keep sensitive text out of issue reports and logs. Record known provenance from generation/revision logs, not guesses made by a detector. The following example shows the record fields.

```json
{"id":"doc-001","text":"...","authorship":"human","genre":"essay","length_band":"short","language_background":"native_en","transformation":"none","provenance":{"ai_fraction":0.0,"tools":[]},"detector_scores":{"detector_version":0.08}}
```

Use `authorship: human` for known human-only references and `authorship: ai_generated` (or `model_generated`, `halo_generated`, `ai`) for known AI-only outputs. Distinguish base, frontier, and HALO generators with a `generator` field. For assisted documents use `authorship: ai_assisted`, capture the actual AI contribution or revision steps in `provenance`, and retain exact source/revision lineage. The binary evaluator excludes mixed/assisted and unknown authorship by default. If a study has a defensible preregistered operational definition, provide explicit `binary_label: 0` or `1` and state that definition in its report. Never infer human authorship from user-provided text or an AI score.

Build a balanced, held-out set covering human references, base/frontier/HALO outputs and assisted work across genres and lengths. Include non-native English and ordinary editing transformations. Include short and long texts, structured formats, and source-grounded documents. Keep documents from the same author, prompt, or source family in one split to reduce leakage. Record missing labels and detector failures. Preserve exact text sent to each service, preprocessing, detector name/version/date, score interpretation, threshold, and any rejected/low-confidence result. Pre-register thresholds on a development set. Use a separate held-out set for final results.

Never send private user documents, credentials, or unpublished sensitive material to hosted detectors. Any hosted-service study needs explicit dataset authorization and a review of current privacy, retention, terms, and pricing. Do not include secrets in corpus metadata.

## Running the local evaluator

```sh
python -m evaluation.detectors scores.jsonl --output report.json
python -m evaluation.detectors scores.jsonl --threshold 0.8
```

Each `detector_scores` value must be a numeric AI probability in `[0, 1]`, where larger means more AI-like. Normalize vendor outputs only if the vendor's semantics justify it, and document the mapping. The suite reports AUROC (ranking), accuracy, precision, recall, false-positive/negative rates at the supplied threshold, Brier score, confusion counts, and counts excluded/missing. It stratifies by authorship, genre, length band, language background, generator, and transformation. A stratum with only one class has undefined AUROC. Null rates indicate a zero denominator. The report distinguishes missing scores among labeled sources from documents without a binary label. Accuracy and precision depend on class prevalence and threshold. Show sample size and class balance. Brier score reflects both calibration and discrimination and should not be treated as a standalone reliability guarantee.

For example, inspect error rates at a low false-positive operating point as well as the conventional 0.5 threshold. Select the operating point on separate development data. Compare detectors on the same documents (paired evaluation), report confidence intervals via document/source-cluster bootstrap, and show per-generator and per-transformation results. This harness reports point estimates only and does not calculate confidence intervals. Human review of blinded examples is useful for diagnosing errors, but is not ground truth absent provenance.

The test fixture `tests/test_detectors.py` covers the local calculations without external models, network access, or real documents.
