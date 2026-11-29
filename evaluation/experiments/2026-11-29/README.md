# November 29 experiment archive

The compressed JSONL files contain the original generation records. Each record includes its configuration and implementation fingerprint. Attempts that returned an error are recorded as failures. The initial controls and later ablations use different configurations as described in [the experiment report](../../../docs/EXPERIMENTS.md).

| File | Experiment | Recorded / scheduled | Failed |
| --- | --- | ---: | ---: |
| [baseline-r1.jsonl.gz](baseline-r1.jsonl.gz) | Original registry and control strategies with trace collection | 25 / 25 | 9 |
| [staged-r1.jsonl.gz](staged-r1.jsonl.gz) | Initial planning and incremental drafting | 10 / 10 | 0 |
| [r2.jsonl.gz](r2.jsonl.gz) | Expanded-budget comparison with the revised sampling loop | 20 / 36 | 2 |
| [r3.jsonl.gz](r3.jsonl.gz) | Structured passage fields in each unit | 21 / 21 | 1 |
| [frontier-r3.jsonl.gz](frontier-r3.jsonl.gz) | Independent frontier controls | 14 / 14 | 0 |
| [r4.jsonl.gz](r4.jsonl.gz) | No empty source field and source-conditioned prefixes | 6 / 6 | 0 |
| [selective.jsonl.gz](selective.jsonl.gz) | Separate passage selector with whole-document revision | 6 / 6 | 1 |
| [r5.jsonl.gz](r5.jsonl.gz) | Exact source-lineage retention through whole-document revision | 6 / 6 | 0 |
| [r6.jsonl.gz](r6.jsonl.gz) | Targeted edits to the selected draft | 6 / 6 | 0 |
| [paper-r4.jsonl.gz](paper-r4.jsonl.gz) | Luna paper profile with a 30-call ceiling | 2 / 2 | 2 |
| [strong-agent.jsonl.gz](strong-agent.jsonl.gz) | Sol paper and selective runs with a 30-call ceiling | 4 / 4 | 0 |
| [strong-frontier.jsonl.gz](strong-frontier.jsonl.gz) | Sol direct frontier controls | 2 / 2 | 0 |
| [base-long.jsonl.gz](base-long.jsonl.gz) | Direct base-only instruction with 900 output tokens | 2 / 2 | 0 |
| [medium.jsonl.gz](medium.jsonl.gz) | Luna medium-effort frontier and planning repeat | 12 / 12 | 0 |
| [registry-after.jsonl.gz](registry-after.jsonl.gz) | Matched registry sampling-stall repeats | 2 / 2 | 0 |
| [grounded-after.jsonl.gz](grounded-after.jsonl.gz) | Registry word-boundary guard and frontier control | 2 / 2 | 0 |
| [complete-passage.jsonl.gz](complete-passage.jsonl.gz) | Local completion cutting at a complete sentence | 1 / 1 | 0 |
| [long-after.jsonl.gz](long-after.jsonl.gz) | Matched long staged briefing with a section word allowance | 1 / 1 | 0 |
| [creative-after.jsonl.gz](creative-after.jsonl.gz) | Matched long staged story with unit recovery and word allowance | 1 / 1 | 0 |
| [joins-after.jsonl.gz](joins-after.jsonl.gz) | Staged punctuation and spacing checks | 1 / 1 | 0 |

Records count independent attempts, including repeated briefs and serving configurations. A partial sweep contributes only its recorded attempts. Any unrecorded cells are outside the comparison denominators.

Review files contain the shuffled pairs, scores and separate identity keys. The detector study files and raw local-prefix probes are described in [the evaluation notes](../../../docs/EXPERIMENTS.md).

The secondary expanded-budget sweep was stopped after 20 of 36 records. Its in-flight expository staged run did not reach the result writer.
