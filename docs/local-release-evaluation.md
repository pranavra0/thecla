# Local release evaluation

The public writing and context screens are development data. Freeze the candidate,
model and tokenizer hashes, runtime flags, prompt version, serving settings, sampling
seeds, suite fingerprints, and scorer code before a steward opens either protected
set. The existing prose-v1 commitment and promotion rules still apply. Use a separate
protected detector set for the joint release test, with authorized synthetic briefs and
provenance-verified controls. [Existing prose protocol](experiments.md#confirm-and-retain)

## Independent reading

Use at least 24 previously unseen briefs, four per writing task, and two seeds. Include
fiction and nonfiction across the task mix, at least eight long deliverables, and briefs
with both original writing and transformation. Record brief and seed as the unit of
generation, with uncertainty clustered by brief. Apply the same frozen model settings to
both seeds. One-call direct chat is the practical reference. Use a native base reference
where it can express the same task.

At least three readers see the brief, any source needed to judge it, and complete outputs
in counterbalanced order. They record a five-point prose rating and whether they would keep
the work with only routine line edits. They assess the distinct choices that carry a piece,
its specificity, causal or argumentative development, control of voice, and restraint in
revision. They separately check length, required structure, nonnegotiable facts, unsupported
claims, and preservation of source meaning. A deliverable passes the prose and fidelity
bar when at least two readers would keep it and rate it at least 4/5, it satisfies the
explicit checks, and adjudication finds no material unsupported or contradicted claim.
Record reader disagreement and allow ties in paired preferences.

## Long documents and operation on the laptop

Run independent long-source and long-output subsets, plus cases that combine both.
The minimum input milestone is 32,768 actual prompt tokens on the 8 GiB laptop.
At 32K, require at least 90% of frozen source and chronology checks across documents,
including evidence in the middle, revisions with conflicting dates or authority, and
a continuation whose choices depend on earlier evidence. Require exact unchanged bytes
outside every successfully edited interval. Report every incomplete, refused, or failed
request. Common documents should survive a targeted revision without re-prefilling the
whole unchanged source when the cache is available.

Include complete essays, reports, and fiction of at least 1,500 words in the long-output
subset. Require at least 80% of that subset to meet length, source, and completion checks
and at least 70% to meet the independent prose and fidelity bar. Report each genre.
Measure wall time to first visible text, prefill and decode, cached tokens, peak sampled
VRAM, GPU board energy, and starting and peak temperature. On this GPU the initial
latency gates are 45 seconds to first text for 32K cold input and 8 seconds to a completed
warm, one-paragraph locked revision at the 90th percentile. Test under sustained use
as well as after cooling. Keep losses in fidelity, latency, energy and prose distinct.

## Joint detector result

Use the commercial Pangram 4.1 model at its ordinary decision setting. Verify the
version in the returned result. Record the document verdict, all returned segment
labels and offsets, eligibility, and the input hash and provenance. Use private
results and only the synthetic or consented evaluation set. Track the document labels
Human, Mixed, and AI and the segment labels Human, AI-Assisted, and AI-Generated.
If a text includes supplied prose, record the
complete document and separately audit the new text at the detector's eligibility
limit. The denominator for release is every preregistered generated deliverable,
including failed output and ineligible or unscanned cases. Report detector coverage
alongside it.

The release gate is at least 70% prose-and-fidelity passes and at least 60% joint
passes, with the AI-authored deliverable independently passing prose and fidelity
and receiving Human from Pangram. Require at least 50% joint success within each of
fiction, nonfiction, and long deliverables. Report confidence intervals and category
counts separately. The GPT-2 output detector and Open Pangram EditLens are separate
audits with versioned thresholds. Retain actual AI provenance in every record.
Tasks where the model edits only a short passage need both whole-document and
new-text results to interpret any apparent detector gain.
[Pangram 4.1 model card](https://www.pangram.com/research/model-card/pangram-4-1)

For the joint calculation, keep three JSON arrays in the steward's workspace.
The trial manifest records the brief, seed, task, genre, long-document membership,
eligibility, and exact draft hash. The review file records adjudicated prose and
fidelity decisions. The scan file records the document result with its version and
input hash, plus segment labels and offsets. Copy verdicts from the authorized
export without changing labels or substituting either offline classifier. Missing
drafts, reviews, or scans contribute no joint pass.
[Input schemas](../benchmarks/research/joint_release.py)

```sh
uv run --locked python -m benchmarks.research.joint_release trials.json reviews.json scans.json
```
