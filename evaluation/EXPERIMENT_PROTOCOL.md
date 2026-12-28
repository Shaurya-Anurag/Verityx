# VerityX evaluation protocol

This protocol defines how to build and run a defensible evaluation. It is a plan,
not a claim that the experiments have already been completed.

## 1. Unit of evaluation

One record is one atomic claim evaluated against a frozen evidence snapshot.
Store at least:

- stable case ID and exact claim text;
- gold label and short annotation rationale;
- evidence passages exactly as retrieved, plus original source URL/title/domain;
- retrieval timestamp and retrieval configuration;
- source publication/update dates when available;
- model name/version, gateway configuration, prompt version and decoding settings;
- predicted label, summary, rationale, and failure/error metadata.

Keep secrets out of manifests. Hash the frozen evidence payload so later runs can
be checked against the same input.

## 2. Label policy

Use the four product labels consistently:

- `current`: evidence supports the claim for the relevant time window;
- `potentially_stale`: the claim may once have been true but the available
  evidence indicates it may have changed or needs rechecking;
- `contradicted`: credible evidence establishes an incompatible fact;
- `insufficient_evidence`: the frozen evidence cannot defensibly establish
  support or contradiction.

For temporal claims, annotate the event type explicitly (development start,
alpha, beta, release candidate, final release, maintenance release, etc.).
Do not treat dates for different event types as contradictory.

Annotators should label the evidence snapshot, not their general knowledge.
Use at least two independent reviewers for the final test set where possible;
record disagreements and adjudication. If only one annotator is available,
mark the dataset as single-annotator and do not imply inter-annotator reliability.

## 3. Dataset construction

Build a stratified set spanning at least these claim families:

- explicit dates and temporal milestones;
- versioned software/product releases;
- current policies, prices, leadership or service availability;
- numerical claims and measurements;
- claims with conflicting sources;
- claims with stale-but-once-true evidence;
- ambiguous claims where abstention is correct;
- adversarially phrased claims and misleading nearby facts.

Include positive, negative, stale and genuinely unresolved cases. Avoid making the
dataset mostly easy contradictions. Deduplicate near-identical claims and avoid
splitting paraphrases of the same underlying fact across development and test.

A practical initial target is 100 labelled cases for a pilot, followed by a larger
held-out set. Treat these as targets, not completed dataset counts. Freeze the
test set before tuning prompts or heuristics.

## 4. Required comparisons

Run every method on the same frozen evidence snapshots:

1. Retrieval-only: always returns `insufficient_evidence` (sanity baseline).
2. Full-context model: original retrieved content without compaction.
3. Existing heuristic compaction + model: prior implementation, if retained in
   version control for a reproducible comparison.
4. Context-preserving preparation + same model: current implementation.
5. Human reference labels: annotation ceiling/reference, not a model baseline.

Where feasible, add a deterministic temporal extraction baseline for narrowly
structured date claims. It must abstain when entity, event type or date cannot be
matched unambiguously.

Keep model, prompt, temperature, token budget, evidence snapshot and all other
settings fixed when measuring the effect of evidence preparation.

## 5. Ablations

Change one factor at a time:

- remove heading context;
- split versus preserve table rows;
- remove event/milestone terms;
- remove date-aware passage preservation;
- vary per-source passage budget;
- compare one source versus multiple sources;
- remove source provenance from the assessor input.

Report the resulting per-class metrics and representative error cases. Do not
select a configuration solely because it improves aggregate accuracy if it causes
a severe regression on contradiction or stale claims.

## 6. Metrics

Report the four-class confusion matrix, per-class precision/recall/F1, macro-F1,
and overall accuracy. Also report:

- decisive coverage (predictions other than `insufficient_evidence`);
- accuracy on decisive predictions;
- `insufficient_evidence` rate and the gold-label distribution;
- retrieval success and evidence sufficiency separately from assessment quality;
- latency and provider/model cost per claim, including failed requests.

For uncertainty, use bootstrap confidence intervals over claim IDs for aggregate
metrics once the test set is large enough. Resample at the claim level, not at the
passage level. Publish sample counts and intervals; do not imply narrow confidence
from a tiny pilot.

## 7. Error taxonomy

Manually classify a sample of failures into:

- retrieval miss / missing decisive source;
- extraction or parsing loss;
- passage ranking / context loss;
- entity or event mismatch;
- temporal reasoning error;
- source authority / independence error;
- unsupported inference / hallucination;
- calibration or abstention error;
- provider, timeout or schema failure.

For each release candidate, retain the raw input snapshot, prepared evidence,
model response, validated output and final error category.

## 8. Reproducibility checklist

A reported result is reproducible only if the repository contains:

- frozen case IDs and gold labels;
- evidence snapshots or stable, lawful references to them;
- dataset version/hash and annotation guidance;
- exact code commit, model identifier, prompt version and run configuration;
- raw predictions and machine-readable metric output;
- documented exclusions, failures and reruns.

Never present a live web search rerun as an exact reproduction of a prior run:
search rankings and source content can change.

## 9. Run provenance and paired comparison

Every assessment-run JSONL record carries the same `run_metadata` object:
run ID, UTC start time, Git commit when available, dataset ID/version/status,
case count and canonical SHA-256, condition, prompt version, model/provider,
decoding configuration, timeout and concurrency. The API key is never stored.
The repeated metadata makes an individual record independently traceable.

Use `evaluation/compare_runs.py DATASET RUN_A RUN_B` to compare two runs.
The tool rejects missing/inconsistent provenance, dataset-hash mismatches and
case-ID mismatches. It reports execution failures separately from semantic
metrics and computes a paired accuracy delta only on cases completed by both
runs, with a case-level bootstrap interval. Provider failures are not silently
converted into semantic abstentions.

A paired comparison on a tiny pilot is a pipeline smoke test, not evidence of
model superiority. Do not interpret a one-case interval as generalizable.


## 10. Independent annotation, agreement and adjudication

Export separate blinded packets with
`evaluation/export_annotation_packet.py`. The packet excludes existing gold
labels, gold facts, author rationales, source-relation annotations and provenance
notes. Each submitted JSONL annotation row carries the packet's canonical
dataset SHA-256. Two annotation files must cover exactly the same case IDs and
the same dataset hash.

Run `evaluation/evaluate_annotations.py` before adjudication. Preserve observed
agreement, Cohen's kappa, label marginals, confusion matrix and disagreement
cases. Kappa is prevalence-sensitive and can be undefined; never interpret it
without raw agreement and the label distributions. Agreement is not correctness.

The tool exports a source-complete queue for disagreements. A separate reviewer
records an adjudicated label, rationale and reviewer ID. Then
`evaluation/finalize_annotations.py` creates a new reviewed dataset. It refuses
to finalize if annotator IDs are identical, hashes differ, IDs are incomplete,
or any disagreement remains unresolved. It preserves original labels and
rationales alongside the adjudicated result. Use `--freeze` only after the
complete dataset passes strict validation; never overwrite the source dataset.

## 11. Claim-entity-conditioned fact extraction

The synthetic fact-extraction task is entity-conditioned, not limited to the
single event named in the question. The claim identifies a focal subject (for
example, a project). The expected output contains every explicitly stated fact
about that subject in the complete supplied evidence snapshot, including other
event types and milestones. Facts about other subjects in the same passages are
distractors and must not be emitted.

Each extracted fact must retain the source ID whose supplied passage contains
the exact quote. A quote copied from one source must never be attributed to
another source. The deterministic validator checks exact source-local substring
grounding; it does not by itself establish claim relevance or semantic
correctness.

For the controlled synthetic generator, the programmatic oracle emits two
facts about the focal subject: the target event and one related event. It also
places facts about a decoy subject in the evidence. Report this generator design
explicitly. The generator and oracle share templates, so these results measure
controlled extraction behavior and do not establish real-world factuality.

Canonical predicates are distinct from event types. Release milestone dates
use `release date`; security-update issuance dates use `issue date`. Preserve
the specific event type (stable, alpha, beta, maintenance, security update,
etc.) separately. Exact-match scoring currently includes source ID, subject,
event type, predicate and value; quote provenance is validated separately.
