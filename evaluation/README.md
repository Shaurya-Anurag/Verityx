# Evaluation harness

This directory contains a provider-independent evaluator for labelled VerityX
classification runs. It intentionally does not call Tavily or Bifrost: retrieval
and assessment runs should be captured first, then evaluated offline.

## Prediction JSONL format

One JSON object per line:

```json
{"id":"case-001","expected_status":"contradicted","predicted_status":"insufficient_evidence"}
{"id":"case-002","expected_status":"current","predicted_status":"current"}
```

Allowed labels are `current`, `potentially_stale`, `contradicted`, and
`insufficient_evidence`. Keep gold labels separate from model-generated outputs
and record the evidence snapshot, source URLs, retrieval timestamp, model/gateway
configuration, and prompt/version alongside each run. Do not label a case from
the model's own rationale.

## Run

From the repository root:

```bash
python evaluation/evaluate.py evaluation/predictions.jsonl
```

The report includes:
- overall accuracy across all four labels (`insufficient_evidence` is a valid class);
- macro-F1 and per-class precision/recall/F1;
- confusion matrix;
- `insufficient_evidence` rate and decisive coverage (share of predictions not labelled `insufficient_evidence`);
- accuracy among decisive predictions. Interpret this alongside the full four-class accuracy; selective accuracy alone can hide excessive abstention.

Do not report only accuracy: class imbalance can conceal poor contradiction
detection. Compare runs on the same frozen cases and disclose dataset size,
labeling protocol, disagreements, and exclusions. This harness does not itself
create a benchmark dataset or establish statistical significance.

## Separate gold labels from model outputs

For final scoring, keep the frozen gold dataset and model predictions in separate
files. A prediction file contains only `id` and `predicted_status`:

```json
{"id":"case-001","predicted_status":"contradicted"}
```

Score a run with:

```bash
python evaluation/score_run.py evaluation/datasets/benchmark_v1.json evaluation/runs/model_a.jsonl
```

The scorer joins on stable case IDs, rejects missing/extra/duplicate predictions,
and refuses final scoring unless the dataset is marked frozen and every case has
at least two independent annotators. This prevents predictions from overwriting
or silently redefining gold labels.


## Source-grounded temporal pilot

The temporal pilot is a deliberately narrow deterministic adjudicator for
explicit release-date claims. It compares a parsed claim date only with facts
that match the same subject, release event family, and release-date predicate.
It abstains on ambiguous dates, unmatched subjects/events, missing facts, and
conflicting matching dates. It currently parses ISO dates and English
month-name dates; it is not a general temporal reasoner.

Run it against a fact-extraction JSONL run:

```bash
python evaluation/evaluate_temporal.py evaluation/datasets/temporal_pilot_v0.1.json evaluation/runs/fact-extraction-run.jsonl
```

The output is a per-case diagnostic. Do not interpret a temporal `supported`
result as the product's `current` label: truth of a dated proposition and
freshness of a changing state are separate dimensions. Likewise, the one-case
pilot is a pipeline smoke test, not a benchmark or an accuracy estimate.


Temporal evaluation reports keep execution failures separate from semantic
decisions. Provider failures and extraction-validation failures are marked
unscored; they are never converted into `insufficient_evidence`. A completed
adjudicator decision of `insufficient_evidence` is a semantic abstention and
remains a real prediction. This distinction is required when reporting coverage
and failure rates.


## Build a pre-annotation dataset

Candidate intake is deliberately unlabeled. Do not invent provisional gold labels
just to make the annotation exporter run. Build a validated pre-annotation dataset
directly from captured candidates:

```bash
python evaluation/build_annotation_dataset.py --output evaluation/datasets/candidate_pilot_v0.1.json
python evaluation/validate_dataset.py evaluation/datasets/candidate_pilot_v0.1.json --pre-annotation
python evaluation/export_annotation_packet.py evaluation/datasets/candidate_pilot_v0.1.json --annotator-id reviewer_1 --output evaluation/annotations/reviewer_1_packet.json
python evaluation/export_annotation_packet.py evaluation/datasets/candidate_pilot_v0.1.json --annotator-id reviewer_2 --output evaluation/annotations/reviewer_2_packet.json
```

The builder requires every source to have a real capture timestamp, SHA-256 and
snapshot path. It refuses candidates with seed labels or author annotations.
The pre-annotation validator checks case identity, claim text, evidence passages
and provenance without requiring gold labels. The exporter hashes that exact
unlabeled dataset and emits separate blinded packets. Two reviewers annotate
independently; the finalizer creates the gold labels from their agreement and
adjudication. No author-assigned label is needed as a starting point.

## Independent human annotation workflow

Export a blinded packet for each reviewer. The exporter removes gold labels,
gold facts, author rationales, provenance notes and source-relation annotations.
It preserves the exact claim and evidence passages and binds the packet to the
canonical dataset SHA-256.

```bash
python evaluation/export_annotation_packet.py evaluation/datasets/temporal_pilot_v0.1.json --annotator-id reviewer_1 --output evaluation/annotations/reviewer_1_packet.json
python evaluation/export_annotation_packet.py evaluation/datasets/temporal_pilot_v0.1.json --annotator-id reviewer_2 --output evaluation/annotations/reviewer_2_packet.json
```

Each reviewer independently returns JSONL records with this shape:

```json
{"id":"case-001","label":"contradicted","rationale":"Source S1 directly establishes ...","dataset_sha256":"<64-character SHA-256 from the packet>"}
```

Do not share reviewer packets or rationales before both annotation files are
complete. Calculate pre-adjudication agreement and create a disagreement queue:

```bash
python evaluation/evaluate_annotations.py evaluation/annotations/reviewer_1.jsonl evaluation/annotations/reviewer_2.jsonl --annotator-a reviewer_1 --annotator-b reviewer_2 --report evaluation/annotations/agreement.json --dataset evaluation/datasets/benchmark_v1.json --disagreements-out evaluation/annotations/adjudication_queue.json
```

Every annotation row must carry the packet's exact dataset_sha256. The tool rejects
files bound to different snapshots. The report includes raw agreement, expected chance agreement, Cohen's kappa,
label distributions, a confusion matrix and case-level disagreements. The
queue includes only disagreements, with the original evidence snapshot and both
independent rationales; adjudication fields are intentionally blank.

Cohen's kappa is descriptive and prevalence-sensitive. Report it alongside raw
agreement, label counts, sample size and disagreement cases. Agreement does not
establish correctness. Preserve original annotations and adjudication separately;
never overwrite independent labels with the adjudicated label. The current
one-case pilot is not sufficient to estimate reliable inter-annotator agreement.


After the third reviewer resolves every disagreement, finalize a new dataset
without modifying the original input:

```bash
python evaluation/finalize_annotations.py evaluation/datasets/benchmark_v1.json evaluation/annotations/reviewer_1.jsonl evaluation/annotations/reviewer_2.jsonl --annotator-a reviewer_1 --annotator-b reviewer_2 --adjudication-queue evaluation/annotations/adjudication_queue.json --output evaluation/datasets/benchmark_v1_reviewed.json
```

Add `--freeze` only when the dataset is ready to become the frozen evaluation
benchmark. The finalizer requires distinct annotator IDs, exact case-ID coverage,
matching source-dataset hashes, and a completed adjudication for every
disagreement. It preserves both original labels and rationales separately from
the final gold label. Output creation is exclusive; it never overwrites a prior
dataset artifact.


## Dataset quality audit

Run the quality-control report before freezing or comparing a dataset:

```bash
python evaluation/dataset_quality.py evaluation/datasets/temporal_pilot_v0.1.json
python evaluation/dataset_quality.py path/to/dataset.json --output evaluation/reports/dataset-quality.json
```

The report checks normalized duplicate claims, near-duplicate claim candidates,
canonical source URL overlap across splits, domain overlap, missing capture
timestamps and missing retrieval metadata. Exact duplicate claims crossing
splits are errors; near-duplicates and same-source overlap are surfaced for
human review. Domain overlap is informational, not automatically leakage.


## From live analyses to dataset candidates

Export an individual analysis from `GET /api/analyses/{id}` and convert it to
an unlabeled case draft:

```bash
python evaluation/create_case_draft.py analysis-export.json --case-id claim-0001 --split development --output evaluation/drafts/claim-0001.json
```

The converter preserves exact retrieved passages, source URLs, capture time,
retrieval metadata and the evidence snapshot hash. It rejects provider-failed
analyses and evidence/hash mismatches. It deliberately does not create
`gold_status`, annotation rationale or gold facts. Review source suitability,
then send the draft through the independent annotation process before adding
it to a benchmark dataset.


## Automated synthetic fact-extraction evaluation

See [`SYNTHETIC_BENCHMARK.md`](SYNTHETIC_BENCHMARK.md) for the deterministic, no-human-reference extraction benchmark, reproducible generation commands, Ollama runs, scoring, and interpretation limits. This controlled synthetic benchmark is not a substitute for independent real-world factuality validation.
