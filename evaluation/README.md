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
