# VerityX benchmark datasets

Datasets are evidence snapshots, not just claim/label pairs. Each case stores the
claim, gold label, annotation rationale, event type where relevant, source URLs,
source passages, retrieval metadata, split and provenance.

## Current contents

- `temporal_pilot_v0.1.json`: one manually reviewed Python 3.14 final-release
  date case, explicitly marked `pilot_not_benchmark`. It is a pipeline smoke
  fixture only; it is not large enough for performance claims and has one
  annotator. Its source passages are selected excerpts from the stored analysis,
  not a complete raw Tavily response. Unknown capture timestamps remain null.

Do not treat this pilot as a test set or use it to claim accuracy.

## Validate

From the repository root:

```bash
python evaluation/validate_dataset.py evaluation/datasets/temporal_pilot_v0.1.json
```

A future benchmark must pass strict review:

```bash
python evaluation/validate_dataset.py evaluation/datasets/benchmark_v1.json --require-reviewed
```

Strict review requires a frozen dataset and at least two independent annotators
per case. Single-annotator cases can be used for development and smoke testing,
but must not be presented as independently adjudicated ground truth.

## Split discipline

- Development: may be inspected and used while changing prompts or heuristics.
- Validation: may be used for model/configuration selection.
- Test: freeze before final experiments; do not tune against test outcomes.

Keep related claims about the same underlying fact in one split to prevent leakage.


## Independent annotation artifacts

Do not store reviewer-specific annotations inside the source dataset while
reviewers are still working. Export blinded packets into an ignored/local
annotations workspace, collect one JSONL submission per reviewer, then run the
agreement tool. Preserve the original submissions and agreement report as
separate versioned research artifacts only after review of privacy and
contribution permissions. Adjudicated labels must be recorded separately from
the two original labels.
