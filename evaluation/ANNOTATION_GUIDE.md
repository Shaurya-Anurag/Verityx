# VerityX dataset annotation guide

## Purpose

This guide defines how to label a claim against a frozen evidence snapshot.
Annotators must judge only what the supplied snapshot establishes, not what
they remember or can discover by browsing later.

## Unit and isolation

- One case is one atomic claim plus one frozen evidence snapshot.
- Preserve exact claim wording and exact source passages.
- Do not add evidence after annotation begins.
- Keep model predictions and model rationales hidden from annotators.
- Assign stable case IDs; never reuse an ID after changing the claim or snapshot.
- Record the dataset version and evidence-snapshot hash.

## Four labels

- `current`: the snapshot directly supports the claim for the stated relevant
  time window, with no decisive evidence that it has changed.
- `potentially_stale`: the claim may have been true, but the snapshot indicates
  the underlying state may have changed or needs rechecking. Mere age is not
  sufficient; identify evidence of change or a time-sensitive property.
- `contradicted`: credible, relevant evidence establishes a fact incompatible
  with the exact claim. The conflicting evidence must concern the same entity,
  predicate, value scope and event type.
- `insufficient_evidence`: the snapshot cannot defensibly establish support or
  contradiction. Use this for missing, ambiguous, irrelevant or unresolved
  evidence, not for provider failures.

## Temporal and versioned claims

Record the asserted event type explicitly. Keep development start, alpha, beta,
release candidate, final/stable release, maintenance release and security
release distinct. A date for one milestone does not contradict a claim about
another milestone.

For every temporal case, record:
- subject/entity and version where applicable;
- event type and predicate;
- date/value asserted by the claim;
- date/value established by each relevant source;
- whether dates refer to the same event;
- exact supporting/contradicting quotation and source ID.

## Source quality and disagreement

Assess directness, authority, recency and independence. Two pages repeating the
same upstream announcement are not independent corroboration. Record conflicting
sources rather than silently choosing one. If the conflict cannot be resolved
from the snapshot, use `insufficient_evidence` and explain why.

## Annotation workflow

1. Read the claim without searching externally.
2. Inspect every supplied source passage and its metadata.
3. Identify the exact proposition, subject, predicate, value and time scope.
4. Record source-level facts with exact contiguous quotations.
5. Select one label using the definitions above.
6. Write a concise rationale that cites source IDs and explains event/value
   matching or why the evidence is insufficient.
7. Have a second annotator label independently without seeing the first label.
8. Resolve disagreements in a separate adjudication record; preserve both
   original labels and rationales.

At least two independent annotators are required before a case is eligible for
the frozen evaluation set. A third reviewer should adjudicate disagreements.
Do not inflate annotator_count by counting an author who merely reviews their
own earlier label.

## Dataset composition

Build cases across explicit temporal claims, versioned releases, policies,
prices, leadership, service availability, numerical claims, conflicting
sources, stale-but-once-true claims, ambiguous claims and adversarially phrased
claims. Include all four labels. Avoid near-duplicate claims and keep related
paraphrases in the same split.

Keep development data separate from validation and test. Freeze the test split
before changing prompts, heuristics or model settings.

## Quality control

- Every gold fact must point to an existing source and quote an exact substring.
- Every source needs title, URL and exact snapshot passages.
- Never invent capture timestamps; use null when unavailable.
- Record source retrieval method, query and capture limitations.
- Preserve disagreements and annotation changes in version control.
- Run `evaluation/validate_dataset.py` after every dataset edit.
- Do not claim inter-annotator agreement unless it is calculated from independent
  labels before adjudication.
- Do not treat one case or a tiny pilot as a performance benchmark.


## Machine-readable independent annotation

Use `evaluation/export_annotation_packet.py` to create one blinded packet per
reviewer. Packets exclude gold_status, gold_facts, author annotation rationale,
source relation labels and provenance notes. Reviewers must receive separate
copies and must not discuss cases before submission.

Each reviewer submits JSONL with `id`, `label`, `rationale`, and the exact `dataset_sha256` copied from the packet. Run
`evaluation/evaluate_annotations.py` before adjudication. Preserve the resulting
agreement report and original annotation files. The disagreement queue is a
separate artifact; adjudicators fill its adjudication fields without editing
either independent annotation.

Cohen's kappa is prevalence-sensitive and can be undefined when expected
chance agreement is 1.0. In that case report the undefined value, raw agreement
and label distributions; do not force a numeric kappa. Agreement measures
reproducibility between annotators, not truth or evidence quality.


Every submitted annotation row must also include the exact `dataset_sha256`
from the blinded packet. This prevents agreement calculations across different
evidence snapshots. Use the finalization tool only after calculating agreement
and completing all disagreement adjudications. The finalizer preserves both
independent labels and rationales, records the adjudicator separately, and
creates a new dataset file rather than overwriting the source. A dataset should
be marked frozen only after the entire intended benchmark is reviewed.
