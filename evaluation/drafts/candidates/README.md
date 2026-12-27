# Unlabeled candidate intake

Files in this directory are source-grounded collection candidates, not benchmark dataset records.

## Rules

- Do not add gold labels or annotation rationales during collection.
- Do not copy these files directly into a benchmark dataset.
- Re-open each source during formal capture, preserve the exact passages and full retrieval context, and record a real UTC `captured_at` timestamp. A collection date is not a capture timestamp.
- Assess source authority, independence, scope, and whether the passages actually resolve the exact claim.
- Two URLs from the same project/domain are not independent corroboration.
- Assign a stable final case ID and split only after deduplication and dataset review.
- Export separate blinded packets for two independent annotators; adjudicate disagreements before benchmark inclusion.

## Current intake

| Candidate | Claim family | Evidence limitation |
|---|---|---|
| Python 3.15 final release date | Release milestone | Both sources are Python-project publications. |
| Django 6.0 release date | Release milestone | Announcement and docs are from the Django project. |
| Kubernetes 1.34 end-of-life date | Lifecycle milestone | Both sources are Kubernetes-project publications. |

These three candidates are a small acquisition seed, not a representative sample. They overrepresent software lifecycle dates and must not be used to claim benchmark coverage or model accuracy.
