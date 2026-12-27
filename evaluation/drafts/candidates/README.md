# Unlabeled candidate intake

Files in this directory are source-grounded collection candidates, not benchmark dataset records.

## Rules

- Do not add gold labels or annotation rationales during collection.
- Do not copy these files directly into a benchmark dataset.
- Re-open each source during formal capture, preserve exact passages and full retrieval context, and record a real UTC `captured_at` timestamp. A collection date is not a capture timestamp.
- Assess source authority, independence, scope, and whether passages resolve the exact claim.
- Two URLs from the same project/domain are not independent corroboration.
- Assign stable final case IDs and splits only after deduplication and dataset review.
- Export separate blinded packets for two independent annotators; adjudicate disagreements before benchmark inclusion.

## Current intake

| Candidate | Claim family | Evidence limitation |
|---|---|---|
| Python 3.15 final release date | Release milestone | Both sources are Python-project publications. |
| Django 6.0 release date | Release milestone | Announcement and docs are from the Django project. |
| Kubernetes 1.34 end-of-life date | Lifecycle milestone | Both sources are Kubernetes-project publications. |
| EU GSP Regulation 2026/1395 application dates | Policy effective date | Distinguishes entry into force, general application, and enumerated early-applying provisions. |
| Electron CVE-2026-102672 patched versions | Security advisory | Branch-specific version ranges and macOS-only applicability condition. |
| Global electricity generation, 2000 vs 2025 | Quantitative energy | EIA statement cites International Energy Statistics; underlying series still needs capture. |
| Global renewables share in 2025 | Apparent cross-source discrepancy | EIA reports 34%; Ember reports 33.8%. Likely rounding/precision, not a proven substantive conflict. |
| India malaria exact deaths in 2024 | Insufficient-evidence candidate | Captured WHO passage gives a rounded regional estimate and India's rounded share; multiplying them does not establish an exact national count. |

These ten candidates are an acquisition seed, not a representative sample. The newer candidates broaden intake into policy, security, quantitative evidence, apparent cross-source discrepancy, and evidence insufficiency. The EIA/Ember values may be compatible after rounding; do not call them a true contradiction without checking definitions and underlying datasets. The WHO malaria candidate deliberately tests whether a rounded regional total and rounded national share can support an exact country-level death count; they cannot establish the displayed decimal as an exact source fact. Review the full report and underlying data before annotation.

None of these candidates may be used to claim benchmark coverage or model accuracy.
