# Unlabeled candidate intake

Files in this directory are source-grounded collection candidates, not benchmark dataset records.

## Rules

- Do not add gold labels or annotation rationales during collection.
- Do not copy these files directly into a benchmark dataset.
- Re-open each source during formal capture, preserve exact passages and full retrieval context, and record a real UTC `captured_at` timestamp. A source-review date is not a capture timestamp.
- Assess source authority, independence, scope, and whether passages resolve the exact claim.
- Two URLs from the same project/domain are not independent corroboration.
- Assign stable final case IDs and splits only after deduplication and dataset review.
- Export separate blinded packets for two independent annotators; adjudicate disagreements before benchmark inclusion.

## Current intake and source review

All ten candidates were manually reopened against their cited primary/authoritative source pages on 2026-12-28. The per-candidate `source_review` field records the verification scope and known limitations. On 2026-12-28, all 15 source documents across the ten candidates were successfully captured locally, with UTC timestamps, SHA-256 hashes, and sidecar metadata. The local operator reported 10/10 structurally valid candidates and zero missing capture timestamps. These are local capture results; raw snapshot bytes are not committed to Git.

| Candidate | Claim family | Review finding / limitation |
|---|---|---|
| Azure Storage incident, December 2026 | Incident impact | Microsoft status history confirms 57 affected public regions and the stated incident window. One vendor-authored source only. |
| Django 6.0 release date | Software release | Release announcement and release notes confirm 3 December 2025; both are Django-project publications. |
| Electron CVE-2026-102672 | Security advisory | GitHub-reviewed advisory confirms three branch-specific fixed versions and macOS/Squirrel.Mac applicability. |
| EU GSP Regulation 2026/1395 | Policy effective date | Article 52 distinguishes entry into force from general application on 1 January 2027 and enumerated early-applying provisions from 12 July 2026. |
| Global electricity generation, 2000 vs 2025 | Quantitative energy | EIA reports 31.8 trillion kWh vs 15.1 trillion kWh and cites International Energy Statistics; underlying series still needs capture. |
| Global renewables share, 2025 | Cross-source quantitative comparison | EIA's 34% and Ember's 33.8% are compatible after rounding; do not call this a substantive contradiction. |
| India's 107th Constitutional Amendment commencement | Legislative timeline | Gazette sets commencement at 12 December 2026. PIB distinguishes 10 December ratification from 12 December assent. |
| India malaria deaths, 2024 | Quantitative evidence sufficiency | WHO gives a rounded regional total (3,900) and India's rounded share (88.7%); their product does not establish an exact country count. |
| Kubernetes 1.34 end of life | Software lifecycle | Release page confirms 27 October 2026; both sources are Kubernetes-project publications. |
| Python 3.15.0 final release | Software release | Release page and PEP confirm 9 October 2026; both sources are Python-project publications. |

## Known dataset limitations

- Three software lifecycle/release candidates rely on same-project sources; these are not independent corroboration.
- The Azure incident candidate has one source.
- The EIA/Ember comparison is a rounding/precision exercise, not a proven conflict.
- The WHO malaria candidate tests precision leakage from rounded inputs, not a confirmed exact case count.
- Captures are local and ignored by Git; back up `evaluation/source_snapshots/`. Candidate metadata alone cannot reproduce a source if the local snapshot directory is lost.
- Ten reviewed candidates are an acquisition seed, not a representative sample or benchmark. They provide no evidence of model accuracy.

## Promotion requirements

1. Ensure dependencies are installed with `python -m pip install -r backend/requirements.txt`, then run `python evaluation/capture_candidate_sources.py` from the repository root. The capture utility uses the OS certificate trust store through `truststore`; TLS verification remains enabled. It captures raw HTTP response bytes under the ignored local `evaluation/source_snapshots/` directory, writes a JSON sidecar with UTC time, final URL, HTTP status, content type, byte count, ETag/Last-Modified and SHA-256, and binds the timestamp/hash/path to each candidate source. It refuses to overwrite existing captures and rejects non-public destinations. Back up the local snapshot directory; it is intentionally not committed to Git.
2. Run `python evaluation/verify_candidate_captures.py` to verify every raw-byte hash, sidecar, timestamp, and quoted passage against the captured content. Resolve any quote mismatch before annotation.
3. Deduplicate claims and overlapping source material before assigning final IDs/splits.
4. Export blinded packets for two independent annotators.
5. Measure agreement and adjudicate every disagreement before benchmark inclusion.
6. Freeze a versioned dataset and manifest only after review.
