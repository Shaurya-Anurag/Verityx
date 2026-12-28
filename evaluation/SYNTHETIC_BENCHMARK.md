# Controlled synthetic fact-extraction evaluation

VerityX includes a deterministic benchmark generator for source-grounded atomic fact extraction without human annotation.

## Scope

The generator creates claims across five event families: stable releases, alpha releases, beta releases, maintenance releases, and security updates. Each case contains two source records, exact source passages, programmatically generated reference facts, and controlled distractors involving a related milestone or a different subject.

Reference facts are generated from the same deterministic templates as the evidence. Their quotes are checked as exact substrings of the declared source. Generation is seeded and reproducible.

## Generate

From the repository root:

\`\`\`bash
python evaluation/synthetic_fact_benchmark.py --count 100 --seed 20261228 --output evaluation/datasets/synthetic_fact_extraction_v1.json
\`\`\`

The output is created exclusively; existing datasets are never overwritten. A 100-case dataset has 70 development, 20 validation, and 10 test cases. Preserve the seed and generated dataset hash with every experiment.

## Run extraction

Start Ollama and ensure the selected model is available:

\`\`\`bash
ollama pull qwen3:4b
python evaluation/run_fact_extraction.py evaluation/datasets/synthetic_fact_extraction_v1.json --allow-pilot --model qwen3:4b --output evaluation/runs/synthetic-qwen3-4b-seed20261228.jsonl
python evaluation/run_fact_extraction.py evaluation/datasets/synthetic_fact_extraction_v1.json --allow-pilot --model qwen3:1.7b --output evaluation/runs/synthetic-qwen3-1.7b-seed20261228.jsonl
\`\`\`

Compare the two provenance-stamped runs on the same exact dataset snapshot:

\`\`\`bash
python evaluation/compare_fact_runs.py evaluation/datasets/synthetic_fact_extraction_v1.json evaluation/runs/synthetic-qwen3-1.7b-seed20261228.jsonl evaluation/runs/synthetic-qwen3-4b-seed20261228.jsonl
\`\`\`

The paired comparator verifies dataset hashes and case IDs, reports provider/validation failures separately, compares per-case F1 only where both runs completed and passed quote grounding, and calculates a deterministic paired bootstrap interval for the mean F1 difference.

Score both runs:

\`\`\`bash
python evaluation/evaluate_facts.py evaluation/datasets/synthetic_fact_extraction_v1.json evaluation/runs/synthetic-qwen3-4b-seed20261228.jsonl
python evaluation/evaluate_facts.py evaluation/datasets/synthetic_fact_extraction_v1.json evaluation/runs/synthetic-qwen3-1.7b-seed20261228.jsonl
\`\`\`

The scorer reports micro and macro precision, recall and F1. Provider and validation failures are counted separately and excluded from semantic credit. Fact matching is one-to-one and normalized across source ID, subject, event type, predicate and value. Exact quote grounding is independently enforced before a model fact is accepted.

## Interpretation limits

- This is a **controlled synthetic extraction evaluation**, not a real-world factuality benchmark.
- The generator and reference oracle share construction rules. High scores demonstrate performance on generated patterns, not general factual correctness.
- The held-out test split is held out by case ID, not by an independently sourced distribution or unseen template family.
- It does not evaluate retrieval quality, source authority, publisher independence, or factual claims outside the generated scenario distribution.
- Do not report these cases as human-annotated or independently sourced.
- Keep real-world candidate cases separate. Their current unannotated status does not permit using them as gold-labelled factuality results.

A stronger follow-on study should add unseen templates, naturally written evidence, externally sourced cases, and independent real-world validation. Report synthetic and real-world results separately.
