#!/usr/bin/env python3
"""Apply deterministic temporal adjudication to a fact-extraction JSONL run."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.temporal_adjudication import adjudicate_temporal_claim

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("predictions",type=Path)
    args=parser.parse_args()
    dataset=json.loads(args.dataset.read_text(encoding="utf-8"))
    rows={}
    for n,line in enumerate(args.predictions.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        if not isinstance(row,dict) or not isinstance(row.get("id"),str):
            raise SystemExit(f"invalid prediction record on line {n}")
        if row["id"] in rows: raise SystemExit(f"duplicate prediction id: {row['id']}")
        rows[row["id"]]=row
    cases=dataset.get("cases",[])
    ids={case["id"] for case in cases}
    if ids != set(rows):
        raise SystemExit(f"prediction ID mismatch; missing={sorted(ids-set(rows))}, extra={sorted(set(rows)-ids)}")
    reports=[]
    for case in cases:
        row=rows[case["id"]]
        if row.get("execution_status")!="completed" or row.get("validation_status")!="passed":
            result={"status":"insufficient_evidence","reason":"extraction_not_successfully_validated"}
        else:
            result=adjudicate_temporal_claim(case["claim"],row["extracted_facts"])
        reports.append({"id":case["id"],"gold_status":case.get("gold_status"),**result})
    print(json.dumps({"dataset_id":dataset.get("dataset_id"),
                      "scope":"explicit temporal release-date claims only",
                      "reports":reports,
                      "limitations":["Deterministic rule-based pilot; not a general claim verifier.",
                                     "Only explicit English month-name or ISO dates are parsed.",
                                     "Ambiguous subject/event matches abstain.",
                                     "A supported result is not mapped to potentially_stale."]},
                     indent=2,sort_keys=True))
if __name__=="__main__": main()
