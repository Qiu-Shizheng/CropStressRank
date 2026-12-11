from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def quality_filter(rows, min_bp=128, min_aa=32, max_unknown=0.05):
    accepted, exclusions = [], []
    for original in rows:
        row = dict(original)
        reasons = []
        for key, unknown, minimum in (("sequence", "N", min_bp), ("protein_sequence", "X", min_aa)):
            sequence = row.get(key, "")
            if sequence and (len(sequence) < minimum or sequence.count(unknown) / len(sequence) > max_unknown):
                reasons.append({"modality": key, "length": len(sequence), "unknown_fraction": sequence.count(unknown) / len(sequence)})
                row[key] = ""
        if reasons:
            exclusions.append({"record_id": row["record_id"], "modalities_removed": reasons, "row_removed": not (row.get("sequence") or row.get("protein_sequence"))})
        if row.get("sequence") or row.get("protein_sequence"):
            row["dna_present"] = bool(row.get("sequence"))
            row["protein_present"] = bool(row.get("protein_sequence"))
            row["modality"] = "dna_protein" if row["dna_present"] and row["protein_present"] else "dna" if row["dna_present"] else "protein"
            row["quality_policy"] = "min128bp_min32aa_max5pct_unknown"
            row["quality_removed_modalities"] = reasons
            accepted.append(row)
    return accepted, exclusions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Quality outputs must use new destinations")
    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    accepted, exclusions = quality_filter(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in accepted:
            handle.write(json.dumps(row) + "\n")
    report = {"status": "development_sequence_quality_filter", "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(), "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "input_rows": len(rows), "retained_rows": len(accepted), "rows_removed": len(rows) - len(accepted), "affected_records": exclusions, "species": dict(Counter(r["species"] for r in accepted)), "modalities": dict(Counter(r["modality"] for r in accepted)), "splits": dict(Counter(r["split"] for r in accepted)), "thresholds": {"min_bp": 128, "min_aa": 32, "max_unknown_fraction": .05}, "partition_reassignment": False, "functional_labels_activated": 0}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("input_rows", "retained_rows", "rows_removed", "modalities", "splits")}))


if __name__ == "__main__":
    main()
