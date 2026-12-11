from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def geo_samples(path):
    samples, sample = [], None
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("^SAMPLE = "):
                sample = {"accession": line.split(" = ", 1)[1].strip(), "processing": []}
                samples.append(sample)
            elif sample is not None and line.startswith("!Sample_") and " = " in line:
                key, value = line.rstrip().split(" = ", 1)
                if key in {"!Sample_title", "!Sample_library_strategy", "!Sample_organism_ch1"}:
                    sample[key.removeprefix("!Sample_")] = value
                elif key == "!Sample_data_processing":
                    sample["processing"].append(value)
    return {
        "samples": len(samples),
        "library_strategies": dict(Counter(s.get("library_strategy", "unknown") for s in samples)),
        "assemblies": sorted({p.removeprefix("Assembly: ") for s in samples for p in s["processing"] if p.startswith("Assembly:")}),
        "sample_index": [{k: v for k, v in s.items() if k != "processing"} for s in samples],
        "replicate_level_processed_matrix_obtained": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("research/data/public"))
    p.add_argument("--registry", type=Path, default=Path("research/datasets.json"))
    p.add_argument("--legacy-catalogues", nargs="*", type=Path, default=[])
    p.add_argument("--output", type=Path, default=Path("research/reports/source_audit.json"))
    args = p.parse_args()
    exposure, catalogue_hashes = [], []
    for path in args.legacy_catalogues:
        catalogue_hashes.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        with path.open() as handle:
            exposure.extend(" ".join(str(value or "") for value in row.values()).lower() for row in csv.DictReader(handle))
    resources = json.loads(args.registry.read_text())["resources"]
    overlaps = [{"id": r["id"], "doi": r["doi"], "matching_legacy_rows": sum(r["doi"].lower() in row for row in exposure)} for r in resources]
    for row in overlaps:
        row["independence_status"] = "previously_seen_source" if row["matching_legacy_rows"] else "not_found_in_selected_catalogues_not_proof_of_independence"
    path = args.root / "pasrga2025/Dataset.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    by_id, by_sequence = defaultdict(set), defaultdict(set)
    for row in rows:
        by_id[row["Entry"]].add(row["label"])
        by_sequence[row["Amino_Acid_Sequence"]].add(row["label"])
    pasrga = {
        "rows": len(rows), "labels": dict(Counter(row["label"] for row in rows)),
        "unique_entries": len(by_id), "unique_protein_sequences": len(by_sequence),
        "entries_with_conflicting_labels": sum(len(labels) > 1 for labels in by_id.values()),
        "sequences_with_conflicting_labels": sum(len(labels) > 1 for labels in by_sequence.values()),
        "empty_sequences": sum(not row["Amino_Acid_Sequence"] for row in rows),
        "taxon_and_primary_evidence_columns_available": False,
        "admitted_functional_labels": 0,
        "interpretation": "Actual downloaded table counts. Background labels require phenotype review; the sequence table alone cannot establish source or species independence.",
    }
    metadata = {path.parent.name: geo_samples(path) for path in sorted(args.root.glob("*/GSE*_family.soft.gz"))}
    report = {"legacy_catalogue_hashes": catalogue_hashes, "source_overlap": overlaps, "pasrga": pasrga, "geo_metadata": metadata}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pasrga": pasrga, "previously_seen_sources": [r["id"] for r in overlaps if r["matching_legacy_rows"]], "geo_samples": {k: v["samples"] for k, v in metadata.items()}}))


if __name__ == "__main__":
    main()
