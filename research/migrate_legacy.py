from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.contracts import audit_partitions, group_split


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def migrate(root: Path, output: Path, report: Path):
    output.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    overlay_path = root / "data/processed/cropstressreg_v19_current/overlays/cap2k/stageB_overlay.csv"
    input_dir = root / "data/processed/cropstressreg_v16_current/compact/cap2k"
    numeric_path = root / "data/processed/cropstressreg_v16_current/compact/numeric/esm2_protein.npz"
    with overlay_path.open() as handle:
        overlay = {r["row_id"]: r for r in csv.DictReader(handle)}
    records = []
    legacy_counts = Counter()
    assays = Counter()
    exclusions = []
    input_rows = Counter()
    manifest = []
    for stage in ("A", "B"):
        path = input_dir / f"stage{stage}_input.csv"
        manifest.append({"file": path.relative_to(root).as_posix(), "sha256": digest(path)})
        with path.open() as handle:
            for raw in csv.DictReader(handle):
                input_rows[stage] += 1
                old = overlay.get(raw["row_id"], raw) if stage == "B" else raw
                sequence = raw["promoter_seq"].upper()
                if not sequence or set(sequence) - set("ACGTN") or not set(sequence) & set("ACGT"):
                    exclusions.append({"stage": stage, "row_id": raw["row_id"], "reason": "missing_invalid_or_all_unknown_sequence"})
                    continue
                original = old.get("split", "")
                split = original if original in {"train", "val"} else "test" if "holdout" in original or "external" in original or "unseen" in original else "quarantine"
                tier = raw.get("evidence_tier_v13", "")
                legacy_counts[(stage, raw["species"], tier, original)] += 1
                if stage == "B" and raw.get("label_any_stress") == "1":
                    assays[raw.get("evidence_assays_v13", "unspecified")] += 1
                records.append({
                    "record_id": f"legacy_{stage}_{raw['row_id']}", "legacy_row_id": int(raw["row_id"]),
                    "gene_key": raw["gene_key"], "species": raw["species"], "gene_id": raw["gene_id"],
                    "source": raw.get("dataset_ids") or raw.get("v13_row_origin") or f"legacy_stage{stage}",
                    "stage": stage, "split": split, "original_split": original,
                    "family_id": old.get("protein_family_id", ""), "sequence": sequence,
                    "functional_label": 0.0, "functional_mask": False,
                    "evidence": {"tier": tier, "source": raw.get("evidence_references_v13", ""), "legacy_assay": raw.get("evidence_assays_v13", ""), "review_status": "requires_primary_reaudit"},
                    "legacy_positive": raw.get("label_any_stress") == "1", "protein_present": False,
                })
    with np.load(numeric_path, allow_pickle=False) as archive:
        row_ids = archive["row_id"].astype(np.int64)
        embeddings = archive["embeddings"].astype(np.float32)[:, :2560]
        available = archive["protein_available"].astype(bool)
    if len(set(row_ids.tolist())) != len(row_ids) or not np.isfinite(embeddings).all():
        raise ValueError("Legacy embeddings fail row identity or finite-value checks")
    row_index = {int(row_id): index for index, row_id in enumerate(row_ids)}
    aligned_ids, aligned_vectors = [], []
    for row in records:
        index = row_index.get(row["legacy_row_id"])
        if row["stage"] == "B" and index is not None and available[index]:
            row["protein_present"] = True
            aligned_ids.append(row["record_id"])
            aligned_vectors.append(embeddings[index])
    np.savez_compressed(output / "proteins.npz", ids=np.asarray(aligned_ids, dtype=str), embeddings=np.asarray(aligned_vectors, dtype=np.float32))
    with (output / "legacy_records.jsonl").open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    test_keys = {r["gene_key"] for r in records if r["split"] == "test"}
    eligible = [r for r in records if r["split"] in {"train", "val"} and r["gene_key"] not in test_keys and r["species"] not in {"maize", "soybean"}]
    eligible = group_split(eligible)
    pilot_audit = audit_partitions(eligible, strict_family=False, heldout_species=("maize", "soybean"))
    if not pilot_audit["passed"]:
        raise ValueError("Pilot partition audit failed")
    with (output / "pretraining_records.jsonl").open("w") as handle:
        for row in eligible:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "status": "legacy_migration_for_development_not_new_functional_test",
        "inputs": manifest + [{"file": overlay_path.relative_to(root).as_posix(), "sha256": digest(overlay_path)}, {"file": numeric_path.relative_to(root).as_posix(), "sha256": digest(numeric_path)}],
        "records": len(records), "genes": len({r["gene_key"] for r in records}),
        "input_rows_by_stage": dict(input_rows), "exclusions": exclusions,
        "protein_aligned_records": len(aligned_ids), "verified_functional_records": 0,
        "legacy_counts": [{"stage": k[0], "species": k[1], "tier": k[2], "split": k[3], "n": v} for k, v in sorted(legacy_counts.items())],
        "legacy_assays": dict(assays),
        "legacy_partition_audit": audit_partitions(records, strict_family=True),
        "legacy_stageB_partition_audit": audit_partitions([r for r in records if r["stage"] == "B"], strict_family=True),
        "legacy_stageB_by_species": {species: audit_partitions([r for r in records if r["stage"] == "B" and r["species"] == species], strict_family=True) for species in sorted({r["species"] for r in records if r["stage"] == "B"})},
        "pretraining_partition_audit": pilot_audit,
        "pretraining_species": dict(Counter(r["species"] for r in eligible)),
        "interpretation": "Inherited tier labels are retained for provenance and require primary-source re-audit. Unlabeled backgrounds are not explicit negatives. Pilot families are incomplete, so this is not a strict family-transfer benchmark.",
    }
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"records": len(records), "pretraining_records": len(eligible), "protein_aligned_records": len(aligned_ids), "legacy_cross_split_counts": summary["legacy_partition_audit"]["cross_split_counts"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    migrate(args.legacy_root, args.output, args.report)
