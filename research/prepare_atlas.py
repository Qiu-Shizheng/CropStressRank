from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np


def read_matrix(path, require_nonnegative=False):
    with gzip.open(path, "rt") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        first = next(reader)
        if len(first) == len(header) + 1:
            columns = header
        elif len(first) == len(header):
            columns = header[1:]
        else:
            raise ValueError("Unsupported matrix header width")
        ids, values = [], []
        for row in chain((first,), reader):
            if len(row) != len(columns) + 1:
                raise ValueError("Inconsistent matrix row width")
            if not row[0] or not columns or any(not column for column in columns):
                raise ValueError("Missing feature or cell-state identifier")
            ids.append(row[0])
            values.append([float(x) for x in row[1:]])
    matrix = np.asarray(values, dtype=np.float32)
    if len(set(ids)) != len(ids) or len(set(columns)) != len(columns):
        raise ValueError("Duplicate features or cell-state names")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite molecular measurements")
    if require_nonnegative and (matrix < 0).any():
        raise ValueError("Negative values are incompatible with count-scale data")
    return ids, columns, matrix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("research/data/public"))
    p.add_argument("--output", type=Path, default=Path("research/data/atlas_arrays"))
    p.add_argument("--report", type=Path, default=Path("research/reports/atlas_matrices.json"))
    args = p.parse_args()
    paths = [args.root / "rice2025_cis_atlas/rice_ACR_celltype_CPM.txt.gz"] + sorted((args.root / "soybean2025_cell_atlas").glob("*_counts.txt.gz"))
    reports = []
    union = {"soybean_acr": set(), "soybean_gene": set()}
    for path in paths:
        ids, columns, matrix = read_matrix(path)
        out = args.output / path.parent.name / path.name.removesuffix(".txt.gz")
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "values.npy", matrix, allow_pickle=False)
        (out / "features.json").write_text(json.dumps(ids) + "\n")
        (out / "cell_states.json").write_text(json.dumps(columns) + "\n")
        if path.parent.name.startswith("soybean"):
            union["soybean_acr" if "ACR" in path.name else "soybean_gene"].update(ids)
        info = {"resource": path.parent.name, "file": path.name, "features": len(ids), "cell_states": len(columns), "measurement_values": int(matrix.size), "range": [float(matrix.min()), float(matrix.max())], "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dtype": "float32", "zero_fraction": float((matrix == 0).mean()), "negative_values": int((matrix < 0).sum()), "admission": "numeric_integrity_passed_units_and_sequence_alignment_pending", "split_role": "heldout_transfer_candidate" if path.parent.name.startswith("soybean") else "pretraining_candidate", "biological_replicates": "not_inferred_from_cellstate_columns", "transformation": "none; preserve author-provided values", "measurement_units": "requires_author_processing_review", "count_likelihood_allowed": False}
        (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        reports.append(info)
        print(json.dumps(info), flush=True)
    payload = {"matrices": reports, "unique_soybean_acrs_across_tissues": len(union["soybean_acr"]), "unique_soybean_genes_across_tissues": len(union["soybean_gene"]), "same_cell_multiome_pairs": False, "ready_for_sequence_training": False, "remaining": ["Verify author transformation and units; a filename containing CPM is insufficient", "Confirm author assembly and coordinate convention", "Extract version-matched sequence", "Recover replicate-level metadata", "Lock chromosome/source/species partitions"]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
