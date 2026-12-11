from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def names(path):
    with gzip.open(path, "rt") as handle:
        values = [line.rstrip("\n").split("\t")[0] for line in handle if line.strip()]
    if not values or len(set(values)) != len(values):
        raise ValueError("Empty or duplicate feature/barcode identifiers")
    return values


def aggregate_matrix(path, n_genes, n_cells):
    counts = np.zeros(n_genes, dtype=np.int64)
    cell_counts = np.zeros(n_cells, dtype=np.int64)
    with gzip.open(path, "rt") as handle:
        header = handle.readline().strip().lower().split()
        if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"] or header[3] not in {"integer", "real"} or header[4] != "general":
            raise ValueError("Unsupported sparse count matrix format")
        for line in handle:
            if line.startswith("%") or not line.strip():
                continue
            dimensions = tuple(map(int, line.split()))
            break
        else:
            raise ValueError("Missing matrix dimensions")
        if len(dimensions) != 3 or dimensions[:2] != (n_genes, n_cells):
            raise ValueError("Feature and barcode lengths do not match matrix dimensions")
        entries = 0
        for line in handle:
            if not line.strip() or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError("Malformed matrix entry")
            i, j, value = int(parts[0]) - 1, int(parts[1]) - 1, float(parts[2])
            if not 0 <= i < n_genes or not 0 <= j < n_cells or not math.isfinite(value) or value < 0 or not value.is_integer():
                raise ValueError("Out-of-range coordinate or non-integer raw count")
            if value > 2**53:
                raise ValueError("Count exceeds exact numeric range")
            counts[i] += int(value)
            cell_counts[j] += int(value)
            entries += 1
        if entries != dimensions[2]:
            raise ValueError("Stored entry count does not match declared matrix size")
    if not counts.sum() or counts.sum() != cell_counts.sum():
        raise ValueError("Empty matrix or inconsistent count totals")
    return counts, {"genes": n_genes, "cells": n_cells, "stored_entries": entries, "total_counts": int(counts.sum()), "zero_count_cells": int((cell_counts == 0).sum()), "cell_count_median": float(np.median(cell_counts))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Count-audit outputs require new destinations")
    registry = json.loads(args.registry.read_text())
    summaries, measurements, feature_sets = [], [], []
    for sample in registry["samples"]:
        selected = {}
        for suffix in ("genes.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"):
            matches = [args.root / Path(url).name for url in sample["files"] if url.endswith(suffix)]
            if len(matches) != 1 or not matches[0].exists():
                raise ValueError(f"Missing or ambiguous {suffix} for {sample['accession']}")
            selected[suffix] = matches[0]
        genes, barcodes = names(selected["genes.tsv.gz"]), names(selected["barcodes.tsv.gz"])
        counts, summary = aggregate_matrix(selected["matrix.mtx.gz"], len(genes), len(barcodes))
        feature_sets.append(genes)
        measurements.append(dict(zip(genes, counts.tolist())))
        summary.update({"sample": sample["accession"], "title": sample["title"], "characteristics": sample["characteristics"], "file_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in selected.items()}})
        summaries.append(summary)
        print(json.dumps({"sample": sample["accession"], "cells": len(barcodes), "total_counts": summary["total_counts"]}), flush=True)
    union = sorted(set.union(*(set(genes) for genes in feature_sets)))
    matrix = np.asarray([[values.get(gene, 0) for values in measurements] for gene in union], dtype=np.int64)
    observed = np.asarray([[gene in values for values in measurements] for gene in union], dtype=bool)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, gene_ids=np.asarray(union), samples=np.asarray([s["sample"] for s in summaries]), counts=matrix, gene_observed=observed)
    report = {"status": "raw_counts_verified_not_yet_admitted", "samples": summaries, "union_genes": len(union), "matrix_shape": list(matrix.shape), "cells": sum(s["cells"] for s in summaries), "replicates": len(summaries), "aggregation": "whole_sample_pseudobulk_without_cell_type_claim", "absence_is_missing_feature": True, "functional_labels_created": 0, "remaining_gates": ["reference_gene_mapping", "cell_type_annotations_for_cell_intrinsic_responses", "batch_matched_contrasts", "source_and_family_split", "normalization_specification"]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
