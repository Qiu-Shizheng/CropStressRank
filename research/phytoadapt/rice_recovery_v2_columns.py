"""Recover per-column QC fingerprints, not expression targets, from GEO MEX."""

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits


def require(valid, message):
    if not valid:
        raise ValueError(message)


def columns(folder, sample):
    gsm = sample["sample"]
    inputs = {}
    for extension, digest in sample["file_sha256"].items():
        path, = folder.glob(gsm + "_*." + extension)
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "Changed " + gsm)
        inputs[extension] = path
    with gzip.open(inputs["barcodes.tsv.gz"], "rt") as f:
        barcodes = f.read().splitlines()
    require(len(barcodes) == len(set(barcodes)) == sample["cells"], "Nonunique or missing barcodes")
    require(all(re.fullmatch("[ACGT]{16}", b) for b in barcodes), "Unexpected barcode")
    with gzip.open(inputs["genes.tsv.gz"], "rt") as f:
        plastid = np.array([line.startswith("Pt-") for line in f], dtype=np.int64)
    with gzip.open(inputs["matrix.mtx.gz"], "rb") as f, threadpool_limits(limits=1):
        matrix = mmread(f).tocsc()
    require(matrix.shape == (sample["genes"], len(barcodes)) and len(plastid) == matrix.shape[0],
            "Matrix dimensions changed")
    require(matrix.nnz == sample["stored_entries"] and matrix.dtype.kind == "i"
            and matrix.data.min() > 0 and matrix.sum() == sample["total_counts"], "Invalid matrix")
    totals = np.asarray(matrix.sum(axis=0)).ravel()
    features = np.diff(matrix.indptr)
    pt = matrix.T @ plastid
    label = inputs["barcodes.tsv.gz"].name.split("_", 1)[1].split(".barcodes.")[0]
    for i, barcode in enumerate(barcodes):
        yield gsm, label, i + 1, barcode, totals[i], features[i], pt[i]


if __name__ == "__main__":
    require(os.environ.get("SLURM_JOB_PARTITION") in ("q04", "q05"), "Requires q04/q05")
    os.umask(0o077)
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/public/rice2026_drought_salinity_leaf"
    samples = json.loads((root / "reports/phytoadapt_rice_counts.json").read_text())["samples"]
    out = root / "data/rice_recovery_v2" / ("columns_" + os.environ["SLURM_JOB_ID"])
    out.mkdir()
    with gzip.open(out / "raw.csv.gz", "xt") as f:
        writer = csv.writer(f)
        writer.writerow(["gsm", "library", "column", "barcode", "umi", "features", "pt"])
        for sample in samples:
            writer.writerows(columns(raw, sample))
            print(sample["sample"], sample["cells"], flush=True)
