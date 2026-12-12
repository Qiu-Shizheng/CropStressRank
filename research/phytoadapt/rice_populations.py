"""GSE313726: batch-matched response reproducibility after exact cell assignment."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.prepare_rice_contrasts import CONDITIONS, build_pairs
from research.phytoadapt.rice_recovery_v2_audit import index_raw, join, rows

ROOT = Path(__file__).resolve().parents[1]


def populations(matrix, index):
    if matrix.shape[1] != len(index) or not np.isin(index, np.arange(-1,14)).all():
        raise ValueError("Invalid cell assignment")
    labels = np.arange(14)
    mask = np.asarray(index)[:,None] == labels[None,:]
    if not mask.any(axis=0).all():
        raise ValueError("Missing population")
    values = matrix @ mask.astype(np.int64)
    selected = np.asarray(matrix.sum(axis=0)).ravel()[mask.any(axis=1)].sum()
    if values.sum() != selected or values.min() < 0:
        raise ValueError("Aggregation error")
    return values


def run(qc, author, out):
    meta = json.loads((ROOT / "reports/rice_recovery_v2.json").read_text())
    audit = json.loads((ROOT / "reports/phytoadapt_rice_counts.json").read_text())
    if sha256(qc) != meta["raw_column_table_sha256"] or sha256(author) != meta["metadata_sha256"]:
        raise ValueError("Fingerprint mismatch")
    expected = {s["sample"]:s for s in audit["samples"]}
    raw, libraries = index_raw(rows(qc), expected)
    hit, _ = join(raw, libraries, rows(author))
    if len(hit) != meta["exact_matches"]:
        raise ValueError("Membership changed")
    labels = sorted(meta["CellAnnotation"])
    samples = np.asarray(list(expected))
    registry = json.loads(Path(__file__).with_name("rice2026_registry.json").read_text())
    pairs = build_pairs(audit, registry, samples)
    tables, common, sizes = [], None, []
    for gsm in samples:
        folder = ROOT / "data/public/rice2026_drought_salinity_leaf"
        inputs = {}
        for ext, digest in expected[gsm]["file_sha256"].items():
            p, = folder.glob(gsm + "_*." + ext)
            if sha256(p) != digest:
                raise ValueError("Raw matrix files changed")
            inputs[ext] = p
        with gzip.open(inputs["genes.tsv.gz"], "rt") as f:
            genes = [x.split("\t")[0] for x in f]
        with gzip.open(inputs["barcodes.tsv.gz"], "rt") as f:
            barcodes = f.read().splitlines()
        if len(genes) != len(set(genes)) or len(set(barcodes)) != len(barcodes):
            raise ValueError("Duplicate gene or barcode")
        with gzip.open(inputs["matrix.mtx.gz"], "rb") as f, threadpool_limits(limits=2):
            matrix = mmread(f).tocsr()
        index = np.asarray([labels.index(hit[gsm,b][2]) if (gsm,b) in hit else -1 for b in barcodes])
        values = populations(matrix, index)
        sizes.append(np.bincount(index+1,minlength=15)[1:])
        table = np.column_stack([values,values.sum(1),np.asarray(matrix.sum(1)).ravel()])
        tables.append((dict(zip(genes, range(len(genes)))),table))
        common = set(genes) if common is None else common & set(genes)
        print(gsm, values.sum(), flush=True)
    common = sorted(common)
    if not common:
        raise ValueError("Missing shared gene axis")
    denom = np.stack([table.sum(0) for ids, table in tables])
    if (denom <= 0).any():
        raise ValueError("Empty library")
    counts = np.stack([table[[ids[gene] for gene in common]] for ids,table in tables])
    cpm = 1e6 * counts / denom[:,None,:]
    expr = np.log2(1 + cpm)
    delta = np.stack([[expr[p["treatment_index"]]-expr[p["control_index"]] for p in pair] for pair in pairs])
    labels += ["author_retained_pool", "deposited_pool"]
    results = {"study":"GSE313726", "nuclei":len(hit), "genes_common_to_all":len(common),
               "membership_metadata":sha256(author), "all_nuclei_training_admitted":False,
               "labels":labels, "pairs":pairs, "replicate_correlation":{}, "worker":sha256(Path(__file__))}
    for j, name in enumerate(labels):
        sizes_j = np.array(sizes)[:,j] if j < 14 else None
        stats = {"min_nuclei":int(sizes_j.min()) if j < 14 else None}
        for k, key in enumerate(CONDITIONS):
            a,b = delta[k,:,:,j]
            if not np.isfinite(a+b).all() or min(np.ptp(a),np.ptp(b)) == 0:
                raise ValueError("Invalid replicate")
            stats[key] = {"pearson":float(np.corrcoef(a,b)[0,1]), "spearman":float(spearmanr(a,b).statistic),
                          "fraction_both_zero":float(((a==0)&(b==0)).mean())}
        results["replicate_correlation"][name] = stats
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "population.npz", sample=samples, gene=np.asarray(common), labels=np.array(labels),
                        conditions=np.asarray(CONDITIONS),counts=counts,library_totals=denom,delta=delta,nuclei=np.asarray(sizes))
    (out / "report.json").write_text(json.dumps(results, indent=2,allow_nan=False)+"\n")
    print(len(common), [np.median([results["replicate_correlation"][label][key]["pearson"]
                                   for label in labels[:14]]) for key in CONDITIONS])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("qc","author","out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
