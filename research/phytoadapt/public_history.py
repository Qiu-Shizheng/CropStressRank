"""Rebuild inference inputs from one pinned public TPM matrix without target measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_repeat as sr
from research.phytoadapt import study_predict as api
from research.phytoadapt.audit_homology import sha256


def selected(rows, target, tissue):
    if not any(r["source"] == target and r["tissue"] == tissue for r in rows):
        raise ValueError("Unknown study-tissue combination")
    other = sorted({r["source"] for r in rows} - {target})
    supports = {}
    for name in other:
        sources = [r for r in rows if r["source"] == name]
        match = [r for r in sources if r["tissue"] == tissue]
        supports[name] = (match or sources, bool(match))
    return supports


def contrast(row, values):
    arms = []
    for arm in ("control", "drought"):
        if len(row[arm]) < 2:
            raise ValueError("Missing biological replication")
        arms.append(np.stack([np.log2(1 + np.stack([values[k] for k in runs]).mean(0))
                              for runs in row[arm].values()]))
    a, b = arms
    return np.stack((b.mean(0)-a.mean(0), np.sqrt(b.var(0,ddof=1)/len(b)+a.var(0,ddof=1)/len(a)),a.mean(0)))


def build(species, target, tissue, tpm):
    report = sm.ROOT/"reports/study"
    path = report/"cohort.json"
    training = api.BUNDLE/"training.json"
    if sha256(training) != json.loads((api.BUNDLE/"manifest.json").read_text())["fits"]:
        raise ValueError("Training manifest changed")
    if sha256(path) != json.loads(training.read_text())["cohort"]:
        raise ValueError("Cohort changed")
    meta = json.loads(path.read_text())["species"][species]
    if sha256(tpm) != meta["source"]["sha256"]:
        raise ValueError("Unknown TPM release")
    support = selected(meta["contrasts"], target, tissue)
    runs = sorted({k for group,_ in support.values() for row in group for arm in ("control","drought")
                   for reps in row[arm].values() for k in reps})
    genes, counts = [], []
    with tpm.open() as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        columns = [header.index(k) for k in runs]
        for row in reader:
            genes.append(row[0])
            counts.append([row[i] for i in columns])
    values = dict(zip(runs, np.array(counts, np.float32).T.copy()))
    tokens = []
    for rows, same in support.values():
        obs = np.stack([contrast(r, values) for r in rows])
        d, v, level = sr.aggregate(obs)
        tokens.append(np.column_stack((sm.token(obs, same), level, d*d-v, v)))
    features = np.stack(tokens, 1)
    return genes, features, list(support)


def main(species, target, tissue, tpm, output):
    genes, x, names = build(species, target, tissue, tpm)
    with output.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(api.EXPANDED)
        for gene, history in zip(genes, x):
            for name, token in zip(names, history):
                w.writerow([gene, name, *token])
    print(len(genes), "genes;", len(names), "historical studies")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--species", choices=api.FOLDS, required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--tissue", required=True)
    p.add_argument("tpm", type=Path)
    p.add_argument("output", type=Path)
    main(**vars(p.parse_args()))
