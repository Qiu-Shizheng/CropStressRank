"""CPU inference with the fixed StudySet ensembles and pre-aggregated history tokens."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_repeat as sr
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.study_scores import ensemble
from research.phytoadapt.study_train import predict

BUNDLE = Path(__file__).resolve().parent/"study_bundle"
FIELDS = ["gene", "source", "delta", "se", "spread", "intensity", "same_tissue"]
EXPANDED = [*FIELDS, "control", "product", "variance"]
FOLDS = ("arabidopsis", "maize", "rice")


def inputs(path, target):
    groups, sources = {}, {}
    if not target.strip() or target != target.strip():
        raise ValueError("Missing or invalid target")
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (FIELDS, EXPANDED):
            raise ValueError(f"Expected {FIELDS} or {EXPANDED}")
        for row in reader:
            gene, source = row["gene"], row["source"]
            if (not gene or not source or gene != gene.strip() or source != source.strip()
                    or source.casefold() == target.casefold() or None in row or None in row.values()):
                raise ValueError("Unexpected input or target leakage")
            token = np.array([float(row[k]) for k in reader.fieldnames[2:]], dtype=np.float32)
            if not np.isfinite(token).all() or np.any(token[1:4] < 0) or token[4] not in (0,1):
                raise ValueError("Bad token values")
            if len(token) == 8 and (token[5]<0 or token[7]<0 or
                                    not np.isclose(token[6],token[0]**2-token[7],atol=1.e-5)):
                raise ValueError("Inconsistent split-product token")
            if sources.setdefault(source, tuple(token[3:5])) != tuple(token[3:5]):
                raise ValueError("Inconsistent study metadata")
            group = groups.setdefault(gene, {})
            if source in group:
                raise ValueError("Repeated gene-source pair")
            group[source] = token
    if not 2 <= len(sources) <= 7 or any(set(r) != set(sources) for r in groups.values()):
        raise ValueError("Expected the same two to seven historical groups for each gene")
    return list(groups), np.array([[r[s] for s in sorted(sources)] for r in groups.values()])


def infer(x, fold, folder=BUNDLE):
    info = json.loads((folder/"manifest.json").read_text())
    if info["model"] != sha256(Path(sm.__file__)):
        raise ValueError("Changed model implementation")
    results, ranks = [], []
    expanded = x.shape[-1] == 8
    if expanded:
        extra = json.loads((folder/"repeat.json").read_text())
        if fold == "other" or extra["trainer"] != sha256(Path(sr.__file__)) or x.shape[1] != 6:
            raise ValueError("RepeatSet requires a supported fold and six studies")
    for held in FOLDS if fold == "other" else [fold]:
        if held not in FOLDS:
            raise ValueError("Unknown fold")
        for seed in sm.SEEDS:
            file = folder/f"{held}_history_{seed}.npz"
            if info["weights"][file.name] != sha256(file):
                raise ValueError("Changed weights")
            with np.load(file, allow_pickle=False) as f:
                model = sm.StudySet("history")
                model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
            results.append(predict(model.eval(), x[:,:,:5]))
            if expanded:
                file = folder/f"{held}_repeat_{seed}.npz"
                if extra["weights"][file.name] != sha256(file):
                    raise ValueError("Changed RepeatSet weights")
                with np.load(file, allow_pickle=False) as f:
                    ranker = sr.RepeatSet("repeat")
                    ranker.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
                ranks.append(sr.predict(ranker.eval(), x))
    mu, sigma = ensemble(np.stack(results))
    columns = [mu, sigma, np.hypot(mu, sigma)]
    if expanded:
        columns.append(np.mean(ranks, 0))
    return np.column_stack(columns)


def save(genes, result, output):
    order = np.argsort(-result[:,-1], kind="stable")
    with output.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["gene", "delta", "error_scale", "response_priority", "repeat_score"][:result.shape[1]+1])
        for i in order:
            w.writerow([genes[i], *(f"{v:.7g}" for v in result[i])])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--held", choices=(*FOLDS, "other"), required=True)
    p.add_argument("--target", required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    names, features = inputs(args.input, args.target)
    save(names, infer(features, args.held), args.output)
