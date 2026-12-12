"""Audited annotation retrieval. Unobserved entries are not phenotype negatives."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize, StandardScaler

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.pair_train import ARMS, SEEDS
from research.phytoadapt.phenotype_sources import AGRI_LABELS, citation, snapshot
from research.phytoadapt.response_features import SCHEMA
from research.phytoadapt.response_pairs import TASKS


def metrics(target, score):
    n, k = len(target), int(target.sum())
    if not np.isfinite(score).all() or not 0 <= k <= n:
        raise ValueError("Invalid retrieval data")
    result = {"n": n, "known": k}
    if k == 0 or k == n:
        return result
    budget = math.ceil(n/5)
    cut = np.partition(score, -budget)[-budget]
    above, at = score > cut, score == cut
    hits = float(target[above].sum() + target[at].sum() * (budget-above.sum()) / at.sum())
    ap = float(average_precision_score(target, score))
    return dict(result, ap=ap, ap_lift=ap*n/k, auroc=float(roc_auc_score(target, score)),
                budget=budget, hits=hits, recall=hits/k, chance=budget/n)


def rap_labels(rows):
    agri, meta = snapshot("agri_genes")
    dev = {p for r in rows if r["split"] != "rice" for p in r["pmids"]}
    sites, overlap, labels = set(), set(), {}
    for row in agri:
        gene = row["locus"]
        sites.add(gene)
        refs = {citation(k, v) for k, v in (row["references"] or {}).items()} - {None}
        if refs & dev:
            overlap.add(gene)
        if not refs:
            continue
        tags = {s.strip() for s in row["traits"].split(";")}
        for stress, label in AGRI_LABELS.items():
            if f"ストレス耐性（{label}）" in tags:
                labels.setdefault(gene, set()).add("water_deprivation" if stress == "drought" else stress)
    masks = []
    y = []
    for r in rows:
        gene = r["gene"]
        valid = r["split"] == "rice" and not r["target"][0] and gene not in overlap
        masks.append((valid, valid and gene in sites, valid and r["distant"]))
        signals = labels.get(gene, set())
        y.append([int(bool(signals - {"submergence"})), *[int(t in signals) for t in TASKS[1:]]])
    return np.asarray(y), np.array(masks).T, {"agri_sha256": meta["sha256"], "shared_pmid_loci": len(overlap),
                                             "citation_linked_target_loci": sum(bool(t-{"submergence"}) for t in labels.values())}


def controls(rows, folder, y, train):
    counts = np.load(folder / "words.npz", allow_pickle=False)
    pieces = []
    for key, (alphabet, widths, _) in SCHEMA.items():
        array = counts[key].sum(1, dtype=np.float32)
        for x in np.split(array, np.cumsum([len(alphabet)**k for k in widths])[:-1], axis=1):
            pieces.append(normalize(csr_matrix(np.sqrt(x))))
    composition = np.asarray([[math.log(len(r["aa"])), math.log(len(r["dna"])),
                               (r["dna"].count("C")+r["dna"].count("G"))/len(r["dna"])] for r in rows])
    simple = StandardScaler().fit(composition[train]).transform(composition)
    for name, features in (("size_gc_control", simple), ("word_logistic", hstack(pieces, format="csr"))):
        pred = []
        for target in y.T:
            model = LogisticRegression(C=1, class_weight="balanced", solver="liblinear", max_iter=500, random_state=42)
            model.fit(features[train], target[train])
            if model.n_iter_.max() >= 500:
                raise ValueError("Unconverged baseline")
            pred.append(model.predict_proba(features)[:, 1])
        yield name, np.stack(pred, axis=1)


def cluster_interval(y, prediction, cluster, draws=1000):
    # Reuse the exact rank order across whole-component bootstrap samples.
    _, ids = np.unique(cluster, return_inverse=True)
    n = int(ids.max())+1
    rng = np.random.default_rng(42)
    scores = []
    order = np.argsort(-prediction, kind="stable")
    boundaries = np.r_[np.where(np.diff(prediction[order]) != 0)[0], len(y)-1]
    npos = y[order]
    for _ in range(draws):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[ids[order]]
        mass = np.cumsum(w)[boundaries]
        pos = np.cumsum(w*npos)[boundaries]
        if pos[-1] == 0 or pos[-1] == mass[-1]:
            continue
        limit = math.ceil(mass[-1]/5)
        i = np.searchsorted(mass, limit)
        low, before = (mass[i-1], pos[i-1]) if i else (0, 0)
        hits = before + (pos[i]-before)*(limit-low)/(mass[i]-low)
        ap = ((np.diff(pos, prepend=0)*pos)/mass.clip(1)).sum()/pos[-1]
        scores.append([ap, ap*mass[-1]/pos[-1], hits/pos[-1]])
    if not scores:
        raise ValueError("No valid bootstrap draws")
    return {"valid_draws": len(scores), "bounds_ap_lift_recall": np.percentile(scores,[2.5,97.5],axis=0).T.tolist()}


def evaluate(folder, run):
    report = json.loads((run / "training.json").read_text())
    path = folder / "rows.jsonl"
    if report["rows_sha256"] != sha256(path) or report["features_sha256"] != sha256(folder / "words.npz"):
        raise ValueError("Mismatched evidence")
    for name, digest in report["predictions"].items():
        if sha256(run/name) != digest:
            raise ValueError("Prediction checksum mismatch")
    rows = [json.loads(line) for line in path.open()]
    y = np.asarray([r["target"] for r in rows])
    val, rice, train = [np.array([r["split"] == s for r in rows]) for s in ("val","rice","train")]
    dist, imp = [np.array([r[k] for r in rows]) for k in ("distant","imp")]
    cluster = np.array([r["component"] for r in rows])
    rap, (all_rap, agri, distant), report["rap"] = rap_labels(rows)
    scopes = {"development": (val, y), "go_rice": (rice, y), "go_distant": (rice & dist, y),
              "go_studied": (rice & imp, y), "rap_rice": (all_rap, rap), "rap_distant": (distant, rap),
              "rap_agricultural": (agri, rap)}
    results, arrays = {}, {}
    for name in ARMS:
        for seed in SEEDS:
            arrays[f"{seed}_{name}"] = np.load(run / f"{seed}_{name}.npy", allow_pickle=False)
        arrays[name] = np.mean([arrays[f"{seed}_{name}"] for seed in SEEDS], axis=0)
    arrays.update(controls(rows, folder, y, train))
    for scope, (mask, truth) in scopes.items():
        result = {}
        for name, pred in arrays.items():
            result[name] = {task: metrics(truth[mask,i],pred[mask,i]) for i,task in enumerate(TASKS)
                            if not (scope.startswith("rap_") and task in ("osmotic", "oxidative"))}
            if name in {"paired_conditional", "word_logistic", "scratch_conditional"}:
                result[name]["interval"] = cluster_interval(truth[mask,0], pred[mask,0], cluster[mask])
        results[scope] = result
        print(scope, {name: [item["response"]["known"], round(item["response"]["ap_lift"], 3),
                             item["response"]["hits"]] for name,item in result.items() if not name[0].isdigit()})
    report["scores"] = results
    report["evaluator_sha256"] = sha256(Path(__file__))
    report["interpretation"] = "GO mutant-phenotype process annotation retrieval and RAP-DB catalogue enrichment only"
    with (run/"rankings.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["gene", "scope", "target", "known", "score", "rank", "total"])
        for scope, (mask, truth) in scopes.items():
            for i, key in enumerate(TASKS):
                if scope.startswith("rap_") and key in ("osmotic","oxidative"):
                    continue
                score = arrays["paired_conditional"][:,i]
                indices = np.where(mask)[0]
                order = indices[np.argsort(-score[indices], kind="stable")]
                for rank, idx in enumerate(order, 1):
                    writer.writerow([rows[idx]["gene"],scope,key,truth[idx,i],score[idx],rank,len(order)])
    (run / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    evaluate(args.folder, args.run)
