"""Stress specificity, residual candidate sets and size/GC-matched unlabelled retrieval."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.pair_eval import metrics, rap_labels
from research.phytoadapt.pair_train import ARMS, SEEDS
from research.phytoadapt.response_pairs import TASKS

ROOT = Path(__file__).resolve().parents[1]


def matched(composition, known, component, scores, neighbors=20):
    background = np.flatnonzero(~known)
    normalized = (composition-composition.mean(0))/composition.std(0).clip(.001)
    tree = cKDTree(normalized[background])
    concordance, distances = [], []
    for i in np.flatnonzero(known):
        distance, ids = tree.query(normalized[i], k=min(len(background),neighbors+200))
        idx = background[ids]
        keep = np.flatnonzero(component[idx]!=component[i])[:neighbors]
        if len(keep)!=neighbors:
            raise ValueError("Insufficient unlabelled matches")
        diff = scores[i]-scores[idx[keep]]
        concordance.append(float(((diff>0)+.5*(diff==0)).mean()))
        distances.extend(distance[keep])
    return {"concordance":float(np.mean(concordance)), "median_distance":float(np.median(distances)),
            "max_distance":float(np.max(distances)), "queries":len(concordance),"neighbors":neighbors}


def diagnostic():
    run = ROOT/"runs/response_pairs_v1"
    path = ROOT/"data/response_pairs_v1/rows.jsonl"
    old = json.loads((run/"evaluation.json").read_text())
    if old["rows_sha256"] != sha256(path):
        raise ValueError("Row order changed")
    rows = [json.loads(line) for line in path.open()]
    y, (all_rap, agri, _), checks = rap_labels(rows)
    if checks != old["rap"]:
        raise ValueError("Catalogue changed")
    size = np.asarray([[np.log(len(r["dna"])), np.log(len(r["aa"])),
                        (r["dna"].count("C")+r["dna"].count("G"))/len(r["dna"])] for r in rows])
    ids = np.array([r["component"] for r in rows])
    report = {"source":sha256(run/"evaluation.json"), "worker":sha256(Path(__file__)), "models":{}}
    for model in ARMS:
        paths = [run/f"{s}_{model}.npy" for s in SEEDS]
        if not all(sha256(p)==old["predictions"][p.name] for p in paths):
            raise ValueError("Changed predictions")
        score = np.mean([np.load(p,allow_pickle=False) for p in paths],axis=0)
        result = {}
        for scope,mask in (("rap_rice",all_rap),("rap_agricultural",agri),("rap_other_types",all_rap & (y[:,0]==1))):
            summary = {}
            for j,name in enumerate(TASKS[1:5],1):
                label = y[mask,j]
                summary[name] = {TASKS[i]:metrics(label,score[mask,i]) for i in range(5)}
                if scope!="rap_other_types" and summary[name][name]!=old["scores"][scope][model][name]:
                    raise ValueError("Primary result not reproduced")
            result[scope] = summary
        result["size_match"] = matched(size[all_rap], y[all_rap,0].astype(bool),ids[all_rap],score[all_rap,0])
        report["models"][model] = result
    dest = ROOT/"reports/transfer/specificity.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    main = report["models"][old["primary"]]
    for scope,summary in main.items():
        if scope!="size_match":
            print(scope,{k:[v[k]["hits"],v["response"]["hits"],round(v[k]["auroc"],3),
                            round(v["response"]["auroc"],3)] for k,v in summary.items()})
        else:
            print(summary)


if __name__ == "__main__":
    diagnostic()
