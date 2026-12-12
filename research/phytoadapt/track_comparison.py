"""Same-input baselines and paired component bootstrap for the follow-up."""
import json
import math
from pathlib import Path

import numpy as np

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.pair_eval import controls, metrics, rap_labels
from research.phytoadapt.pair_train import SEEDS
from research.phytoadapt.response_pairs import TASKS
from research.phytoadapt.track_snapshot import FOLDER
from research.phytoadapt.track_transfer import subsets, STRATEGIES

ROOT = Path(__file__).resolve().parents[1]


def rank_statistics(truth, score, weight):
    order = np.argsort(-score,kind="stable")
    ends = np.r_[np.where(np.diff(score[order])!=0)[0],len(order)-1]
    labels = truth[order]
    def evaluate(w):
        mass = np.cumsum(w[order])[ends]
        hits = np.cumsum(w[order]*labels)[ends]
        if not 0 < hits[-1] < mass[-1]:
            return None
        budget = math.ceil(mass[-1]/5)
        j = np.searchsorted(mass,budget)
        lo, prev = (mass[j-1],hits[j-1]) if j else (0,0)
        top = prev+(hits[j]-prev)*(budget-lo)/(mass[j]-lo)
        ap = (hits*np.diff(hits,prepend=0)/mass.clip(1)).sum()/hits[-1]
        return np.array([ap,ap*mass[-1]/hits[-1],top/hits[-1]])
    return evaluate if weight is None else evaluate(weight)


def bootstrap(truth, scores, ids, repeats=1000):
    rng = np.random.default_rng(42)
    _, indices = np.unique(ids,return_inverse=True)
    n = int(indices.max())+1
    fn = {k:rank_statistics(truth,v,None) for k,v in scores.items()}
    draws = []
    for _ in range(repeats):
        w = np.bincount(rng.integers(0,n,n),minlength=n)[indices]
        point = [evaluate(w) for evaluate in fn.values()]
        if all(p is not None for p in point):
            draws.append(point)
    matrix = np.stack(draws)
    def interval(x):
        return np.percentile(x,[2.5,97.5],axis=0).T.tolist()
    return {"valid":len(draws),"component_count":n,"bounds":{k:interval(matrix[:,i]) for i,k in enumerate(scores)},
            "observed_minus_comparator":{k:interval(matrix[:,0]-matrix[:,i]) for i,k in enumerate(scores) if i}}


def run():
    source = ROOT/"reports/transfer/measurement.json"
    report = json.loads(source.read_text())
    folder = ROOT/"runs/measurement_transfer_v1"
    base = ROOT/"data/response_pairs_v1"
    if sha256(base/"rows.jsonl")!=report["rows_sha256"] or sha256(FOLDER/"targets.npz")!=report["signals_sha256"]:
        raise ValueError("Input changed")
    for key,digest in report["prediction_sha256"].items():
        if sha256(folder/key)!=digest:
            raise ValueError("Prediction changed")
    rows = [json.loads(line) for line in (base/"rows.jsonl").open()]
    signals = np.load(FOLDER/"targets.npz")
    train,_ = subsets(rows,signals["targets"],signals["split"])
    y = np.array([r["target"] for r in rows])
    rice = np.array([r["split"]=="rice" for r in rows])
    component = np.array([r["component"] for r in rows])
    rap,(all_rap,agri,distant),_ = rap_labels(rows)
    scores = {k:np.mean([np.load(folder/f"{k}_{s}.npy") for s in SEEDS],axis=0) for k in STRATEGIES}
    scores.update(controls(rows,base,y,train))
    result = {"worker":sha256(Path(__file__)), "parent":sha256(source),
              "training_targets":y[train].sum(0).tolist(),"bounds_order":["AP","lift","recall"],"scopes":{}}
    for scope,mask,target in (("rap",all_rap,rap),("go",rice,y),("agri",agri,rap),("distant",distant,rap)):
        summary = {k:{task:metrics(target[mask,i],pred[mask,i]) for i,task in enumerate(TASKS) if scope=="go" or i<5}
                   for k,pred in scores.items()}
        for k in STRATEGIES:
            if summary[k]!=report["scores"][k+"_ensemble"][scope]:
                raise ValueError("Result changed")
        ci = bootstrap(target[mask,0],{k:v[mask,0] for k,v in scores.items()},component[mask])
        result["scopes"][scope] = {"scores":summary,"intervals":ci}
        print(scope,summary["word_logistic"]["response"],ci["observed_minus_comparator"]["scratch"][-1],flush=True)
    (ROOT/"reports/transfer/measurement_controls.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
