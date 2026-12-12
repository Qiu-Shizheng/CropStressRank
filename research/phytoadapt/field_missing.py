"""Apply frozen temporal predictors to the full complement of previously unscored Year3 contrasts."""
import json
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.field_context import SeasonalKernel, linear_design
from research.phytoadapt.field_gate import SEEDS
from research.phytoadapt.field_transfer import RESEARCH, MATRICES, COUNTS, verified_inputs, design, contrast, read_matrix, phase, score


def bracket(times, target):
    if not times:
        return {}
    before = max((d for d in times if d <= target), default=min(times))
    after = min((d for d in times if d >= target), default=max(times))
    if before == after:
        return {before:1.}
    p = (target-before)/(after-before)
    return {before:1-p, after:p}


def predict_at(history, target, row, models, coef):
    dates = sorted(history)
    mixed = {}
    weights = bracket(dates,target)
    for center,w in weights.items():
        i = dates.index(center)
        nearby = [center,dates[max(0,i-1)],dates[min(len(dates)-1,i+1)]]
        x = np.stack([history[d] for d in nearby],axis=1).astype(np.float32)
        rms = np.broadcast_to(np.sqrt((x**2).mean(0,keepdims=True)),x.shape)
        attrs = [abs(d-center)/7 for d in nearby[1:]]+[row["tissue"]=="Leaf",row["status"]=="Recovery",
                                                      row["condition"]=="Preflowering"]
        features = torch.from_numpy(np.concatenate([x,rms,np.broadcast_to(np.array(attrs,np.float32),(len(x),5))],1))
        methods = {"interpolate":x[:,0], "mean3":x.mean(1),
                   "temporal_linear":(linear_design(features) @ coef).numpy(),
                   "temporal":torch.stack([m(features) for m in models]).mean(0).numpy()}
        for key,value in methods.items():
            mixed[key] = mixed.get(key,0)+w*value
    return mixed, weights


@torch.no_grad()
def run():
    folder = RESEARCH/"runs/field_context_v1"
    output = RESEARCH/"runs/field_missing_v1"
    output.mkdir(exist_ok=False)
    train = json.loads((folder/"report.json").read_text())
    if train["worker_sha256"] != sha256(Path(__file__).with_name("field_context.py")):
        raise ValueError("Temporal kernel implementation changed")
    source, _ = verified_inputs()
    data, tasks, files = {}, [], {}
    for filename, rows in source.items():
        other, = set(MATRICES.values()) - {MATRICES[filename]}
        models = []
        for seed in SEEDS:
            m = SeasonalKernel()
            file = folder/f"{other}_{seed}.pt"
            files[file.name] = sha256(file)
            m.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
            models.append(m.eval())
        coef = torch.tensor(train["histories"][other]["coef"])
        genes, matrix, _ = read_matrix(COUNTS/filename,rows)
        data[filename] = matrix
        cells = list(design(rows))
        for row,arms in cells:
            if not row["missing"] or not all(arms[2]):
                continue
            key = f"{row['genotype']}_{row['tissue']}_{row['condition']}_{row['time_point']}.npz"
            if (folder/key).exists():
                raise ValueError("Previously scored context")
            histories, weights = [], []
            for year in range(2):
                past = {int(c["time_point"]):contrast(matrix,*a[year])[0] for c,a in cells
                        if c["tissue"] == row["tissue"] and phase(c)==phase(row) and all(a[year])}
                preds, used = predict_at(past,int(row["time_point"]),row,models,coef)
                if preds:
                    histories.append(preds)
                weights.append(used)
            zero = np.zeros(len(genes))
            predictions = {"zero":zero}
            for method in ("interpolate","mean3","temporal_linear","temporal"):
                predictions[method] = np.mean([h[method] for h in histories],axis=0) if histories else zero
            if not histories and row["status"]!="Watered":
                raise ValueError("Unexpected missing historical stratum")
            np.savez_compressed(output/key,gene_id=genes,**predictions)
            tasks.append((filename,arms[2],dict(**row,artifact=key,phase=phase(row),history_weights=weights,
                                              abstained=not histories,training_genotype=other),predictions))
    if len(tasks)!=30 or len({r["artifact"] for _,_,r,_ in tasks})!=30:
        raise ValueError("Unrecognized complement")
    contexts = []
    for filename, heldout, row, predictions in tasks:
        target = contrast(data[filename],*heldout)[0]
        row["scores"] = {key:score(target,v) for key,v in predictions.items()}
        contexts.append(row)
    def aggregate(group):
        result = {"n":len(group),"gene_contexts":sum(len(data[f][0]) for f,_,r,_ in tasks if r in group)}
        for method in contexts[0]["scores"]:
            values = [r["scores"][method] for r in group]
            result[method] = {}
            for key in values[0]:
                valid = [v[key] for v in values if v[key] is not None]
                result[method][key] = float(np.mean(valid)) if valid else None
            result[method]["wins_vs_linear"] = sum(v["rmse"] < r["scores"]["temporal_linear"]["rmse"]
                                                  for v,r in zip(values,group))
        return result
    report = {"worker_sha256":sha256(Path(__file__)), "source":sha256(folder/"report.json"),"models":files,
              "scope":"Earlier years only, same field. New target times can share plots and controls with prior analysis.",
              "overall":aggregate(contexts),"covered":aggregate([r for r in contexts if not r["abstained"]]),
              "phase":{s:aggregate([r for r in contexts if r["phase"]==s]) for s in sorted({phase(r) for r in contexts})},
              "contexts":contexts}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["overall"],report["covered"])


if __name__ == "__main__":
    run()
