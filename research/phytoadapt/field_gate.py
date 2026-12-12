"""Cross-genotype denoising fitted only on Year1 and Year2 response pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.field_transfer import RESEARCH, YEARS, phase, score

SEEDS = (42,43,44)


class ReliabilityGate(nn.Module):
    def __init__(self, uncertainty):
        super().__init__()
        self.uncertainty = uncertainty
        self.net = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32,16),nn.SiLU(), nn.Linear(16,1))

    def forward(self, x):
        inputs = x if self.uncertainty else torch.cat([x[:, :3], torch.zeros_like(x[:,3:])], dim=1)
        return x[:,0] * self.net(inputs.abs()).sigmoid().squeeze(-1)


def features(delta, se):
    if delta.ndim != 1 or se.shape != delta.shape or not np.isfinite(delta).all():
        raise ValueError("Invalid response")
    valid = np.isfinite(se)
    if np.any(se[valid] < 0) or np.isinf(se).any():
        raise ValueError("Invalid uncertainty")
    magnitude = np.abs(delta)
    rms = np.full_like(delta, np.mean(delta**2)**.5)
    middle = np.full_like(delta, np.median(magnitude))
    return np.column_stack([delta, rms, middle, np.where(valid, se, 0.), valid]).astype(np.float32)


def fit(x, seed, uncertainty):
    torch.manual_seed(seed)
    model = ReliabilityGate(uncertainty)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    history = []
    for _ in range(600):
        idx = torch.randint(len(x), (4096,))
        a, b = x[idx].unbind(1)
        loss = ((model(a)-b[:,0]).square() + (model(b)-a[:,0]).square()).mean() / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return model.eval(), [float(block.mean()) for block in np.array_split(history, 12)]


def summary(contexts):
    base = np.asarray([r["scores"]["mean_prior"]["rmse"] for r in contexts])
    result = {"contexts": len(contexts)}
    for key in contexts[0]["scores"]:
        scores = [r["scores"][key] for r in contexts]
        result[key] = {m:float(np.mean([s[m] for s in scores])) for m in scores[0] if all(s[m] is not None for s in scores)}
        result[key]["wins_over_mean"] = int(np.sum(np.asarray([s["rmse"] for s in scores]) < base))
    return result


def evaluate(folder, benchmark, output):
    source = json.loads(benchmark.read_text())
    contexts = source["matched"]
    output.mkdir(parents=True,exist_ok=False)
    keys, views, digests, histories = {}, {}, {}, {}
    for c in contexts:
        path = folder/c["artifact"]
        digests[path.name] = sha256(path)
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["years"]) != YEARS or data["response"].shape != (3,c["genes"]):
                raise ValueError("Unexpected assay design")
            if c["genotype"] not in keys:
                keys[c["genotype"]] = data["gene_id"]
            if not np.array_equal(data["gene_id"],keys[c["genotype"]]):
                raise ValueError("Gene axis changed")
            views[path.name] = torch.from_numpy(np.stack([features(d,s) for d,s in
                                                         zip(data["response"][:2],data["se"][:2])],axis=1))
    if len(keys) != 2 or len(views) != len(contexts) or len(views) != 72:
        raise ValueError("Expected complete 72-context transfer benchmark")
    predictions = {}
    for source_gt in keys:
        train = torch.cat([views[c["artifact"]] for c in contexts if c["genotype"] == source_gt])
        a,b = train[:,:,0].T
        slope = (2 * (a*b).sum() / (a.square()+b.square()).sum()).clamp(0,1)
        models = {}
        histories[source_gt] = {"slope": float(slope)}
        for mode in ("gate", "no_se"):
            models[mode] = []
            for seed in SEEDS:
                model, losses = fit(train, seed, mode == "gate")
                name = f"{source_gt}_{mode}_{seed}"
                histories[source_gt][name] = losses
                torch.save(model.state_dict(), output/(name+".pt"))
                models[mode].append(model)
        with torch.no_grad():
            for c in contexts:
                if c["genotype"] == source_gt:
                    continue
                x = views[c["artifact"]]
                mean = x[:,:,0].mean(1)
                preds = {"zero":torch.zeros_like(mean),"mean_prior":mean,"scalar":mean*slope}
                for key, ensemble in models.items():
                    for seed, model in zip(SEEDS,ensemble):
                        preds[key+str(seed)] = (model(x[:,0])+model(x[:,1]))/2
                    preds[key] = torch.stack([preds[key+str(s)] for s in SEEDS]).mean(0)
                predictions[c["artifact"]] = {name: v.numpy() for name,v in preds.items()}
                np.savez_compressed(output/c["artifact"], **predictions[c["artifact"]])
    results = []
    for c in contexts:
        path = folder/c["artifact"]
        if sha256(path) != digests[path.name]:
            raise ValueError("Changed input")
        with np.load(path, allow_pickle=False) as data:
            target = data["response"][2]
        values = {key:score(target,p) for key,p in predictions[path.name].items()}
        if abs(values["mean_prior"]["rmse"]-c["scores"]["mean_prior"]["rmse"]) > 1e-6:
            raise ValueError("Original contrast mismatch")
        results.append(dict(artifact=path.name, genotype=c["genotype"], phase=phase(c),
                            time_point=c["time_point"], scores=values))
    report = {"setting":"Exploratory after observing Year3 aggregate baselines. Fit only on opposite genotype years 1 and 2.",
              "source_sha256":sha256(benchmark), "worker_sha256":sha256(Path(__file__)), "artifact_sha256":digests,
              "histories": histories, "overall": summary(results), "strata": {}, "contexts":results}
    for k in ("genotype","phase"):
        report["strata"][k] = {v:summary([r for r in results if r[k]==v]) for v in sorted({r[k] for r in results})}
    report["leave_one_date_out"] = {d:summary([r for r in results if r["time_point"]!=d])
                                    for d in sorted({r["time_point"] for r in results})}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["overall"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=RESEARCH/"data/field_transfer")
    p.add_argument("--benchmark", type=Path, default=RESEARCH/"reports/field_transfer.json")
    p.add_argument("--output", type=Path, default=RESEARCH/"runs/field_gate_v1")
    evaluate(**vars(p.parse_args()))
