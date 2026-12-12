"""Use complete earlier seasons to learn an odd, condition-local temporal kernel."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.field_gate import SEEDS, summary
from research.phytoadapt.field_transfer import RESEARCH, YEARS, score


class SeasonalKernel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(13,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))

    def forward(self, x):
        signal, other = x[:,:3], x[:,3:]
        # Response direction and its global reversal share the same temporal weights.
        local = torch.cat([signal.abs(),(signal[:,1:]-signal[:,:1]).abs(),other],1)
        weights = self.gate(local).softmax(-1)[:,:3]
        return (weights * signal).sum(1)


def neighborhood(context, contexts):
    siblings = sorted((c for c in contexts if all(c[k]==context[k] for k in ("genotype","tissue","phase"))),
                      key=lambda r:int(r["time_point"]))
    dates = [int(c["time_point"]) for c in siblings]
    if len(set(dates)) != len(dates):
        raise ValueError("Duplicate time")
    j = dates.index(int(context["time_point"]))
    return [siblings[j],siblings[max(0,j-1)],siblings[min(j+1,len(dates)-1)]]


def assemble(contexts, folder, manifest):
    seen, views, signals = {}, {}, {}
    for row in contexts:
        f = folder/row["artifact"]
        if sha256(f) != manifest[f.name]:
            raise ValueError("Source mismatch")
        with np.load(f,allow_pickle=False) as a:
            if tuple(a["years"]) != YEARS or a["response"].shape[0]!=3:
                raise ValueError("Years changed")
            if not np.array_equal(a["gene_id"], seen.setdefault(row["genotype"],a["gene_id"])):
                raise ValueError("Gene order changed")
            signals[f.name] = a["response"][:2].T.astype(np.float32)
    for row in contexts:
        neighbors = neighborhood(row,contexts)
        x = np.stack([signals[r["artifact"]] for r in neighbors],axis=2)
        rms = np.broadcast_to(np.sqrt((x**2).mean(0,keepdims=True)), x.shape)
        offsets = [abs(int(n["time_point"])-int(row["time_point"]))/7 for n in neighbors[1:]]
        attrs = [*offsets, float(row["tissue"]=="Leaf"),float("Recovery" in row["phase"]),
                 float("Preflowering" in row["phase"])]
        views[row["artifact"]] = torch.from_numpy(np.concatenate(
            [x,rms,np.broadcast_to(np.array(attrs,dtype=np.float32),(*x.shape[:2],5))],axis=2))
    return views


def linear_design(x):
    # Give the linear comparator context-dependent slopes, including all supplied covariates.
    signal = x[:,:3]
    return torch.cat([signal,(signal[:,:,None]*x[:,None,3:]).flatten(1)],1)


def estimate(x, dest, source):
    gram, cross = torch.zeros(27,27,dtype=torch.double), torch.zeros(27,dtype=torch.double)
    for block in x.split(32768):
        for j in (0,1):
            design = linear_design(block[:,j]).double()
            gram += design.T @ design
            cross += design.T @ block[:,1-j,0].double()
    coef = torch.linalg.solve(gram + torch.eye(27),cross).float()
    ensemble, histories = [], {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = SeasonalKernel()
        opt = torch.optim.AdamW(model.parameters(),lr=.003)
        losses = []
        for _ in range(800):
            left, right = x[torch.randint(len(x),(4096,))].unbind(1)
            loss = ((model(left)-right[:,0]).square()+(model(right)-left[:,0]).square()).mean()/2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        histories[str(seed)] = [float(v.mean()) for v in np.array_split(losses,16)]
        ensemble.append(model.eval())
        torch.save(model.state_dict(),dest/f"{source}_{seed}.pt")
    return coef,ensemble,histories


def evaluate():
    folder = RESEARCH/"data/field_transfer"
    base = RESEARCH/"runs/field_gate_v1/report.json"
    prior = json.loads(base.read_text())
    contexts = prior["contexts"]
    design = {c["artifact"]:c for c in json.loads((RESEARCH/"reports/field_transfer.json").read_text())["matched"]}
    contexts = [{**c,"tissue":design[c["artifact"]]["tissue"]} for c in contexts]
    views = assemble(contexts,folder,prior["artifact_sha256"])
    dest = RESEARCH/"runs/field_context_v1"
    dest.mkdir(exist_ok=False)
    histories, predictions = {}, {}
    for source in sorted({c["genotype"] for c in contexts}):
        inputs = torch.cat([views[c["artifact"]] for c in contexts if c["genotype"]==source])
        coef, models, history = estimate(inputs,dest,source)
        histories[source] = {"coef":coef.tolist(),"training":history}
        with torch.inference_mode():
            for c in contexts:
                if c["genotype"]==source:
                    continue
                x = views[c["artifact"]]
                a,b = x.unbind(1)
                p = {"temporal_linear": ((linear_design(a)+linear_design(b)) @ coef / 2).numpy(),
                     "temporal_mean": x[:,:,:3].mean((1,2)).numpy()}
                for model, seed in zip(models,SEEDS):
                    p[f"temporal_{seed}"] = ((model(a)+model(b))/2).numpy()
                p["temporal"] = np.mean([p[f"temporal_{s}"] for s in SEEDS],axis=0)
                predictions[c["artifact"]] = p
                np.savez_compressed(dest/c["artifact"], **p)
    for c in contexts:
        with np.load(folder/c["artifact"],allow_pickle=False) as data:
            y = data["response"][2]
        for k,p in predictions[c["artifact"]].items():
            c["scores"][k] = score(y,p)
    report = {"worker_sha256":sha256(Path(__file__)),"base_sha256":sha256(base),"histories":histories,
              "scope":"Exploratory third season, earlier-season neighbors only. Same field and genotypes.",
              "overall":summary(contexts), "contexts":contexts, "strata":{}}
    for k in ("genotype","phase"):
        report["strata"][k] = {v:summary([c for c in contexts if c[k]==v]) for v in sorted({c[k] for c in contexts})}
    report["date_sensitivity"] = {v:summary([c for c in contexts if c["time_point"]!=v])
                                  for v in sorted({c["time_point"] for c in contexts})}
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print({k:v["rmse"] for k,v in report["overall"].items() if isinstance(v,dict)})


if __name__ == "__main__":
    evaluate()
