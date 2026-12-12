"""Measurement-informed warm starts and shuffled-target controls on identical genes."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.pair_eval import metrics, rap_labels
from research.phytoadapt.pair_model import PairReadout, alignment, objective
from research.phytoadapt.pair_train import SEEDS, features
from research.phytoadapt.track_snapshot import FOLDER

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ("observed","permuted","alignment","scratch")


def subsets(rows, signal, split):
    valid = np.isfinite(signal).all(1)
    source = np.asarray([r["split"] for r in rows])
    train = (source=="train") & valid & (split=="train")
    evaluation = {"arabidopsis_component": (source=="val") & valid,
                  "arabidopsis_region": (source=="train") & valid & (split=="test"),
                  "rice_root_all":(source=="rice") & np.isfinite(signal[:,3]),
                  "rice_root_author_test":(source=="rice") & (split=="test") & np.isfinite(signal[:,3])}
    return train, evaluation


def correlations(y, p):
    return {"n":len(y), "pearson":float(np.corrcoef(y,p)[0,1]),"spearman":float(spearmanr(y,p).statistic)}


def run():
    if torch.cuda.device_count()!=1 or torch.cuda.mem_get_info()[0] < 20*2**30:
        raise ValueError("Insufficient free memory")
    torch.cuda.set_per_process_memory_fraction(min(.9,14*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.set_float32_matmul_precision("high")
    data = ROOT/"data/response_pairs_v1"
    report = json.loads((FOLDER/"audit.json").read_text())
    if report["signals_sha256"]!=sha256(FOLDER/"targets.npz") or report["rows_sha256"]!=sha256(data/"rows.jsonl"):
        raise ValueError("Mismatched track corpus")
    rows = [json.loads(line) for line in (data/"rows.jsonl").open()]
    cache = np.load(data/"words.npz",allow_pickle=False)
    if str(cache["source"])!=report["rows_sha256"]:
        raise ValueError("Feature mismatch")
    dna,aa = [features(cache[key], key, "cuda") for key in ("dna","aa")]
    signals = np.load(FOLDER/"targets.npz", allow_pickle=False)
    targets = signals["targets"]
    allowed, scopes = subsets(rows,targets,signals["split"])
    train = torch.tensor(np.flatnonzero(allowed),device="cuda")
    val = np.flatnonzero([r["split"]=="val" for r in rows])
    labels = torch.tensor([r["target"] if r["split"]!="rice" else [-1]*7 for r in rows],device="cuda",dtype=torch.float32)
    family = torch.as_tensor(np.unique([r["component"] for r in rows],return_inverse=True)[1],device="cuda")
    truth = labels[val,0].cpu().numpy()
    signal = torch.tensor(StandardScaler().fit(targets[allowed]).transform(targets),device="cuda",dtype=torch.float32)
    weights = len(train)/labels[train].sum(0)-1
    folder = ROOT/"runs/measurement_transfer_v1"
    folder.mkdir(exist_ok=False)
    report.update(train=len(train), validation=len(val), primary="observed", strategies=STRATEGIES,
                  worker=sha256(Path(__file__)),history={},seeds=SEEDS,
                  role="Exploratory. Prior annotation retrieval scores were available before this experiment.")
    def batches():
        return train[torch.randperm(len(train),device="cuda")].split(512)
    def new(seed):
        torch.manual_seed(seed)
        return PairReadout(dna[0].shape[1],aa[0].shape[1]).cuda()
    def predict(model,idx):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(dna[0][i],aa[0][i],"interaction")[0] for i in idx.split(1024)]).cpu().numpy()
    full = torch.arange(len(rows),device="cuda")
    for strategy in STRATEGIES:
        for seed in SEEDS:
            m = new(seed)
            optim = torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
            idx = full.clone()
            if strategy=="permuted":
                idx[train]=train[torch.randperm(len(train),device="cuda",generator=torch.Generator(device="cuda").manual_seed(seed))]
            history = []
            for _ in range(0 if strategy=="scratch" else 8):
                losses = torch.zeros((),device="cuda")
                for i in batches():
                    optim.zero_grad(set_to_none=True)
                    if strategy=="alignment":
                        loss = alignment(m,[v[i] for v in dna[1:]],[v[i] for v in aa[1:]],family[i],True)
                    else:
                        predicted = m(dna[0][i],aa[0][i],"interaction")[0][:,:4]
                        loss = (predicted-signal[idx[i]]).square().mean()
                    loss.backward()
                    optim.step()
                    losses += loss.detach()*len(i)
                history.append(float(losses)/len(train))
            name = f"{strategy}_{seed}"
            torch.save(m.state_dict(),folder/(name+"_pre.pt"))
            if strategy in ("observed","permuted"):
                np.save(folder/(name+"_root.npy"),predict(m,full)[:,3])
            # Reset all output-specific weights identically, including cross-modal gates.
            downstream = new(seed)
            for branch in ("dna","protein","private","shared","norm"):
                getattr(downstream,branch).load_state_dict(getattr(m,branch).state_dict())
            optim = torch.optim.AdamW(downstream.parameters(),lr=.0006,weight_decay=.05)
            curve,best = [],-1
            for epoch in range(12):
                downstream.train()
                loss_sum = torch.zeros((),device="cuda")
                for i in batches():
                    optim.zero_grad(set_to_none=True)
                    logits,study = downstream(dna[0][i],aa[0][i],"interaction")
                    loss = objective(logits,study,labels[i],None,weights,None,False)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(downstream.parameters(),1.)
                    optim.step()
                    loss_sum += loss.detach()*len(i)
                ap = metrics(truth,predict(downstream,torch.tensor(val,device="cuda"))[:,0])["ap"]
                curve.append([float(loss_sum)/len(train),ap])
                if ap>best:
                    best,selected = ap,epoch+1
                    state = {k:v.detach().clone() for k,v in downstream.state_dict().items()}
            downstream.load_state_dict(state)
            torch.save(state,folder/(name+".pt"))
            np.save(folder/(name+".npy"),torch.from_numpy(predict(downstream,full)).sigmoid().numpy())
            report["history"][name] = dict(pre=history,adaptation=curve,epoch=selected)
            print(name, selected,best,flush=True)
    report["root"] = {}
    control = np.array([[np.log(len(r["aa"])),np.log(len(r["dna"])),
                        (r["dna"].count("G")+r["dna"].count("C"))/len(r["dna"])] for r in rows])
    ctrl = Ridge().fit(control[allowed],targets[allowed,3]).predict(control)
    for strategy in ("observed","permuted","size_gc"):
        p = ctrl if strategy=="size_gc" else np.mean([np.load(folder/f"{strategy}_{seed}_root.npy") for seed in SEEDS],axis=0)
        report["root"][strategy] = {name:correlations(targets[mask,3],p[mask]) for name,mask in scopes.items()}
    from research.phytoadapt.response_pairs import TASKS
    go = np.array([r["target"] for r in rows])
    rice = np.array([r["split"]=="rice" for r in rows])
    rap,(all_rap,agri,distant),_ = rap_labels(rows)
    report["scores"] = {}
    for strategy in STRATEGIES:
        scores = [np.load(folder/f"{strategy}_{seed}.npy") for seed in SEEDS]
        for seed,pred in zip([*SEEDS,"ensemble"],[*scores,np.mean(scores,axis=0)]):
            key = f"{strategy}_{seed}"
            report["scores"][key] = {}
            for scope,mask,y in (("go",rice,go),("rap",all_rap,rap),("agri",agri,rap),("distant",distant,rap)):
                report["scores"][key][scope] = {name:metrics(y[mask,i],pred[mask,i]) for i,name in enumerate(TASKS)
                                                if scope=="go" or i<5}
    report["peak_allocated_GiB"] = torch.cuda.max_memory_allocated()/2**30
    report["prediction_sha256"] = {f.name:sha256(f) for f in sorted(folder.glob("*.npy"))}
    (ROOT/"reports/transfer/measurement.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["root"])


if __name__=="__main__":
    run()
