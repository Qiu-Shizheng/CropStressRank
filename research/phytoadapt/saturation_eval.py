"""Frozen, same-study reporter evaluation. No fitting on the challenge."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.model import PhytoAdaptConfig, PhytoAdaptFM
from research.phytoadapt.reporter_transfer import (TARGETS, audit_records, gene_weights, metrics,
                                                   motif_features, predict, sequence_features)

ROOT = Path(__file__).resolve().parents[1]
PINNED = {
    "pretrained": ("phytoadapt_reporter_pretrained_v2/PhytoAdaptFM_pretrained", 6,
                   "a529b9cb3c3800f795d7fab3514ee67eecdbcf4e044e93bda2316d6f39256402"),
    "scratch": ("phytoadapt_reporter_scratch_v1/PhytoAdaptFM_from_scratch", 5,
                "746990a4f1b97efba591748a813c35673e88265dab01595192f7a20be92e5906"),
}
GATC = "23401e5d981b12f5b8dedb92fdaa02c6e89be56e360a5388b0d9607e2d143ac3"
SATURATION = "d524668a249d48606ff45bd7b36c36551852e07ff26935abdfbbac6f8352018c"


def strata(rows):
    yield "complete", np.arange(len(rows))
    for key in ("original_gatc_split","edit_class","zero_net_motif_change_overlapping"):
        values = np.array([r[key] for r in rows])
        for value in np.unique(values):
            yield key+"="+str(value), np.where(values == value)[0]


def by_gene(y, preds, names):
    unique = np.unique(names)
    indices = [np.flatnonzero(names == name) for name in unique]
    result = {}
    if len(unique) > 1:
        draws = np.random.default_rng(42).integers(len(unique),size=(2000,len(unique)))
        for name, pred in preds.items():
            errors = (pred-y)**2 - y**2
            means = np.stack([errors[i].mean(0) for i in indices])
            result[name] = np.percentile(means[draws].mean(1),[2.5,97.5],axis=0).T.tolist()
    return result


def evaluate(dest, device):
    gatc = ROOT / "data/phytoadapt_reporter_gatc_v1/records.jsonl"
    challenge = ROOT / "data/phytoadapt_reporter_saturation/records.jsonl"
    if sha256(gatc) != GATC or sha256(challenge) != SATURATION:
        raise ValueError("Unrecognized reporter input")
    source = [json.loads(x) for x in gatc.open()]
    rows = [json.loads(x) for x in challenge.open()]
    audit_records(source)
    if len(rows) != 11632 or any(r["challenge_training_allowed"] or r["gatc_pair_overlap_splits"] for r in rows):
        raise ValueError("Challenge membership mismatch")
    if device == "cuda":
        if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 15*2**30:
            raise ValueError("Device gate failed")
        torch.cuda.set_per_process_memory_fraction(min(.8,12*2**30/torch.cuda.get_device_properties(0).total_memory))
    dest.mkdir(parents=True,exist_ok=False)
    train = [r for r in source if r["split"]=="train"]
    test = [r for r in source if r["split"]=="test"]
    data = test + rows
    y = np.asarray([[r[k] for k in TARGETS] for r in train])
    pred = {"zero":np.zeros((len(data), 2))}
    for name, fn, alpha in (("motif",motif_features,.01),("word",sequence_features,.1)):
        reg = Ridge(alpha=alpha).fit(fn(train),y,sample_weight=gene_weights(train))
        pred[name] = reg.predict(fn(data))
    for name,(location, epoch, digest) in PINNED.items():
        path = ROOT/"runs"/location/"best.pt"
        if sha256(path) != digest:
            raise ValueError("Unrecognized checkpoint")
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["epoch"] != epoch or state["task"] != "matched_reporter_log2_activity_delta":
            raise ValueError("Checkpoint selection mismatch")
        m = PhytoAdaptFM(PhytoAdaptConfig(**state["config"])).to(device)
        m.load_state_dict(state["state_dict"], strict=True)
        pred[name] = predict(m, data, device, 64)
        print(name, pred[name].shape,flush=True)
    y = np.asarray([[r[k] for k in TARGETS] for r in data])
    result = {"worker_sha256":sha256(Path(__file__)), "checkpoints":PINNED,"inputs":[GATC,SATURATION],
              "target_order":TARGETS,"scope":"same study; reference sequences and controls shared",
              "design_test":{k:metrics(y[:len(test)],p[:len(test)],gene_weights(test)) for k,p in pred.items()}}
    for key, idx in strata(rows):
        subset = [rows[i] for i in idx]
        names = np.asarray([r["source_gene"] for r in subset])
        idx = idx+len(test)
        predictions = {k:p[idx] for k,p in pred.items()}
        result[key] = {"genes":len(set(names)), "rows":len(idx),
                       "mse_minus_zero_cluster_ci":by_gene(y[idx],predictions,names),
                       "scores":{k:metrics(y[idx],p,gene_weights(subset)) for k,p in predictions.items()}}
    np.savez_compressed(dest/"predictions.npz",**pred,truth=y)
    (dest/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,v in result["complete"]["scores"].items():
        print(k,[s["r2"] for s in v.values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest",type=Path, default=ROOT/"runs/saturation_frozen_v1")
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    evaluate(**vars(p.parse_args()))
