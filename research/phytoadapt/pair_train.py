"""Fit predeclared models on Arabidopsis and seal predictions for one rice transfer audit."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.pair_model import PairReadout, alignment, objective
from research.phytoadapt.response_features import SCHEMA

SEEDS = (42, 43, 44)
# The first model is primary. No rice metric is read in the fitting loop.
ARMS = {"paired_conditional": ("paired", "interaction", True),
        "paired_raw": ("paired", "interaction", False),
        "independent_conditional": ("independent", "interaction", True),
        "scratch_conditional": ("scratch", "interaction", True),
        "scratch_raw": ("scratch", "interaction", False),
        "additive": ("scratch", "additive", True),
        "dna": ("scratch", "dna", True), "protein": ("scratch", "protein", True)}


def features(array, key, device):
    symbols, widths, _ = SCHEMA[key]
    dims = [len(symbols)**k for k in widths]
    counts = torch.as_tensor(array.astype(np.float32), device=device)
    def scale(x):
        return torch.cat([F.normalize(c.sqrt(), dim=-1) for c in x.split(dims, dim=-1)], -1) * 12
    return scale(counts.sum(1)), scale(counts[:, 0]), scale(counts[:, 1])


def fit(folder, dest, device):
    start = time.monotonic()
    if device == "cuda":
        if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 20 * 2**30:
            raise RuntimeError("Require one visible device with >=20 GiB free")
        torch.cuda.set_per_process_memory_fraction(min(.9, 14 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        torch.set_float32_matmul_precision("high")
    path = folder / "rows.jsonl"
    digest = sha256(path)
    cache = np.load(folder / "words.npz", allow_pickle=False)
    if str(cache["source"]) != digest or json.loads((folder / "audit.json").read_text())["rows_sha256"] != digest:
        raise ValueError("Input mismatch")
    rows = [json.loads(line) for line in path.open()]
    train, val = [np.array([i for i, r in enumerate(rows) if r["split"] == split]) for split in ("train", "val")]
    if not len(train) or not len(val):
        raise ValueError("Missing development partition")
    for field in ("component", "cluster", "gene"):
        if {rows[i][field] for i in train} & {rows[i][field] for i in val}:
            raise ValueError("Partition violation")
    labels = torch.tensor([r["target"] if r["split"] != "rice" else [-1]*7 for r in rows], dtype=torch.float, device=device)
    observed = torch.tensor([r["imp"] if r["split"] != "rice" else False for r in rows], dtype=torch.float, device=device)
    family = torch.as_tensor(np.unique([r["component"] for r in rows], return_inverse=True)[1], device=device)
    dna, aa = [features(cache[key], key, device) for key in ("dna", "aa")]
    dest.mkdir(parents=True, exist_ok=False)
    train = torch.as_tensor(train, device=device)
    val = torch.as_tensor(val, device=device)
    truth = labels[val, 0].cpu().numpy()
    pretrain = train[(dna[2][train].abs().sum(1) > 0) & (aa[2][train].abs().sum(1) > 0)]
    report = {"arms": ARMS, "seeds": SEEDS, "rows_sha256": digest, "features_sha256": sha256(folder / "words.npz"),
              "scripts": {s: sha256(Path(__file__).with_name(s)) for s in
                          ("pair_train.py", "pair_model.py", "response_pairs.py", "response_features.py")},
              "selection": "maximum Arabidopsis validation AP for response, earliest tie",
              "pretraining_pairs": len(pretrain), "histories": {}, "primary": next(iter(ARMS))}
    def new(seed):
        torch.manual_seed(seed)
        return PairReadout(dna[0].shape[1], aa[0].shape[1]).to(device)

    def batches(idx):
        return idx[torch.randperm(len(idx), device=device)].split(512)

    def predict(m, idx, mode):
        m.eval()
        with torch.no_grad():
            return torch.cat([m(dna[0][i], aa[0][i], mode)[0].sigmoid() for i in idx.split(1024)]).cpu().numpy()

    for seed in SEEDS:
        initial = new(seed)
        report["parameters"] = sum(p.numel() for p in initial.parameters())
        states = {"scratch": initial.state_dict()}
        for strategy in ("independent", "paired"):
            m = new(seed)
            opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.02)
            history = []
            for epoch in range(8):
                running = torch.zeros((), device=device)
                for i in batches(pretrain):
                    opt.zero_grad(set_to_none=True)
                    loss = alignment(m, [a[i] for a in dna[1:]], [a[i] for a in aa[1:]],
                                     family[i], strategy == "paired")
                    loss.backward()
                    opt.step()
                    running += loss.detach() * len(i)
                history.append(float(running) / len(pretrain))
            states[strategy] = m.state_dict()
            torch.save(m.state_dict(), dest / f"{seed}_{strategy}_pretrain.pt")
            report["histories"][f"{seed}_{strategy}"] = history
            print(seed, strategy, history, flush=True)
        for arm, (strategy, mode, conditional) in ARMS.items():
            m = new(seed)
            m.load_state_dict(states[strategy])
            opt = torch.optim.AdamW(m.parameters(), lr=.0006, weight_decay=.05)
            n, count = observed[train].sum(), labels[train].sum(0)
            weight = ((n if conditional else len(train)) - count) / count.clamp_min(1)
            best, history = -1, []
            for epoch in range(12):
                m.train()
                running = torch.zeros((), device=device)
                for i in batches(train):
                    opt.zero_grad(set_to_none=True)
                    out, study = m(dna[0][i], aa[0][i], mode)
                    loss = objective(out, study, labels[i], observed[i], weight, (len(train)-n)/n, conditional)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                    opt.step()
                    running += loss.detach() * len(i)
                ap = float(average_precision_score(truth, predict(m, val, mode)[:, 0]))
                history.append([float(running) / len(train), ap])
                if ap > best:
                    best, selected = ap, epoch + 1
                    best_state = {k: v.detach().clone() for k,v in m.state_dict().items()}
            m.load_state_dict(best_state)
            report["histories"][f"{seed}_{arm}"] = {"epoch": selected, "loss_val_ap": history}
            torch.save(best_state, dest / f"{seed}_{arm}.pt")
            pred = predict(m, torch.arange(len(rows), device=device), mode)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite output")
            np.save(dest / f"{seed}_{arm}.npy", pred)
            print(seed, arm, selected, best, round(time.monotonic()-start, 2), flush=True)
    report["elapsed_s"] = time.monotonic()-start
    report["peak_allocated_GiB"] = torch.cuda.max_memory_allocated()/2**30 if device == "cuda" else None
    report["predictions"] = {p.name: sha256(p) for p in sorted(dest.glob("*.npy"))}
    (dest / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--device", default="cuda", choices=("cuda","cpu"))
    args = p.parse_args()
    fit(args.folder, args.dest, args.device)
