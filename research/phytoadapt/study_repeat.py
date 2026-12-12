"""Exploratory replication ranking after freezing the signed-transfer benchmark."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research.phytoadapt import study_model as sm
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.study_scores import fractional_top
from research.phytoadapt.study_train import TrainingSet, split

MODES = ("repeat", "blind_level", "level_only")
RUN = sm.ROOT / "runs/repeat_v1"


def aggregate(values):
    """Expected product for two disjoint complementary splits of each arm."""
    delta = values[:, 0].mean(0)
    variance = (values[:, 1] ** 2).sum(0) / len(values)**2
    return delta, variance, values[:, 2].mean(0)


def repeat_inputs(data):
    cohort = json.loads((sm.COHORT/"cohort.json").read_text())["species"]
    output, diagnostics = {}, {}
    for sp, group in data.items():
        rows = cohort[sp]["contrasts"]
        with np.load(sm.COHORT/(sp+".npz"), allow_pickle=False) as f:
            values = f["values"]
        result = []
        for e in group:
            channels = []
            for other in e.support:
                if other == e.source:
                    raise ValueError("Source entered its own history")
                ix = [i for i,r in enumerate(rows) if r["source"] == other]
                same = [i for i in ix if rows[i]["tissue"] == e.tissue]
                d, v, level = aggregate(values[same or ix])
                channels.append(np.stack((level, d*d-v, v), 1))
            target = [i for i,r in enumerate(rows) if (r["source"],r["tissue"]) == (e.source,e.tissue)]
            d, v, _ = aggregate(values[target])
            np.testing.assert_allclose(d, e.target, atol=1.e-6)
            history = np.concatenate((e.history, np.stack(channels, 1)), 2)
            quality = d*d - v
            label = fractional_top(quality, int(np.ceil(.2*len(d)))).astype(np.float32)
            diagnostics[sp,e.source,e.tissue] = quality
            result.append(replace(e, history=history, target=label))
        output[sp] = result
    return output, diagnostics


class RepeatSet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.local = sm.mlp(2 if mode == "level_only" else (10 if mode == "blind_level" else 12), 34)
        self.output = sm.mlp(68, 1)

    def forward(self, x, valid):
        d, se, spread, intensity, same, level, product, variance = x.unbind(2)
        mask = valid / valid.sum(1, keepdim=True)
        avg = (mask*d).sum(1, keepdim=True)
        u = torch.stack([d.abs(), se, spread, intensity, (d-avg).abs(), product.relu(),
                         (-product).relu(), variance], 2).log1p()
        evidence = torch.cat((u, same[...,None], (d*avg).tanh()[...,None]), 2)
        avg_level = (mask*level).sum(1, keepdim=True)
        context = torch.stack((level, (level-avg_level).abs()), 2).log1p()
        features = {"level_only":context, "blind_level":evidence,
                    "repeat":torch.cat((evidence, context), 2)}[self.mode]
        state = self.local(features)
        # Two independent support distributions encode agreement and disagreement.
        weights = state[:, :, :2].masked_fill(~valid[...,None], -torch.inf).softmax(1)
        code = torch.bmm(weights.transpose(1,2), state[:, :, 2:]).flatten(1)
        agreement = (weights * d[...,None]).sum(1).abs()
        dispersion = (weights * d.abs()[...,None]).sum(1)
        if self.mode == "level_only":
            agreement, dispersion = torch.zeros_like(agreement), torch.zeros_like(dispersion)
        return self.output(torch.cat((code, agreement.log1p(), dispersion.log1p()), 1)).flatten()


def fit(dataset, seed, mode, steps):
    torch.manual_seed(seed)
    model = RepeatSet(mode).to(dataset.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    trace, losses = [], []
    for i in range(steps):
        x, valid, _, y = dataset.sample(4096, False)
        obj = nn.functional.binary_cross_entropy_with_logits(model(x, valid), y)
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        losses.append(obj.detach())
        if (i+1)%25 == 0 or i+1 == steps:
            trace.append(dict(step=i+1, bce=torch.stack(losses).mean().item()))
            losses.clear()
    return model.eval(), trace


@torch.inference_mode()
def predict(model, history):
    device = next(model.parameters()).device
    x = torch.as_tensor(history, device=device)
    return model(x, torch.ones_like(x[:,:,0], dtype=torch.bool)).sigmoid().cpu().numpy()


def main(device, dest, steps):
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose only the authorized GPU")
        torch.cuda.set_per_process_memory_fraction(min(.9, 14*2**30/torch.cuda.get_device_properties(0).total_memory))
    data,_ = repeat_inputs(sm.load_episodes())
    dest.mkdir(exist_ok=False, parents=True)
    meta = dict(cohort=sha256(sm.COHORT/"cohort.json"), trainer=sha256(Path(__file__)),
                dependency=sha256(Path(sm.__file__)), device=device, steps=steps, fits=[])
    for held in sorted(data):
        train, test = split(data, held)
        dataset = TrainingSet(train, device, False)
        for mode in MODES:
            for seed in sm.SEEDS:
                model, trace = fit(dataset, seed, mode, steps)
                name = f"{held}_{mode}_{seed}"
                pred = np.stack([predict(model, e.history) for e in test])
                if not np.isfinite(pred).all():
                    raise ValueError("Invalid scores")
                checkpoint = dest/(name+".pt")
                path = dest/(name+".npy")
                torch.save(model.cpu().state_dict(), checkpoint)
                np.save(path, pred)
                meta["fits"].append(dict(held=held, mode=mode, seed=seed, name=name, trace=trace,
                                         n_params=sum(p.numel() for p in model.parameters()),
                                         checkpoint=sha256(checkpoint), prediction=sha256(path)))
                print(name, trace[-1], flush=True)
        del dataset
    (dest/"fits.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--dest", type=Path, default=RUN)
    p.add_argument("--steps", type=int, default=400)
    main(**vars(p.parse_args()))
