"""Fit fixed-budget models from scratch and save predictions without scoring the test data."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt import study_model as sm
from research.phytoadapt.audit_homology import sha256


def split(data, held):
    train = [e for sp, group in data.items() if sp != held for e in group]
    test = data[held]
    train_ids = {s for e in train for s in (e.source, *e.support)}
    test_ids = {s for e in test for s in (e.source, *e.support)}
    if train_ids & test_ids or any(e.source in e.support for e in train + test):
        raise ValueError("Source overlap")
    if any(e.species == held for e in train) or any(e.species != held for e in test):
        raise ValueError("Species overlap")
    return train, test


class TrainingSet:
    def __init__(self, rows, device, require_dna):
        self.device = device
        features, masks, targets, offsets, sizes, dna = [], [], [], [], [], []
        dna_by_species = {}
        width = max(len(e.support) for e in rows)
        total = 0
        for e in rows:
            if e.species not in dna_by_species:
                index = np.flatnonzero(e.dna.sum(1) > 0) if require_dna else np.arange(len(e.dna))
                dna_by_species[e.species] = (index, sum(map(len, dna)))
                dna.append(e.dna[index])
            index, start = dna_by_species[e.species]
            offsets.append([total, start])
            total += len(index)
            sizes.append(len(index))
            features.append(np.pad(e.history[index], ((0, 0), (0, width-len(e.support)), (0, 0))))
            masks.append(np.arange(width) < len(e.support))
            targets.append(e.target[index])
        self.features, self.y, self.dna = (torch.as_tensor(np.concatenate(v), device=device)
                                           for v in (features, targets, dna))
        self.valid = torch.as_tensor(np.stack(masks), device=device)
        self.start = torch.tensor(offsets, device=device)
        self.size = torch.tensor(sizes, device=device)
        self.weight = torch.tensor([e.weight for e in rows], device=device)

    def sample(self, count, hide):
        ids = torch.multinomial(self.weight, count, replacement=True)
        offset = (torch.rand(count, device=self.device) * self.size[ids]).long()
        pos, seq = (self.start[ids] + offset[:, None]).unbind(1)
        valid = self.valid[ids]
        if hide:
            order = torch.rand(valid.shape, device=self.device).masked_fill(~valid, 2)
            keep = (torch.rand(count, 1, device=self.device) * (valid.sum(1, keepdim=True) - 1)).long() + 2
            valid = order.argsort(1).argsort(1) < keep
        return self.features[pos], valid, self.dna[seq], self.y[pos]


def fit(mode, dataset, seed, steps, batch):
    torch.manual_seed(seed)
    model = sm.StudySet(mode).to(dataset.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    trace, metrics = [], []
    for i in range(steps):
        x, mask, dna, y = dataset.sample(batch, mode != "dna")
        mu, sigma = model(x, mask, dna)
        obj = sm.loss(mu, sigma, y)
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        metrics.append(torch.stack((obj.detach(), (mu.detach()-y).square().mean())))
        if (i+1) % 25 == 0 or i == steps-1:
            loss, mse = torch.stack(metrics).mean(0).tolist()
            if not np.isfinite([loss, mse]).all():
                raise ValueError("Diverged")
            trace.append(dict(step=i+1, loss=loss, mse=mse))
            metrics.clear()
    return model.eval(), trace


@torch.inference_mode()
def predict(model, history, dna=None):
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(history), 8192):
        x = torch.as_tensor(history[i:i+8192], device=device)
        seq = None if dna is None else torch.as_tensor(dna[i:i+8192], device=device)
        mu, std = model(x, torch.ones_like(x[:, :, 0], dtype=torch.bool), seq)
        out.append(torch.stack((mu, std), 1))
    return torch.cat(out).cpu().numpy()


def main(dest, steps, batch, device):
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose only the authorized GPU")
        torch.cuda.set_per_process_memory_fraction(min(.9, 14*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(2)
    data = sm.load_episodes()
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(steps=steps, batch=batch, torch=str(torch.__version__), device=device,
                cohort=sha256(sm.COHORT/"cohort.json"), model=sha256(Path(sm.__file__)),
                training=sha256(Path(__file__)), fits=[])
    for held in sorted(data):
        train, test = split(data, held)
        for mode in sm.MODES:
            dataset = TrainingSet(train, device, mode == "dna")
            for seed in sm.SEEDS:
                start = time.monotonic()
                model, trace = fit(mode, dataset, seed, steps, batch)
                key = f"{held}_{mode}_{seed}"
                ckpt = dest / (key + ".pt")
                torch.save(model.cpu().state_dict(), ckpt)
                model.to(device)
                pred = np.stack([predict(model, e.history, e.dna) for e in test])
                if not np.isfinite(pred).all():
                    raise ValueError("Invalid prediction")
                output = dest / (key + ".npy")
                np.save(output, pred)
                info = dict(held=held, mode=mode, seed=seed, name=key, n_params=sum(p.numel() for p in model.parameters()),
                            seconds=time.monotonic()-start, checkpoint=sha256(ckpt), prediction=sha256(output), trace=trace)
                print(key, round(info["seconds"], 2), trace[-1], flush=True)
                meta["fits"].append(info)
            del dataset
    if device == "cuda":
        meta["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    (dest/"fits.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=sm.RUN)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    main(**vars(p.parse_args()))
