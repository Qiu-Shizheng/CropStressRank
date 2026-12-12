"""Masked-source episodes for transferring drought response between study collections."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research.phytoadapt.audit_homology import sha256

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "data/contrast_v2"
RUN = ROOT / "runs/study_v2"
SEEDS = (42, 43, 44)
MODES = ("history", "uniform", "history_dna", "dna")
WIDTH = 32


@dataclass
class Episode:
    species: str
    source: str
    tissue: str
    support: tuple
    history: np.ndarray
    target: np.ndarray
    dna: np.ndarray
    weight: float


def token(values, same):
    change = values[:, 0]
    mean = change.mean(0)
    se = values[:, 1].mean(0)
    spread = change.std(0)
    intensity = np.sqrt(np.mean(mean ** 2))
    return np.stack((mean, se, spread, np.full_like(mean, intensity), np.full_like(mean, same)), 1)


def episodes(sp, rows, values, dna):
    if values.shape != (len(rows), 3, len(dna)) or not np.isfinite(values).all():
        raise ValueError("Invalid contrast tensor")
    sources = sorted({r["source"] for r in rows})
    idx = {s: [i for i, r in enumerate(rows) if r["source"] == s] for s in sources}
    if len(sources) < 3:
        raise ValueError("Insufficient independent histories")
    for source in sources:
        supports = tuple(s for s in sources if s != source)
        tissues = sorted({rows[i]["tissue"] for i in idx[source]})
        for tissue in tissues:
            tokens = []
            for other in supports:
                matched = [i for i in idx[other] if rows[i]["tissue"] == tissue]
                tokens.append(token(values[matched or idx[other]], bool(matched)))
            target = [i for i in idx[source] if rows[i]["tissue"] == tissue]
            yield Episode(sp, source, tissue, supports, np.stack(tokens, 1),
                          values[target, 0].mean(0), dna, 1. / (len(sources) * len(tissues)))


def load_episodes():
    meta = json.loads((COHORT / "cohort.json").read_text())
    data = {}
    for sp, info in meta["species"].items():
        arrays = ROOT / "data/drought_panel" / sp / "matrix.npz"
        y = COHORT / (sp + ".npz")
        if sha256(arrays) != info["source"]["arrays_sha256"] or sha256(y) != info["sha256"]:
            raise ValueError("Input changed")
        with np.load(arrays, allow_pickle=False) as f, np.load(y, allow_pickle=False) as labels:
            data[sp] = list(episodes(sp, info["contrasts"], labels["values"], f["dna"]))
    return data


def mlp(n, k):
    return nn.Sequential(nn.Linear(n, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, k))


class StudySet(nn.Module):
    """Sign-equivariant pooling with learned shrinkage and a conditional error scale."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        if mode in ("history_dna", "dna"):
            self.profile = nn.Sequential(nn.Linear(640, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 12))
        if mode == "dna":
            self.readout = mlp(12, 2)
            return
        if mode != "uniform":
            self.local = mlp(7, WIDTH + 1)
        self.readout = mlp((7 if mode == "uniform" else WIDTH) + 2 + (12 if mode == "history_dna" else 0), 2)

    def forward(self, x, valid, dna):
        if self.mode in ("history_dna", "dna"):
            profile = self.profile(dna * 5) * (dna.abs().sum(1, keepdim=True) > 0)
        if self.mode == "dna":
            mu, scale = self.readout(profile).unbind(1)
        else:
            d = x[:, :, 0]
            weights = valid / valid.sum(1, keepdim=True)
            avg = (weights * d).sum(1, keepdim=True)
            features = torch.cat((torch.log1p(x[:, :, 1:4]), x[:, :, 4:5],
                                  torch.log1p(d.abs()).unsqueeze(-1),
                                  torch.log1p((d - avg).abs()).unsqueeze(-1),
                                  torch.tanh(d * avg).unsqueeze(-1)), 2)
            if self.mode != "uniform":
                state = self.local(features)
                weights = state[:, :, 0].masked_fill(~valid, -torch.inf).softmax(1)
                features = state[:, :, 1:]
            pooled = (weights.unsqueeze(-1) * features).sum(1)
            center = (weights * d).sum(1)
            inputs = [pooled, center.abs()[:, None], avg.abs()]
            if self.mode == "history_dna":
                inputs.append(profile)
            gain, scale = self.readout(torch.cat(inputs, 1)).unbind(1)
            mu = center * gain.sigmoid()
        return mu, .05 + nn.functional.softplus(scale)


def loss(mu, sigma, y):
    squared = (mu - y).square()
    return (squared + .15 * (sigma.log() + .5 * squared / sigma.square())).mean()
