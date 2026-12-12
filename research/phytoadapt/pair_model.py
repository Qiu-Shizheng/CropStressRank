"""Disjoint-view sequence alignment with study-conditioned response readouts."""
import torch
from torch import nn
from torch.nn import functional as F


class PairReadout(nn.Module):
    def __init__(self, dna_dim, protein_dim, targets=7, width=128):
        super().__init__()
        self.dna = self.branch(dna_dim, width)
        self.protein = self.branch(protein_dim, width)
        self.private = nn.Linear(width * 2, width)
        self.shared = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width))
        self.query = nn.Parameter(torch.randn(targets, width) * .075)
        self.gate = nn.Linear(width, targets)
        self.study = nn.Linear(width, 1)
        self.norm = nn.LayerNorm(width)
        self.offset = nn.Parameter(torch.zeros(targets))

    @staticmethod
    def branch(size, width):
        return nn.Sequential(nn.Linear(size, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(.2),
                             nn.Linear(width, width), nn.LayerNorm(width))

    def forward(self, dna, aa, mode):
        d, p = self.dna(dna), self.protein(aa)
        if mode == "protein":
            d = torch.zeros_like(d)
        if mode == "dna":
            p = torch.zeros_like(p)
        private = self.norm(self.private(torch.cat([d, p], dim=1)))
        logits = F.linear(private, self.query, self.offset)
        if mode == "interaction":
            joint = self.shared(torch.cat([d * p, (d - p).abs()], dim=1))
            logits = logits + self.gate(private).sigmoid() * F.linear(joint, self.query)
        return logits, self.study(private).squeeze(1)


def alignment(model, dna, aa, family, paired):
    a, b = (F.normalize(model.dna(x), dim=1) for x in dna)
    c, d = (F.normalize(model.protein(x), dim=1) for x in aa)
    same = family[:, None].eq(family[None, :])
    same.fill_diagonal_(False)
    labels = torch.arange(len(a), device=a.device)

    def contrast(x, y):
        score = ((x @ y.T) / .15).masked_fill(same, -torch.inf)
        return (F.cross_entropy(score, labels) + F.cross_entropy(score.T, labels)) / 2

    loss = (contrast(a, b) + contrast(c, d)) / 2
    if paired:
        loss = .7 * loss + .15 * (contrast(a, d) + contrast(b, c))
    return loss


def balanced_loss(logits, target, weights):
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=weights, reduction="none")


def objective(logits, study, labels, observed, weights, study_weight, conditioned):
    terms = balanced_loss(logits, labels, weights)
    values = terms[:, 0] + .35 * terms[:, 1:].mean(1)
    if not conditioned:
        return values.mean()
    response = (observed * values).sum() / observed.sum().clamp_min(1)
    return response + .25 * balanced_loss(study, observed, study_weight).mean()
