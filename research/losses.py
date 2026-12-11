from __future__ import annotations

import torch
from torch.nn import functional as F


def masked_bce(logits, labels, mask, weights=None):
    active = mask.bool()
    if not active.any():
        return logits.sum() * 0
    loss = F.binary_cross_entropy_with_logits(logits[active], labels[active], reduction="none")
    weights = torch.ones_like(loss) if weights is None else weights[active]
    if (weights < 0).any() or not torch.isfinite(weights).all():
        raise ValueError("Weights must be finite and nonnegative")
    return (loss * weights).sum() / weights.sum().clamp_min(1e-8)


def weighted_ranking_loss(scores, labels, mask, weights, groups):
    if (weights < 0).any() or not torch.isfinite(weights).all():
        raise ValueError("Ranking weights must be finite and nonnegative")
    losses = []
    pair_weights = []
    for group in torch.unique(groups):
        pos = mask.bool() & (groups == group) & (labels == 1)
        neg = mask.bool() & (groups == group) & (labels == 0)
        if pos.any() and neg.any():
            losses.append(F.softplus(-(scores[pos, None] - scores[neg][None, :])))
            pair_weights.append(weights[pos, None] * weights[neg][None, :])
    if not losses:
        return scores.sum() * 0
    return sum((x * w).sum() for x, w in zip(losses, pair_weights)) / sum(w.sum() for w in pair_weights).clamp_min(1e-8)


def nnpu_risk(logits, positive_mask, unlabeled_mask, prior: float):
    if not 0 < prior < 1:
        raise ValueError("PU class prior must be externally estimated in (0, 1)")
    if (positive_mask.bool() & unlabeled_mask.bool()).any():
        raise ValueError("Positive and unlabeled groups must be disjoint")
    pos, unlabeled = logits[positive_mask.bool()], logits[unlabeled_mask.bool()]
    if not pos.numel() or not unlabeled.numel():
        raise ValueError("PU risk needs positive and unlabeled examples")
    positive_risk = prior * F.softplus(-pos).mean()
    negative_risk = F.softplus(unlabeled).mean() - prior * F.softplus(pos).mean()
    return positive_risk + negative_risk.clamp_min(0)
