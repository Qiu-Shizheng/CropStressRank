from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from research.contracts import functional_target


def audit_contrast(record):
    required = ("source", "gene_key", "assembly", "tissue", "stage", "genotype", "endpoint", "units", "control_condition", "treatment_condition", "control_samples", "treatment_samples")
    if any(not record.get(key) for key in required):
        raise ValueError("A matched contrast requires complete experimental provenance")
    if record["control_condition"] == record["treatment_condition"]:
        raise ValueError("Observed response training requires distinct conditions")
    control, treatment = record["control_samples"], record["treatment_samples"]
    if len(control) != len(set(control)) or len(treatment) != len(set(treatment)) or set(control) & set(treatment):
        raise ValueError("Replicates must be unique and disjoint")
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("At least two independent biological replicates per condition are required")
    if record.get("replicate_unit") != "biological_sample" or record.get("matching_review") != "verified":
        raise ValueError("Cells are not biological replicates; match metadata before admission")
    if not math.isfinite(record.get("delta", float("nan"))):
        raise ValueError("Finite observed delta is required")
    if record.get("functional_label") is not None:
        raise ValueError("Molecular responses cannot supply functional labels")
    return True


def reviewed_functional_targets(records, device="cpu"):
    targets, masks, weights = [], [], []
    for row in records:
        target, accepted = functional_target(row.get("evidence", {}))
        weight = row.get("weight", 1.)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Evidence weights must be finite and nonnegative")
        targets.append(target)
        masks.append(accepted)
        weights.append(weight if accepted else 0.)
    return (torch.tensor(targets, device=device), torch.tensor(masks, device=device), torch.tensor(weights, device=device))


def group_balanced_regression(predictions, targets, observed, weights, groups):
    if predictions.shape != targets.shape or targets.shape != observed.shape or weights.shape != targets.shape:
        raise ValueError("Prediction, target, observation and weight shapes must agree")
    if len(groups) != len(targets) or observed.dtype != torch.bool:
        raise ValueError("One group per record and Boolean observation masks are required")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid evidence weights")
    if not torch.isfinite(targets[observed]).all() or not torch.isfinite(predictions[observed]).all():
        raise ValueError("Nonfinite observed regression values")
    safe_predictions = torch.where(observed, predictions, 0)
    safe_targets = torch.where(observed, targets, 0)
    errors = F.huber_loss(safe_predictions, safe_targets, reduction="none")
    active_weights = weights * observed
    losses = []
    for group in sorted(set(groups)):
        selected = torch.tensor([value == group for value in groups], device=predictions.device)
        denominator = active_weights[selected].sum()
        if denominator > 0:
            losses.append((errors[selected] * active_weights[selected]).sum() / denominator)
    return torch.stack(losses).mean() if losses else safe_predictions.sum() * 0
