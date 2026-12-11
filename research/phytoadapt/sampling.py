from __future__ import annotations

from collections import Counter
import math

import torch
from torch.utils.data import Sampler


def mixture_probabilities(groups, balanced_fraction=0.5, max_ratio=20.):
    if not groups or not 0 <= balanced_fraction <= 1 or not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("Invalid group-balancing mixture")
    counts = Counter(groups)
    n = len(groups)
    uniform = torch.full((n,), 1. / n, dtype=torch.float64)
    balanced = torch.tensor([1. / (len(counts) * counts[group]) for group in groups], dtype=torch.float64)
    probabilities = (1 - balanced_fraction) * uniform + balanced_fraction * balanced
    if max_ratio == 1:
        return uniform
    cap = max_ratio / n
    low, high = 1., 2.
    while (probabilities * high).clamp_max(cap).sum() < 1:
        high *= 2
    for _ in range(60):
        midpoint = (low + high) / 2
        if (probabilities * midpoint).clamp_max(cap).sum() < 1:
            low = midpoint
        else:
            high = midpoint
    result = (probabilities * ((low + high) / 2)).clamp_max(cap)
    return result / result.sum()


def coverage_diagnostics(probabilities, draws):
    if draws < 1 or not torch.isfinite(probabilities).all() or (probabilities <= 0).any():
        raise ValueError("Invalid positive sampling probabilities or draw count")
    normalized = probabilities.double() / probabilities.sum()
    expected = (1 - (1 - normalized).pow(draws)).sum()
    return {"expected_unique_records": float(expected), "expected_unique_fraction": float(expected / len(normalized)), "effective_sample_size": float(1 / normalized.square().sum()), "max_probability_over_uniform": float(normalized.max() * len(normalized)), "min_probability_over_uniform": float(normalized.min() * len(normalized))}


class CoverageBalancedSampler(Sampler):
    def __init__(self, groups, generator, extra_fraction=0.25):
        if not 0 <= extra_fraction <= 1:
            raise ValueError("Extra exposure budget must be between zero and one")
        self.n = len(groups)
        self.extra = round(self.n * extra_fraction)
        self.probabilities = mixture_probabilities(groups)
        self.generator = generator

    def __len__(self):
        return self.n + self.extra

    def __iter__(self):
        complete = torch.randperm(self.n, generator=self.generator)
        if self.extra:
            additions = torch.multinomial(self.probabilities, self.extra, replacement=True, generator=self.generator)
            complete = torch.cat([complete, additions])
            complete = complete[torch.randperm(len(complete), generator=self.generator)]
        return iter(complete.tolist())
