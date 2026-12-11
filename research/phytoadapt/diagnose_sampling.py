from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from research.phytoadapt.sampling import CoverageBalancedSampler, coverage_diagnostics, mixture_probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in args.records.read_text().splitlines()]
    rows = [r for r in rows if r["split"] == "train"]
    groups = [(r["species"], r["source"], bool(r.get("sequence")), bool(r.get("protein_sequence"))) for r in rows]
    counts = Counter(groups)
    original = torch.tensor([1 / counts[g] for g in groups], dtype=torch.float64)
    report = {"train_records": len(rows), "groups": len(counts), "smallest_group": min(counts.values()), "largest_group": max(counts.values()), "original": coverage_diagnostics(original, len(rows)), "mixture": coverage_diagnostics(mixture_probabilities(groups), len(rows)), "original_simulated_epochs": [], "coverage_sampler_extra_fraction": .25}
    rng = torch.Generator().manual_seed(42)
    union = set()
    for epoch in range(args.epochs):
        ids = torch.multinomial(original, len(rows), replacement=True, generator=rng).tolist()
        union.update(ids)
        report["original_simulated_epochs"].append({"epoch": epoch + 1, "unique_records": len(set(ids)), "cumulative_unique_records": len(union)})
    sampler = CoverageBalancedSampler(groups, torch.Generator().manual_seed(42))
    draw = list(sampler)
    report["coverage_sampler"] = {"draws": len(draw), "unique_records": len(set(draw)), "complete_coverage": len(set(draw)) == len(rows), "interpretation": "All training records once, followed by capped group-mixture enrichment; counts reflect sampling only, not model performance."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
