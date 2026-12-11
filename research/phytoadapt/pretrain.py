from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from research.phytoadapt.data import AMINO_ACIDS, RawSequences, collate_raw, mask_sequence, read_and_audit
from research.phytoadapt.model import PhytoAdaptConfig, PhytoAdaptFM
from research.phytoadapt.sampling import CoverageBalancedSampler


def atomic_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_checkpoint(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def unigram(rows, key, symbols, limit):
    counts = Counter()
    for row in rows:
        sequence = row.get(key, "")
        sequence = sequence[-limit:] if key == "sequence" else sequence[:limit]
        counts.update(sequence)
    vector = torch.tensor([counts[symbol] + 1 for symbol in symbols], dtype=torch.float32)
    return vector / vector.sum()


def run(args):
    if args.epochs < 1 or args.batch_size < 1 or args.val_batch_size < 0 or args.train_limit < 0 or args.val_limit < 0:
        raise ValueError("Invalid training schedule")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(device)
        if free < (args.memory_gib + 6) * 2**30:
            raise RuntimeError("Requested allocation does not retain a 6 GiB safety reserve")
        torch.cuda.set_per_process_memory_fraction(args.memory_gib * 2**30 / total, device)
    rows, audit = read_and_audit(args.records, max_bp=args.max_bp, max_aa=args.max_aa)
    if not audit["strict_family_ready"] and not args.development:
        raise ValueError("Complete family assignment is required outside development mode")
    cfg = PhytoAdaptConfig(width=args.width, heads=args.heads, layers=args.layers, slots=args.slots, multiscale=not args.single_scale, interaction=not args.no_interaction)
    datasets = {split: RawSequences(rows, split, args.train_limit if split == "train" else args.val_limit) for split in ("train", "val")}
    if not len(datasets["train"]) or not len(datasets["val"]):
        raise ValueError("Both partitions must be nonempty")
    groups = [(r["species"], r["source"], bool(r.get("sequence")), bool(r.get("protein_sequence"))) for r in datasets["train"].rows]
    counts = Counter(groups)
    sampler_rng = torch.Generator().manual_seed(args.seed)
    sampler = CoverageBalancedSampler(groups, sampler_rng, args.extra_fraction) if args.sampling == "coverage" else WeightedRandomSampler([1 / counts[group] for group in groups], len(groups), generator=sampler_rng)
    collate = partial(collate_raw, max_bp=args.max_bp, max_aa=args.max_aa, dna_patch=cfg.dna_patch, protein_patch=cfg.protein_patch)
    loaders = {split: DataLoader(data, batch_size=args.batch_size if split == "train" else (args.val_batch_size or args.batch_size), sampler=sampler if split == "train" else None, collate_fn=collate) for split, data in datasets.items()}
    model = PhytoAdaptFM(cfg).to(device)
    for module in (model.function_head, model.stress_head, model.conditions):
        module.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.05)
    steps = len(loaders["train"]) * args.epochs
    warmup = max(1, round(steps * 0.1))
    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    base_prior = unigram(datasets["train"].rows, "sequence", "ACGT", args.max_bp).to(device)
    residue_prior = unigram(datasets["train"].rows, "protein_sequence", AMINO_ACIDS, args.max_aa).to(device)
    code_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in Path(__file__).parent.glob("*.py")}
    metadata = {
        "model": "PhytoAdaptFM", "checkpoint_origin": "random_initialization_no_public_weights",
        "status": "running", "development_only": args.development, "config": asdict(cfg),
        "records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(), "code_sha256": code_hashes,
        "partition_audit": audit, "parameters": sum(p.numel() for p in model.parameters()),
        "optimized_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trained_tasks": ["masked_nucleotide", "masked_amino_acid"],
        "untrained_tasks": ["functional", "stress_type", "regulatory_delta", "intervention_stress_interaction"],
        "functional_performance": None, "public_model_embeddings_used": False,
        "samples": {split: len(data) for split, data in datasets.items()},
        "species": {split: dict(Counter(r["species"] for r in data.rows)) for split, data in datasets.items()},
        "modalities": {split: dict(Counter("paired" if r.get("sequence") and r.get("protein_sequence") else "dna_only" if r.get("sequence") else "protein_only" for r in data.rows)) for split, data in datasets.items()},
        "input_limits": {"max_bp": args.max_bp, "max_aa": args.max_aa, "dna_truncation": "TSS_proximal_suffix", "protein_truncation": "N_terminal_prefix"},
        "truncated_rows": {split: {"dna": sum(len(r.get("sequence", "")) > args.max_bp for r in data.rows), "protein": sum(len(r.get("protein_sequence", "")) > args.max_aa for r in data.rows)} for split, data in datasets.items()},
        "training": {"epochs": args.epochs, "batch_size": args.batch_size, "val_batch_size": args.val_batch_size or args.batch_size, "seed": args.seed, "learning_rate": args.learning_rate, "mask_probability": args.mask_probability, "sampler": "complete_coverage_plus_capped_mixture" if args.sampling == "coverage" else "species_source_modality_balanced_with_replacement", "extra_fraction": args.extra_fraction if args.sampling == "coverage" else None, "selection": "macro_validation_reconstruction_loss", "draws_per_epoch": len(sampler), "validation_mask_seed": 1907},
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", "torch": str(torch.__version__),
        "bf16": args.bf16 and device.type == "cuda", "memory_limit_gib": args.memory_gib if device.type == "cuda" else None,
    }
    best, bad_epochs, history = float("inf"), 0, []
    best_epoch = 0
    mask_rng = torch.Generator().manual_seed(args.seed)
    start_epoch, prior_elapsed = 0, 0.
    if args.resume:
        if (args.output / "completed.json").exists():
            raise ValueError("Completed runs cannot be silently resumed or extended")
        previous = torch.load(args.output / "last.pt", map_location=device, weights_only=True)
        for key in ("records_sha256", "config", "training", "input_limits", "samples"):
            if previous["manifest"][key] != metadata[key]:
                raise ValueError(f"Resume mismatch: {key}")
        for filename in ("model.py", "data.py", "pretrain.py", "sampling.py"):
            if previous["manifest"]["code_sha256"][filename] != code_hashes[filename]:
                raise ValueError(f"Resume requires the original worker: {filename}")
        model.load_state_dict(previous["state_dict"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        torch.set_rng_state(previous["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in previous["cuda_rng"]])
        mask_rng.set_state(previous["mask_rng"].cpu())
        sampler_rng.set_state(previous["sampler_rng"].cpu())
        start_epoch, best, bad_epochs = previous["epoch"], previous["best_score"], previous["bad_epochs"]
        best_epoch = previous["best_epoch"]
        history = json.loads((args.output / "history.json").read_text())
        if len(history) != start_epoch:
            raise ValueError("History does not match the saved epoch boundary")
        prior_elapsed = history[-1]["elapsed_seconds"]
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_json(args.output / "manifest.json", metadata)
    lookup = {r["record_id"]: f"{r['species']}|{r['source']}" for r in rows}
    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs):
        result = {"epoch": epoch + 1}
        for phase, loader in loaders.items():
            model.train(phase == "train")
            rng = mask_rng if phase == "train" else torch.Generator().manual_seed(1907)
            totals = Counter()
            group_totals = defaultdict(Counter)
            seen = set()
            with torch.set_grad_enabled(phase == "train"):
                for step, batch in enumerate(loader, 1):
                    dna, dna_labels = mask_sequence(batch["dna"], cfg.dna_patch, 4, 6, rng, args.mask_probability)
                    protein, aa_labels = mask_sequence(batch["protein"], cfg.protein_patch, 20, 22, rng, args.mask_probability)
                    dna_labels, aa_labels = dna_labels.to(device), aa_labels.to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=metadata["bf16"]):
                        output = model(dna.to(device), protein.to(device))
                        losses = []
                        per_token = {}
                        for key, logits, labels, prior, normalizer in (
                            ("dna", output["base_logits"], dna_labels, base_prior, math.log(4)),
                            ("protein", output["residue_logits"], aa_labels, residue_prior, math.log(20)),
                        ):
                            active = labels.ne(-100)
                            count = int(active.sum())
                            token_loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none").reshape_as(labels)
                            if count:
                                losses.append(token_loss.sum() / count / normalizer)
                            prior_loss = -prior.log()[labels.clamp_min(0)] * active
                            correct = logits.argmax(-1).eq(labels) & active
                            per_token[key] = (token_loss.detach().sum(1).cpu(), active.sum(1).cpu(), prior_loss.sum(1).cpu(), correct.sum(1).cpu())
                        if not losses:
                            raise ValueError("Batch has no maskable symbols")
                        loss = torch.stack(losses).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss")
                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        scheduler.step()
                        totals["gradient_sum"] += float(grad)
                        totals["steps"] += 1
                    for key, (losses_, n, prior_, correct_) in per_token.items():
                        for i, record_id in enumerate(batch["ids"]):
                            group = group_totals[lookup[record_id]]
                            for suffix, value in (("loss", losses_[i]), ("tokens", n[i]), ("prior_loss", prior_[i]), ("correct", correct_[i])):
                                totals[f"{key}_{suffix}"] += float(value)
                                group[f"{key}_{suffix}"] += float(value)
                    seen.update(batch["ids"])
                    if step % 100 == 0:
                        print(json.dumps({"epoch": epoch + 1, "phase": phase, "step": step, "steps": len(loader), "batch_loss": float(loss.detach()), "elapsed_seconds": prior_elapsed + time.monotonic() - started}), flush=True)
            for key in ("dna", "protein"):
                count = totals[f"{key}_tokens"]
                for field, suffix in (("ce", "loss"), ("unigram_ce", "prior_loss"), ("accuracy", "correct")):
                    result[f"{phase}_{key}_{field}"] = totals[f"{key}_{suffix}"] / count if count else None
                result[f"{phase}_{key}_masked_tokens"] = int(count)
            result[f"{phase}_unique_records"] = len(seen)
            if phase == "train" and args.sampling == "coverage" and len(seen) != len(datasets["train"]):
                raise RuntimeError("Complete-coverage sampling failed to visit every training record")
            group_scores = []
            group_report = []
            for group, values in sorted(group_totals.items()):
                scores = [values[f"{key}_loss"] / values[f"{key}_tokens"] / normalizer for key, normalizer in (("dna", math.log(4)), ("protein", math.log(20))) if values[f"{key}_tokens"]]
                if scores:
                    score = sum(scores) / len(scores)
                    group_scores.append(score)
                    group_report.append({"group": group, "normalized_reconstruction_loss": score, **dict(values)})
            result[f"{phase}_macro_reconstruction"] = sum(group_scores) / len(group_scores)
            result[f"{phase}_worst_group_reconstruction"] = max(group_scores)
            if phase == "val":
                atomic_json(args.output / "validation_groups.json", {"epoch": epoch + 1, "groups": group_report})
            else:
                result["mean_gradient_norm"] = totals["gradient_sum"] / totals["steps"]
        result["learning_rate"] = optimizer.param_groups[0]["lr"]
        result["elapsed_seconds"] = prior_elapsed + time.monotonic() - started
        history.append(result)
        atomic_json(args.output / "history.json", history)
        with (args.output / "history.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result))
            writer.writeheader()
            writer.writerows(history)
        score = result["val_macro_reconstruction"]
        improved = score < best - 1e-5
        if improved:
            best, bad_epochs = score, 0
            best_epoch = epoch + 1
        else:
            bad_epochs += 1
        payload = {"state_dict": model.state_dict(), "config": asdict(cfg), "epoch": epoch + 1, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [], "mask_rng": mask_rng.get_state(), "sampler_rng": sampler_rng.get_state(), "manifest": metadata, "best_score": best, "best_epoch": best_epoch, "bad_epochs": bad_epochs}
        atomic_checkpoint(args.output / "last.pt", payload)
        if improved:
            atomic_checkpoint(args.output / "best.pt", payload)
            atomic_json(args.output / "best_validation_groups.json", {"epoch": epoch + 1, "groups": group_report})
        print(json.dumps(result), flush=True)
        if bad_epochs >= args.patience:
            break
    metadata.update({"status": "representation_pretraining_complete", "completed_epochs": len(history), "best_epoch": best_epoch, "best_macro_validation_reconstruction": best, "elapsed_seconds": prior_elapsed + time.monotonic() - started, "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0, "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0})
    atomic_json(args.output / "completed.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--memory-gib", type=float, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--max-bp", type=int, default=2048)
    parser.add_argument("--max-aa", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-batch-size", type=int, default=0)
    parser.add_argument("--sampling", choices=("coverage", "legacy-balanced"), default="coverage")
    parser.add_argument("--extra-fraction", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--mask-probability", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--single-scale", action="store_true")
    parser.add_argument("--no-interaction", action="store_true")
    run(parser.parse_args())
