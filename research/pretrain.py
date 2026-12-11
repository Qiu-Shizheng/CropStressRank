from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from research.contracts import audit_partitions
from research.data import GeneDataset, collate_genes, mask_dna
from research.model import CropStressFoundation, FoundationConfig


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free < (args.memory_gib + 6) * 2**30:
            raise RuntimeError("Insufficient GPU headroom with a 6 GiB safety reserve")
        torch.cuda.set_per_process_memory_fraction(args.memory_gib * 2**30 / total)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in args.records.read_text().splitlines()]
    audit = audit_partitions(rows, strict_family=not args.development, heldout_species=tuple(args.heldout_species))
    if not audit["passed"]:
        raise ValueError(f"Partition audit failed: {audit['issues'][:3]}")
    train = GeneDataset(args.records, "train", args.proteins, args.train_limit)
    val = GeneDataset(args.records, "val", args.proteins, args.val_limit)
    if not len(train) or not len(val):
        raise ValueError("Training and validation must both be nonempty")
    cfg = FoundationConfig(max_bp=args.max_bp, d_model=args.width, n_heads=args.heads, n_layers=args.layers)
    backbone = None
    if args.dna_backbone:
        if not args.backbone_manifest or device.type != "cuda":
            raise ValueError("The verified PlantCAD2 integration requires its manifest and CUDA")
        from research.backbone import FrozenPlantDNA
        backbone = FrozenPlantDNA(args.dna_backbone, args.backbone_manifest).to(device)
        cfg = replace(cfg, dna_feature_dim=backbone.output_dim)
    collate = partial(collate_genes, max_bp=cfg.max_bp, patch_bp=cfg.patch_bp, protein_dim=cfg.protein_dim)
    groups = [(r["species"], r["source"]) for r in train.rows]
    counts = {group: groups.count(group) for group in set(groups)}
    sampler_rng = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler([1 / counts[group] for group in groups], len(train), generator=sampler_rng)
    loaders = {"train": DataLoader(train, batch_size=args.batch_size, sampler=sampler, collate_fn=collate), "val": DataLoader(val, batch_size=args.batch_size, shuffle=False, collate_fn=collate)}
    vectors = [train.proteins[r["record_id"]] for r in train.rows if r["record_id"] in train.proteins]
    if vectors:
        matrix = np.asarray(vectors)
        mean, scale = torch.tensor(matrix.mean(0), device=device), torch.tensor(matrix.std(0).clip(1e-3), device=device)
    else:
        mean, scale = torch.zeros(cfg.protein_dim, device=device), torch.ones(cfg.protein_dim, device=device)
    model = CropStressFoundation(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    warmup = max(1, int(len(loaders["train"]) * args.epochs * 0.1))
    total_steps = len(loaders["train"]) * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / warmup, max(0.05, (total_steps - step) / max(total_steps - warmup, 1))))
    metadata = {
        "model": "CropStressRank research representation", "config": asdict(cfg),
        "development_only": args.development, "records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(),
        "train_records": len(train), "val_records": len(val), "train_species": sorted({r["species"] for r in train.rows}),
        "partition_audit": audit, "parameters": sum(p.numel() for p in model.parameters()),
        "trained_tasks": ["masked_nucleotide_reconstruction"] + (["masked_protein_reconstruction"] if vectors else []),
        "untrained_heads": ["functional", "stress", "response", "expression", "accessibility", "intervention"],
        "functional_performance": None, "seed": args.seed, "epochs_requested": args.epochs,
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU", "torch": torch.__version__,
        "dna_encoder": "frozen_PlantCAD2_S" if backbone else "randomly_initialized_patch_embedding",
        "backbone_parameters": sum(p.numel() for p in backbone.parameters()) if backbone else 0,
        "backbone_manifest_sha256": hashlib.sha256(args.backbone_manifest.read_bytes()).hexdigest() if backbone else None,
        "backbone_adapted": False,
    }
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    best, patience, history = float("inf"), 0, []
    started = time.monotonic()
    mask_rng = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        row = {"epoch": epoch + 1}
        for phase, loader in loaders.items():
            model.train(phase == "train")
            rng = mask_rng if phase == "train" else torch.Generator().manual_seed(1907)
            totals = {"base_loss": 0., "correct": 0., "bases": 0, "protein_loss": 0., "proteins": 0}
            with torch.set_grad_enabled(phase == "train"):
                for batch in loader:
                    dna, targets = mask_dna(batch["dna"], rng, cfg.patch_bp)
                    present = batch["protein_present"].to(device)
                    hide = (torch.rand(present.shape, generator=rng).to(device) < 0.5) & present
                    protein = (batch["protein"].to(device) - mean) / scale
                    dna = dna.to(device)
                    features = backbone(dna) if backbone else None
                    output = model(dna, protein, present & ~hide, dna_features=features)
                    targets = targets.to(device)
                    count = targets.ne(-100).sum()
                    base_loss = F.cross_entropy(output["base_logits"].flatten(0, 1), targets.flatten())
                    protein_loss = F.mse_loss(output["protein_reconstruction"][hide], protein[hide]) if hide.any() else output["embedding"].sum() * 0
                    loss = base_loss + args.protein_weight * protein_loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                    totals["base_loss"] += float(base_loss.detach()) * int(count)
                    totals["bases"] += int(count)
                    totals["correct"] += int(((output["base_logits"].argmax(-1) == targets) & targets.ne(-100)).sum())
                    totals["protein_loss"] += float(protein_loss.detach()) * int(hide.sum())
                    totals["proteins"] += int(hide.sum())
            row[f"{phase}_base_loss"] = totals["base_loss"] / totals["bases"]
            row[f"{phase}_base_accuracy"] = totals["correct"] / totals["bases"]
            row[f"{phase}_protein_mse"] = totals["protein_loss"] / totals["proteins"] if totals["proteins"] else None
            row[f"{phase}_masked_bases"] = totals["bases"]
            row[f"{phase}_masked_proteins"] = totals["proteins"]
        score = row["val_base_loss"] + args.protein_weight * (row["val_protein_mse"] or 0)
        row["selection_loss"] = score
        row["learning_rate"] = optimizer.param_groups[0]["lr"]
        history.append(row)
        with (args.output / "history.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "config": asdict(cfg), "protein_mean": mean, "protein_scale": scale, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [], "mask_rng": mask_rng.get_state(), "sampler_rng": sampler_rng.get_state(), "manifest": metadata}
        torch.save(payload, args.output / "last.pt")
        if score < best:
            best, patience = score, 0
            torch.save(payload, args.output / "best.pt")
        else:
            patience += 1
        print(json.dumps(row), flush=True)
        if patience >= args.patience:
            break
    metadata.update({"completed_epochs": len(history), "best_validation_loss": best, "elapsed_seconds": time.monotonic() - started, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0, "status": "development_pretraining_complete" if args.development else "pretraining_complete"})
    (args.output / "completed.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--proteins", type=Path)
    p.add_argument("--dna-backbone", type=Path)
    p.add_argument("--backbone-manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--development", action="store_true")
    p.add_argument("--heldout-species", nargs="*", default=["maize", "soybean"])
    p.add_argument("--max-bp", type=int, default=2048)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--protein-weight", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--memory-gib", type=float, default=8)
    run(p.parse_args())
