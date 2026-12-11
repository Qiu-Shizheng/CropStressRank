from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt.data import AMINO_ACIDS, collate_raw
from research.phytoadapt.model import PhytoAdaptConfig, PhytoAdaptFM


def load_representation(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["manifest"]["model"] != "PhytoAdaptFM":
        raise ValueError("Checkpoint is not PhytoAdaptFM")
    cfg = PhytoAdaptConfig(**checkpoint["config"])
    model = PhytoAdaptFM(cfg)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint["manifest"], checkpoint["epoch"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("Encoding outputs must use new destinations")
    torch.set_num_threads(args.threads)
    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    if not rows or any(not r.get("record_id") for r in rows) or len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("Input requires unique nonempty records")
    for row in rows:
        if not row.get("sequence") and not row.get("protein_sequence"):
            raise ValueError("Each record requires DNA or protein sequence")
        if set(row.get("sequence", "")) - set("ACGTN") or set(row.get("protein_sequence", "")) - set(AMINO_ACIDS + "X"):
            raise ValueError("Input sequence has invalid characters")
    device = torch.device(args.device)
    model, manifest, epoch = load_representation(args.checkpoint, device)
    cfg, limits = model.config, manifest["input_limits"]
    vectors = []
    started = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(rows), args.batch_size):
            batch = collate_raw(rows[offset:offset + args.batch_size], limits["max_bp"], limits["max_aa"], cfg.dna_patch, cfg.protein_patch)
            output = model(batch["dna"].to(device), batch["protein"].to(device), reconstruct=False)
            vectors.append(output["embedding"].float().cpu().numpy())
    elapsed = time.monotonic() - started
    matrix = np.concatenate(vectors)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite representation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, ids=np.asarray([r["record_id"] for r in rows]), embeddings=matrix)
    report = {"model": "PhytoAdaptFM", "task": "representation_only", "records": len(rows), "dimensions": matrix.shape[1], "checkpoint_epoch": epoch, "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(), "inference_seconds_excluding_model_load": elapsed, "untrained_tasks": manifest["untrained_tasks"], "stress_predictions_emitted": False, "input_limits": limits, "truncated_records": {"dna": sum(len(r.get("sequence", "")) > limits["max_bp"] for r in rows), "protein": sum(len(r.get("protein_sequence", "")) > limits["max_aa"] for r in rows)}}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
