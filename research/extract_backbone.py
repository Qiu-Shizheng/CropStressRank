from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.backbone import load_verified_backbone


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--download-manifest", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-records", type=int, default=5)
    p.add_argument("--max-bp", type=int, default=2048)
    p.add_argument("--memory-gib", type=float, default=8)
    args = p.parse_args()
    if not 1 <= args.max_bp <= 8192:
        raise ValueError("PlantCAD2 context must be within 8192 nucleotides")
    if args.max_records < 0 or args.memory_gib <= 0:
        raise ValueError("Invalid extraction budget")
    torch.set_num_threads(2)
    free, total = torch.cuda.mem_get_info()
    if free < (args.memory_gib + 6) * 2**30:
        raise RuntimeError("Insufficient free memory with safety reserve")
    torch.cuda.set_per_process_memory_fraction(args.memory_gib * 2**30 / total)
    model, tokenizer, loading = load_verified_backbone(args.checkpoint, args.download_manifest)
    model.eval().cuda()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    rows = []
    with args.records.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == "train":
                rows.append(row)
                if args.max_records and len(rows) >= args.max_records:
                    break
    if not rows:
        raise ValueError("No eligible training records")
    vectors, hashes, lengths = [], [], []
    started = time.monotonic()
    with torch.inference_mode():
        for row in rows:
            sequence = row["sequence"][-args.max_bp:]
            ids = tokenizer(sequence, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
            if ids.shape[1] != len(sequence):
                raise ValueError("Tokenizer did not preserve single-nucleotide resolution")
            hidden = model(input_ids=ids, return_dict=True).last_hidden_state
            if hidden.shape[:2] != ids.shape or not torch.isfinite(hidden).all():
                raise ValueError("Invalid contextual DNA features")
            vector = torch.cat([hidden.mean(1), hidden.amax(1)], dim=-1).float().cpu().numpy()[0]
            vectors.append(vector)
            hashes.append(hashlib.sha256(sequence.encode()).hexdigest())
            lengths.append(len(sequence))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, ids=np.array([r["record_id"] for r in rows], dtype=str), sequence_sha256=np.array(hashes, dtype=str), lengths=np.array(lengths), embeddings=np.asarray(vectors, dtype=np.float32))
    report = {"model": "PlantCAD2-Small-l24-d0768", "revision": "f756c255cb76e9f538c3acec04acf4214ed03fb3", "records": len(rows), "maximum_bp": args.max_bp, "embedding_shape": list(np.asarray(vectors).shape), "pooling": "mean and maximum of all returned contextual channels without RC-channel folding", "checkpoint_loading": loading, "elapsed_seconds": time.monotonic() - started, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "scope": "offline_embedding_verification_no_downstream_performance_claim", "all_finite": bool(np.isfinite(vectors).all()), "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
