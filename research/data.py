from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from research.contracts import validate_record


class GeneDataset(Dataset):
    def __init__(self, records: Path, split: str, proteins: Path | None = None, limit: int = 0):
        self.rows = []
        for line in records.read_text().splitlines():
            row = json.loads(line)
            validate_record(row)
            if row["split"] == split:
                self.rows.append(row)
        if limit:
            self.rows = random.Random(42).sample(self.rows, min(limit, len(self.rows)))
        self.proteins = {}
        if proteins:
            with np.load(proteins, allow_pickle=False) as data:
                ids, embeddings = data["ids"].astype(str), data["embeddings"].astype(np.float32)
                if len(ids) != len(embeddings) or len(set(ids)) != len(ids) or not np.isfinite(embeddings).all():
                    raise ValueError("Invalid embedding archive")
                self.proteins = dict(zip(ids, embeddings))
        for row in self.rows:
            if row.get("protein_present") and row["record_id"] not in self.proteins:
                raise ValueError("Declared protein embedding is absent")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return row, self.proteins.get(row["record_id"])


def collate_genes(items, max_bp: int, patch_bp: int, protein_dim: int):
    length = min(max_bp, math.ceil(max(len(row["sequence"]) for row, _ in items) / patch_bp) * patch_bp)
    dna = torch.zeros(len(items), length, dtype=torch.long)
    protein = torch.zeros(len(items), protein_dim)
    present = torch.zeros(len(items), dtype=torch.bool)
    table = str.maketrans({"A": "1", "C": "2", "G": "3", "T": "4", "N": "5"})
    for i, (row, embedding) in enumerate(items):
        seq = row["sequence"][-length:]
        dna[i, -len(seq):] = torch.tensor([int(base) for base in seq.translate(table)])
        if embedding is not None:
            if len(embedding) != protein_dim:
                raise ValueError("Protein embedding dimension mismatch")
            protein[i] = torch.from_numpy(embedding)
            present[i] = True
    return {"dna": dna, "protein": protein, "protein_present": present}


def mask_dna(dna, generator, patch_bp: int, probability: float = 0.15):
    masked = dna.clone()
    selected = torch.rand((dna.shape[0], dna.shape[1] // patch_bp), generator=generator).repeat_interleave(patch_bp, dim=1)
    observed = (dna >= 1) & (dna <= 4)
    target_mask = (selected < probability) & observed
    for i in range(len(dna)):
        if observed[i].any() and not target_mask[i].any():
            positions = observed[i].nonzero().flatten()
            index = int(torch.randint(len(positions), (1,), generator=generator))
            position = int(positions[index])
            lo = position // patch_bp * patch_bp
            target_mask[i, lo:lo + patch_bp] = observed[i, lo:lo + patch_bp]
    masked[target_mask] = 6
    targets = (dna - 1).masked_fill(~target_mask, -100)
    return masked, targets
