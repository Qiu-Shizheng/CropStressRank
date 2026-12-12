from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from research.contracts import sequence_hash

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def read_and_audit(path: Path, heldout_species=("maize", "soybean"), max_bp=None, max_aa=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    seen = set()
    keys = defaultdict(set)
    counts = defaultdict(int)
    missing_family = 0
    for row in rows:
        record_id = row["record_id"]
        if record_id in seen:
            raise ValueError("Duplicate record identifier")
        seen.add(record_id)
        if row["split"] not in {"train", "val"} or row["species"] in heldout_species:
            raise ValueError("Corpus contains a test partition or excluded species")
        if row.get("functional_mask"):
            raise ValueError("Representation corpus cannot silently activate functional supervision")
        dna, protein = row.get("sequence", ""), row.get("protein_sequence", "")
        if not dna and not protein:
            raise ValueError("No sequence modality available")
        if set(dna) - set("ACGTN") or set(protein) - set(AMINO_ACIDS + "X"):
            raise ValueError("Invalid sequence alphabet")
        if (dna and not set(dna) & set("ACGT")) or (protein and not set(protein) & set(AMINO_ACIDS)):
            raise ValueError("A declared modality contains no observed symbols")
        dna_view = dna[-max_bp:] if max_bp else dna
        protein_view = protein[:max_aa] if max_aa else protein
        if (dna_view and not set(dna_view) & set("ACGT")) or (protein_view and not set(protein_view) & set(AMINO_ACIDS)):
            raise ValueError("Effective cropped modality contains no observed symbols; rebuild the corpus")
        keys[("gene", row["gene_key"])].add(row["split"])
        for field in ("protein_similarity_cluster", "partition_component"):
            if row.get(field):
                keys[(field, row[field])].add(row["split"])
        if row.get("partition_policy", "").startswith("protein_similarity_") and (
            not row.get("partition_component") or (protein and not row.get("protein_similarity_cluster"))
        ):
            raise ValueError("Incomplete similarity partition metadata")
        if dna:
            keys[("dna", sequence_hash(dna))].add(row["split"])
        if protein:
            keys[("protein", hashlib.sha256(protein.encode()).hexdigest())].add(row["split"])
        if dna_view:
            keys[("effective_dna", sequence_hash(dna_view))].add(row["split"])
        if protein_view:
            keys[("effective_protein", hashlib.sha256(protein_view.encode()).hexdigest())].add(row["split"])
        families = set(row.get("family_ids", []))
        if row.get("family_id"):
            families.add(row["family_id"])
        if families:
            for family in families:
                keys[("family", family)].add(row["split"])
        else:
            missing_family += 1
        counts[f"{row['split']}:{row['species']}"] += 1
    overlaps = [(kind, key) for (kind, key), split in keys.items() if len(split) > 1]
    if overlaps:
        raise ValueError(f"Cross-partition leakage: {overlaps[:5]}")
    return rows, {"passed": True, "rows": len(rows), "counts": dict(counts), "missing_family": missing_family, "strict_family_ready": missing_family == 0, "heldout_species": list(heldout_species), "effective_view_limits": {"max_bp": max_bp, "max_aa": max_aa}}


class RawSequences(Dataset):
    def __init__(self, rows, split, limit=0):
        self.rows = [r for r in rows if r["split"] == split]
        if limit:
            self.rows = random.Random(42).sample(self.rows, min(limit, len(self.rows)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate_raw(rows, max_bp, max_aa, dna_patch, protein_patch):
    if max_bp % dna_patch or max_aa % protein_patch:
        raise ValueError("Configured length limits must divide patch lengths")
    dna_length = min(max_bp, max(dna_patch, math.ceil(max(len(r.get("sequence", "")) for r in rows) / dna_patch) * dna_patch))
    aa_length = min(max_aa, max(protein_patch, math.ceil(max(len(r.get("protein_sequence", "")) for r in rows) / protein_patch) * protein_patch))
    dna = torch.zeros(len(rows), dna_length, dtype=torch.long)
    protein = torch.zeros(len(rows), aa_length, dtype=torch.long)
    bases = {symbol: i + 1 for i, symbol in enumerate("ACGTN")}
    amino = {symbol: i + 1 for i, symbol in enumerate(AMINO_ACIDS + "X")}
    for i, row in enumerate(rows):
        seq = row.get("sequence", "")[-dna_length:]
        residues = row.get("protein_sequence", "")[:aa_length]
        if seq:
            dna[i, -len(seq):] = torch.tensor([bases[base] for base in seq])
        if residues:
            protein[i, :len(residues)] = torch.tensor([amino[aa] for aa in residues])
    return {"dna": dna, "protein": protein, "ids": [r["record_id"] for r in rows]}


def mask_sequence(sequence, patch, alphabet_size, mask_id, rng, probability=0.2):
    if not 0 < probability <= 1:
        raise ValueError("Mask probability must be in (0,1]")
    valid = (sequence >= 1) & (sequence <= alphabet_size)
    draw = torch.rand((len(sequence), sequence.shape[1] // patch), generator=rng)
    selected = draw.lt(probability).repeat_interleave(patch, 1) & valid
    for i in range(len(sequence)):
        if valid[i].any() and not selected[i].any():
            positions = valid[i].nonzero().flatten()
            position = int(positions[int(torch.randint(len(positions), (1,), generator=rng))])
            lo = position // patch * patch
            selected[i, lo:lo + patch] = valid[i, lo:lo + patch]
    return sequence.masked_fill(selected, mask_id), (sequence - 1).masked_fill(~selected, -100)
