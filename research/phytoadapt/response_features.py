"""Exact position-stratified words. Pretraining targets use two disjoint block sets."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.data import AMINO_ACIDS

SCHEMA = {"dna": ("ACGT", (4, 5), 64), "aa": (AMINO_ACIDS, (1, 2, 3), 32)}


def words(seq, symbols, widths, block):
    base = len(symbols)
    lookup = np.full(256, base, dtype=np.int32)
    lookup[list(symbols.encode())] = np.arange(base)
    codes = lookup[np.frombuffer(seq.encode(), dtype=np.uint8)]
    ids = np.zeros(len(seq), dtype=np.int32)
    ok = np.ones(len(seq), bool)
    output = []
    for k in range(1, max(widths) + 1):
        n = max(0, len(seq) - k + 1)
        ids = ids[:n] * base + codes[k-1:]
        ok = ok[:n] & (codes[k-1:] < base)
        if k in widths:
            offset = np.arange(n)
            valid = ok & (offset % block <= block - k)
            index = (offset[valid] // block % 2) * base ** k + ids[valid]
            output.append(np.bincount(index, minlength=2 * base ** k).reshape(2, -1))
    return np.concatenate(output, axis=1)


def extract(folder):
    path = folder / "rows.jsonl"
    audit = json.loads((folder / "audit.json").read_text())
    if sha256(path) != audit["rows_sha256"]:
        raise ValueError("Stale input")
    n = sum(audit[k]["n"] for k in ("train", "val", "rice"))
    arrays = {k: np.zeros((n, 2, sum(len(symbols)**w for w in widths)), dtype=np.uint16)
              for k, (symbols, widths, _) in SCHEMA.items()}
    for i, line in enumerate(path.open()):
        r = json.loads(line)
        for k, spec in SCHEMA.items():
            if len(r[k]) > 65535:
                raise ValueError("Overflow")
            arrays[k][i] = words(r[k], *spec)
    out = folder / "words.npz"
    with out.open("xb") as f:
        np.savez_compressed(f, source=audit["rows_sha256"], **arrays)
    print(sha256(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    extract(p.parse_args().folder)
