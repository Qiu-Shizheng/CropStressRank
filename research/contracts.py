from __future__ import annotations

import hashlib
from collections import defaultdict

FUNCTIONAL_ASSAYS = {"knockout", "knockdown", "overexpression", "complementation", "functional_allele", "field_genetic_validation"}
BASES = frozenset("ACGTN")


def sequence_hash(sequence: str) -> str:
    sequence = sequence.upper()
    reverse = sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
    return hashlib.sha256(min(sequence, reverse).encode()).hexdigest()


def functional_target(evidence: dict) -> tuple[float, bool]:
    if evidence.get("review_status") != "verified_primary":
        return 0.0, False
    if evidence.get("tier") not in {"T1", "T2"}:
        return 0.0, False
    if evidence.get("assay") not in FUNCTIONAL_ASSAYS:
        return 0.0, False
    if not evidence.get("source") or not evidence.get("same_species"):
        return 0.0, False
    if evidence.get("outcome") == "stress_phenotype_changed":
        return 1.0, True
    if evidence.get("outcome") == "tested_no_effect" and evidence.get("adequate_power") is True:
        return 0.0, True
    return 0.0, False


def validate_record(row: dict) -> None:
    for key in ("record_id", "gene_key", "species", "source", "split", "sequence"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Missing nonempty {key}")
    if row["split"] not in {"train", "val", "test", "quarantine"}:
        raise ValueError("Invalid split")
    if set(row["sequence"]) - BASES:
        raise ValueError("Sequence must use uppercase A/C/G/T/N")
    if not set(row["sequence"]) & set("ACGT"):
        raise ValueError("Sequence has no observed nucleotides")
    if row.get("functional_mask"):
        target, admitted = functional_target(row.get("evidence", {}))
        if not admitted or target != row.get("functional_label"):
            raise ValueError("Functional label lacks verified primary evidence")


def audit_partitions(rows: list[dict], strict_family: bool = True, heldout_species: tuple[str, ...] = ()) -> dict:
    seen = set()
    indexes = {key: defaultdict(set) for key in ("gene_key", "sequence_hash", "family_id")}
    issues = []
    counts = defaultdict(int)
    family_missing = 0
    for row in rows:
        validate_record(row)
        if row["record_id"] in seen:
            issues.append({"kind": "duplicate_record", "key": row["record_id"]})
        seen.add(row["record_id"])
        split = row["split"]
        counts[split] += 1
        if split == "quarantine":
            continue
        if row["species"] in heldout_species and split in {"train", "val"}:
            issues.append({"kind": "heldout_species_exposure", "key": row["record_id"]})
        indexes["gene_key"][row["gene_key"]].add(split)
        indexes["sequence_hash"][sequence_hash(row["sequence"])].add(split)
        if row.get("family_id"):
            indexes["family_id"][row["family_id"]].add(split)
        else:
            family_missing += 1
    overlaps = {key: {value: sorted(splits) for value, splits in index.items() if len(splits) > 1} for key, index in indexes.items()}
    for key in ("gene_key", "sequence_hash") + (("family_id",) if strict_family else ()):
        for value, splits in overlaps[key].items():
            issues.append({"kind": f"{key}_cross_split", "key": value, "splits": splits})
    if strict_family and family_missing:
        issues.append({"kind": "missing_family_assignment", "count": family_missing})
    return {"passed": not issues, "counts": dict(counts), "issues": issues, "cross_split_counts": {k: len(v) for k, v in overlaps.items()}, "missing_family_count": family_missing, "strict_family": strict_family}


def group_split(rows: list[dict], val_fraction: float = 0.15, seed: int = 42) -> list[dict]:
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = [("gene", row["gene_key"]), ("seq", sequence_hash(row["sequence"]))]
        if row.get("family_id"):
            keys.append(("family", row["family_id"]))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    members = defaultdict(list)
    for i in range(len(rows)):
        members[find(i)].append(i)
    assignments = {}
    for indices in members.values():
        key = min(rows[i]["gene_key"] for i in indices)
        number = int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16) / 2**64
        split = "val" if number < val_fraction else "train"
        for i in indices:
            assignments[i] = split
    return [{**row, "split": assignments[i]} for i, row in enumerate(rows)]
