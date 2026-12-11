from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from research.contracts import sequence_hash
from research.phytoadapt.audit_homology import read_clusters, sha256


def partition(rows, assignments, seed=42, val_fraction=0.15):
    if not rows or not 0 < val_fraction < 1:
        raise ValueError("Invalid partition input")
    parents = list(range(len(rows)))
    seen, keys_by_row, identifiers = {}, [], set()

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, row in enumerate(rows):
        if row["record_id"] in identifiers:
            raise ValueError("Duplicate record identifier")
        identifiers.add(row["record_id"])
        if row["species"] in {"maize", "soybean"} or row["split"] not in {"train", "val"}:
            raise ValueError("Test or excluded-species record")
        if row.get("functional_mask"):
            raise ValueError("Sequence partition cannot admit functional supervision")
        keys = [("gene", row["gene_key"])]
        dna, protein = row.get("sequence", ""), row.get("protein_sequence", "")
        if not dna and not protein:
            raise ValueError("Empty record")
        if dna:
            keys.append(("dna", sequence_hash(dna)))
        if protein:
            digest = hashlib.sha256(protein.encode()).hexdigest()
            if digest not in assignments:
                raise ValueError("Protein missing from audited clusters")
            keys.append(("similarity", assignments[digest]))
        families = set(row.get("family_ids", []))
        if row.get("family_id"):
            families.add(row["family_id"])
        keys.extend(("family", value) for value in families)
        keys_by_row.append(keys)
        for key in keys:
            if key in seen:
                parents[find(index)] = find(seen[key])
            else:
                seen[key] = index

    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    decisions, components = {}, {}
    for members in groups.values():
        key = min(rows[index]["record_id"] for index in members)
        component = hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()
        split = "val" if int(component[:16], 16) / 2**64 < val_fraction else "train"
        for index in members:
            decisions[index], components[index] = split, component

    output, crossing = [], defaultdict(set)
    for index, row in enumerate(rows):
        protein = row.get("protein_sequence", "")
        cluster = assignments[hashlib.sha256(protein.encode()).hexdigest()] if protein else None
        output.append({**row, "previous_development_split": row["split"],
                       "split": decisions[index], "partition_component": components[index],
                       "protein_similarity_cluster": cluster,
                       "partition_policy": "protein_similarity_gene_exact_sequence_known_family_connected_v1"})
        for key in keys_by_row[index]:
            crossing[key].add(decisions[index])
    if any(len(value) != 1 for value in crossing.values()):
        raise AssertionError("Connected partition leaked")
    counts = Counter(row["split"] for row in output)
    if set(counts) != {"train", "val"}:
        raise ValueError("Partition has an empty split; do not choose another seed post hoc")
    return output, {
        "records": len(rows), "connected_components": len(groups),
        "split_counts": dict(counts), "cross_partition_component_count": 0,
        "species_split_counts": dict(Counter(f"{r['split']}:{r['species']}" for r in output)),
        "records_without_protein_similarity_coverage": sum(not r.get("protein_sequence") for r in rows),
        "changed_split_records": sum(r["split"] != r["previous_development_split"] for r in output),
        "seed": seed, "validation_fraction_target": val_fraction,
        "labels_used_to_partition": False, "model_trained_on_new_partition": False,
        "biological_orthology_established": False, "strict_complete_family_claim": False,
        "warning": "Operational similarity holdout only. DNA-only records retain incomplete family coverage. Retraining is mandatory; previous checkpoints have seen the new validation set."
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Use a new partition destination")
    audit = json.loads(args.audit.read_text())
    if sha256(args.records) != audit["records_sha256"] or sha256(args.clusters) != audit["cluster_sha256"]:
        raise ValueError("Inputs differ from completed similarity audit")
    rows = [json.loads(line) for line in args.records.read_text().splitlines()]
    expected = {hashlib.sha256(r["protein_sequence"].encode()).hexdigest() for r in rows if r.get("protein_sequence")}
    assignments = read_clusters(args.clusters, expected)
    output, report = partition(rows, assignments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        for row in output:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    report.update({"input_sha256": sha256(args.records), "output_sha256": sha256(args.output),
                   "clusters_sha256": sha256(args.clusters), "worker_sha256": sha256(Path(__file__))})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
