from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(records, output):
    sequences, mapping, seen = {}, [], set()
    with records.open() as handle:
        for line in handle:
            row = json.loads(line)
            identity = row["record_id"]
            if identity in seen:
                raise ValueError("Duplicate input record")
            seen.add(identity)
            protein = row.get("protein_sequence", "")
            key = hashlib.sha256(protein.encode()).hexdigest() if protein else None
            if key:
                if set(protein) - set("ACDEFGHIKLMNPQRSTVWYX"):
                    raise ValueError("Invalid protein alphabet")
                sequences.setdefault(key, protein)
            mapping.append({"record_id": identity, "gene_key": row["gene_key"], "species": row["species"], "split": row["split"], "protein_sha256": key})
    if not sequences:
        raise ValueError("No proteins for similarity audit")
    output.mkdir(parents=True, exist_ok=False)
    fasta = output / "proteins.fasta"
    with fasta.open("w") as handle:
        for key, sequence in sorted(sequences.items()):
            handle.write(f">{key}\n{sequence}\n")
    with (output / "mapping.jsonl").open("w") as handle:
        for row in mapping:
            handle.write(json.dumps(row) + "\n")
    return fasta, mapping, set(sequences)


def read_clusters(path, expected):
    assignments = {}
    with path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 2 or any(value not in expected for value in fields):
                raise ValueError("Invalid similarity cluster record")
            representative, member = fields
            if member in assignments:
                raise ValueError("Protein assigned more than once")
            assignments[member] = representative
    if set(assignments) != expected or any(assignments[representative] != representative for representative in assignments.values()):
        raise ValueError("Clusters do not completely partition input proteins")
    return assignments


def summarize(mapping, assignments):
    groups = defaultdict(list)
    missing = []
    for row in mapping:
        if row["protein_sha256"]:
            groups[assignments[row["protein_sha256"]]].append(row)
        else:
            missing.append(row["record_id"])
    crossing = {key: rows for key, rows in groups.items() if len({r["split"] for r in rows}) > 1}
    return {"records": len(mapping), "unique_proteins": len(assignments), "similarity_clusters": len(groups), "records_without_protein": len(missing), "clusters_crossing_current_split": len(crossing), "records_in_crossing_clusters": sum(len(rows) for rows in crossing.values()), "largest_cluster_records": max(map(len, groups.values())), "cluster_size_distribution": dict(sorted(Counter(str(len(rows)) for rows in groups.values()).items())), "new_partition_created": False, "biological_orthology_established": False, "strict_family_test_established": False, "interpretation": "Operational sequence-similarity components diagnose homologous exposure in development partitions; they are not inferred orthologues or complete biological families. New partitions must be frozen and models retrained before a cluster-held-out claim."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mmseqs", required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--memory-limit", default="48G")
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Use a new audit report")
    fasta, mapping, expected = prepare(args.records, args.output)
    version = subprocess.check_output([args.mmseqs, "version"], text=True).strip()
    prefix, temporary = args.output / "similarity", args.output / "tmp"
    flags = ["--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--cluster-mode", "1", "--threads", str(args.threads), "--split-memory-limit", args.memory_limit, "-s", "7.5"]
    with (args.output / "mmseqs.log").open("w") as handle:
        subprocess.run([args.mmseqs, "easy-cluster", str(fasta), str(prefix), str(temporary), *flags], stdout=handle, stderr=subprocess.STDOUT, check=True)
    clusters = args.output / "similarity_cluster.tsv"
    assignments = read_clusters(clusters, expected)
    report = summarize(mapping, assignments)
    report.update({"records_sha256": sha256(args.records), "fasta_sha256": sha256(fasta), "cluster_sha256": sha256(clusters), "worker_sha256": sha256(Path(__file__)), "mmseqs_version": version, "flags": flags})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cluster_size_distribution"}))


if __name__ == "__main__":
    main()
