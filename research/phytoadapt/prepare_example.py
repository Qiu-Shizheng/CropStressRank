from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from cropstressrank.protein import read_fasta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("examples/input"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output.name)
    genes = args.input / "example_genes.csv"
    proteins = args.input / "example_proteins.fasta"
    amino_acids = read_fasta(proteins)
    rows = list(csv.DictReader(genes.open()))
    if len({r["id"] for r in rows}) != len(rows) or any(r["id"] not in amino_acids for r in rows):
        raise ValueError("Examples require exact unique DNA/protein identifiers")
    values = [{"record_id": row["id"], "sequence": row["promoter_sequence"], "protein_sequence": amino_acids[row["id"]]} for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in values))
    report = {"task": "representation_interface_test_only", "records": len(values), "functional_benchmark": False, "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (genes, proteins)}, "attribution": "Existing public release example_metadata.csv; no new experimental labels created", "public_model_embeddings_read": False}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
