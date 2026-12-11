"""Offline, raw-sequence-only corpus preparation for from-scratch PhytoAdaptFM.

paired_legacy.jsonl preserves pretraining row order and train/val assignments.
raw_sequences.jsonl adds one selected protein per remaining eligible gene and
repartitions connected components for development. Identical sequences retain
their gene provenance within a split; they never cross the new train/val split.
Neither output is an evaluation of historical test performance.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


PROTEIN_SPECIES = ("arabidopsis", "rice", "wheat")
TARGET_SPECIES = frozenset({"maize", "soybean"})
PROTEIN_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYX")
DNA_ALPHABET = frozenset("ACGTN")
SEED = 42
VAL_FRACTION = 0.15
SELECTION_RULE = "longest_valid_then_exact_id_then_sha256_then_header_then_input_residues"
PROVENANCE_FIELDS = (
    "record_id", "legacy_row_id", "gene_key", "gene_id", "species", "source",
    "stage", "split", "original_split", "family_id", "evidence", "legacy_positive",
)


def sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dna_rc_sha256(sequence: str) -> str | None:
    if not sequence:
        return None
    reverse = sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
    return sha256(min(sequence, reverse))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number}: expected an object")
            yield row


def gene_identity(row: dict) -> tuple[str, str]:
    for field in ("species", "gene_id", "gene_key"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Missing nonempty {field}")
    identity = (row["species"], row["gene_id"])
    if row["gene_key"] != "|".join(identity):
        raise ValueError(
            "gene_key must exactly equal species|gene_id; no ID remapping: "
            f"record_id={row.get('record_id')!r}, "
            f"gene_key={row['gene_key']!r}, expected={'|'.join(identity)!r}"
        )
    return identity


def normalize_protein(raw: str) -> tuple[str, str | None]:
    """Ignore FASTA whitespace/case and one terminal stop, never clip residues."""
    sequence = "".join(raw.split()).upper()
    if sequence.endswith("*"):
        sequence = sequence[:-1]
    if not sequence:
        return sequence, "empty_sequence"
    if set(sequence) - PROTEIN_ALPHABET:
        return sequence, "invalid_residues"
    if sequence.count("X") * 20 > len(sequence):
        return sequence, "more_than_5_percent_X"
    return sequence, None


def iter_fasta(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        header, parts = None, []
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header, parts = line[1:].strip(), []
            elif header is None:
                raise ValueError(f"{path.name}: sequence before FASTA header")
            else:
                parts.append("".join(line.split()))
        if header is not None:
            yield header, "".join(parts)


def parse_header(header: str) -> tuple[str, str | None, str, str | None]:
    tokens = header.split()
    if not tokens:
        return "", None, "", "empty_header"
    fields = []
    for token in tokens[1:]:
        if token.startswith("description:"):
            break
        fields.append(token)
    genes = [token.partition(":")[2] for token in fields if token.startswith("gene:")]
    assembly = " ".join(token for token in fields if token.partition(":")[0] in {
        "chromosome", "supercontig", "scaffold", "contig", "assembly",
    })
    if len(genes) != 1 or not genes[0]:
        reason = "missing_gene_field" if not genes else "ambiguous_or_empty_gene_field"
        return tokens[0], None, assembly, reason
    return tokens[0], genes[0], assembly, None


def length_summary(values) -> dict:
    count = total = 0
    minimum = maximum = None
    for value in values:
        count += 1
        total += value
        minimum = value if minimum is None else min(minimum, value)
        maximum = value if maximum is None else max(maximum, value)
    return {"count": count, "total": total, "min": minimum, "max": maximum}


def select_proteins(path: Path, excluded_genes=()):
    """Stream all isoforms, retaining one winner/gene and exclusion-only hashes."""
    excluded_genes = set(excluded_genes)
    selected, ranks = {}, {}
    candidates, valid = Counter(), Counter()
    rejected = Counter()
    excluded_hashes, covered_excluded_genes = set(), set()
    total = terminal_stops = missing_assembly = 0
    original_residues = processed_valid_residues = 0
    for header, raw in iter_fasta(path):
        total += 1
        original_residues += len(raw)
        protein_id, gene, assembly, header_error = parse_header(header)
        if header_error:
            rejected[header_error] += 1
            continue
        candidates[gene] += 1
        sequence, sequence_error = normalize_protein(raw)
        if sequence_error:
            rejected[sequence_error] += 1
            continue
        valid[gene] += 1
        processed_valid_residues += len(sequence)
        terminal_stops += raw.endswith("*")
        missing_assembly += not bool(assembly)
        digest = sha256(sequence)
        if gene in excluded_genes:
            # Check every valid held-out isoform, not just the selected longest.
            excluded_hashes.add(digest)
            covered_excluded_genes.add(gene)
        rank = (-len(sequence), protein_id, digest, header, raw)
        if gene not in ranks or rank < ranks[gene]:
            ranks[gene] = rank
            selected[gene] = {
                "protein_sequence": sequence, "protein_id": protein_id,
                "protein_sha256": digest, "protein_input_sha256": sha256(raw),
                "protein_header": header, "protein_assembly_header": assembly,
                "protein_source": path.name,
                "protein_original_length": len(raw),
                "protein_processed_length": len(sequence),
                "protein_terminal_stop_removed": raw.endswith("*"),
            }
    for gene, protein in selected.items():
        protein["protein_selection"] = {
            "rule": SELECTION_RULE, "candidate_isoforms": candidates[gene],
            "valid_isoforms": valid[gene],
        }
    audit = {
        "file": path.name, "sha256": file_sha256(path), "isoforms": total,
        "valid_isoforms": sum(valid.values()), "rejected_isoforms": dict(sorted(rejected.items())),
        "genes_with_exact_header": len(candidates), "selected_genes": len(selected),
        "genes_without_valid_isoform": sorted(set(candidates) - set(selected)),
        "valid_isoforms_without_assembly_header": missing_assembly,
        "terminal_stops_removed": terminal_stops,
        "all_isoform_original_residues": original_residues,
        "valid_isoform_processed_residues": processed_valid_residues,
        "selected_original_lengths": length_summary(p["protein_original_length"] for p in selected.values()),
        "selected_processed_lengths": length_summary(p["protein_processed_length"] for p in selected.values()),
    }
    return selected, audit, excluded_hashes, covered_excluded_genes


def read_legacy_index(path: Path):
    excluded, protein_hashes = set(), set()
    inline_hashes, invalid_inline_by_gene = defaultdict(set), defaultdict(Counter)
    families, sources = defaultdict(set), defaultdict(set)
    counts = Counter()
    total = 0
    for row in read_jsonl(path):
        total += 1
        key = gene_identity(row)
        split = row.get("split")
        counts[str(split)] += 1
        family = row.get("family_id")
        if family:
            if not isinstance(family, str):
                raise ValueError("family_id must be a string")
            families[key].add(family)
        if isinstance(row.get("source"), str) and row["source"]:
            sources[key].add(row["source"])
        # Unknown partitions fail closed for enlargement, as do target species.
        if split not in {"train", "val"} or key[0] in TARGET_SPECIES:
            excluded.add(key)
        raw = row.get("protein_sequence")
        if raw:
            if not isinstance(raw, str):
                raise ValueError("protein_sequence must be a string")
            sequence, error = normalize_protein(raw)
            if error:
                invalid_inline_by_gene[key][error] += 1
            else:
                inline_hashes[key].add(sha256(sequence))
    # One legacy gene can have multiple rows with different partitions/modalities.
    inline_covered = excluded.intersection(inline_hashes)
    invalid_inline = Counter()
    for key in excluded:
        protein_hashes.update(inline_hashes.get(key, ()))
        invalid_inline.update(invalid_inline_by_gene.get(key, {}))
    return excluded, protein_hashes, inline_covered, families, sources, {
        "records": total, "splits": dict(sorted(counts.items())),
        "invalid_exclusion_inline_proteins": dict(sorted(invalid_inline.items())),
        "genes_with_conflicting_family_ids": sum(len(ids) > 1 for ids in families.values()),
    }


def attach_sequences(row: dict, protein: dict | None) -> dict:
    sequence = row["sequence"]
    result = {
        **row, "sequence_original_length": len(sequence),
        "sequence_processed_length": len(sequence),
        "sequence_sha256": sha256(sequence) if sequence else None,
        "dna_rc_sha256": dna_rc_sha256(sequence), "dna_present": bool(sequence),
        "protein_sequence": "", "protein_sha256": None,
        "protein_original_length": 0, "protein_processed_length": 0,
        "protein_present": protein is not None,
        "functional_label": 0.0, "functional_mask": False,
        "truncated": False,
    }
    if protein is not None:
        result.update(protein)
    result["modality"] = "dna_protein" if sequence and protein else "dna" if sequence else "protein"
    return result


def grouping_keys(row: dict):
    yield "gene", row["gene_key"]
    if row.get("dna_rc_sha256"):
        yield "dna_rc_sha256", row["dna_rc_sha256"]
    if row.get("protein_sha256"):
        yield "protein_sha256", row["protein_sha256"]
    families = set(row.get("family_ids", []))
    if row.get("family_id"):
        families.add(row["family_id"])
    for family in sorted(families):
        yield "family_id", family


def assign_components(rows: list[dict]) -> tuple[list[dict], dict]:
    parent = list(range(len(rows)))
    size = [1] * len(rows)

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    for index, row in enumerate(rows):
        for token in grouping_keys(row):
            if token not in seen:
                seen[token] = index
                continue
            left, right = find(index), find(seen[token])
            if left != right:
                if size[left] < size[right]:
                    left, right = right, left
                parent[right] = left
                size[left] += size[right]
    members = defaultdict(list)
    for index in range(len(rows)):
        members[find(index)].append(index)
    result = [dict(row) for row in rows]
    for indices in members.values():
        anchor = min(rows[index]["gene_key"] for index in indices)
        digest = sha256(f"{SEED}|{anchor}")
        split = "val" if int(digest[:16], 16) / 2**64 < VAL_FRACTION else "train"
        for index in indices:
            result[index].update(split=split, split_component_sha256=digest)
    return result, {
        "seed": SEED, "validation_fraction": VAL_FRACTION,
        "assignment": "sha256('42|' + minimum_gene_key), first 64 bits / 2**64 < 0.15",
        "grouping": ["gene", "DNA_reverse_complement_sha256", "protein_exact_sha256", "all_existing_family_ids"],
        "components": len(members), "largest_component_records": max(map(len, members.values()), default=0),
        "legacy_records_reassigned": sum(r.get("pretraining_split") is not None and r["split"] != r["pretraining_split"] for r in result),
        "duplicate_policy": "keep gene/row provenance; coassign identical proteins, do not drop rows",
    }


def corpus_audit(rows: list[dict]) -> dict:
    indexes = {key: defaultdict(set) for key in ("gene", "dna_rc_sha256", "protein_sha256", "family_id")}
    for row in rows:
        for kind, value in grouping_keys(row):
            indexes[kind][value].add(row["split"])
    overlaps = {kind: sum(len(splits) > 1 for splits in index.values()) for kind, index in indexes.items()}
    return {
        "records": len(rows), "genes": len(indexes["gene"]),
        "species": dict(sorted(Counter(r["species"] for r in rows).items())),
        "modality": dict(sorted(Counter(r["modality"] for r in rows).items())),
        "splits": dict(sorted(Counter(r["split"] for r in rows).items())),
        "species_modality_split": [
            {"species": key[0], "modality": key[1], "split": key[2], "records": count}
            for key, count in sorted(Counter((r["species"], r["modality"], r["split"]) for r in rows).items())
        ],
        "lengths": {key: length_summary(r[key] for r in rows if r[present]) for key, present in (
            ("sequence_original_length", "dna_present"), ("sequence_processed_length", "dna_present"),
            ("protein_original_length", "protein_present"), ("protein_processed_length", "protein_present"),
        )},
        "cross_split_counts": overlaps, "split_audit_passed": not any(overlaps.values()),
        "unique_sequence_hashes": {key: len(indexes[key]) for key in ("dna_rc_sha256", "protein_sha256")},
        "incomplete_family_records": sum(not r.get("family_id") and not r.get("family_ids") for r in rows),
        "functional_labels_activated": sum(bool(r["functional_mask"]) for r in rows),
        "truncated_records": sum(bool(r["truncated"]) for r in rows),
    }


def prepare_corpus(legacy_records: Path, pretraining_records: Path, protein_dir: Path,
                   output: Path, report: Path) -> dict:
    legacy_records, pretraining_records, protein_dir, output, report = map(
        Path, (legacy_records, pretraining_records, protein_dir, output, report)
    )
    for path in (output, report):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing existing destination: {path.name}")
    if output.resolve() == report.resolve() or report.resolve() in output.resolve().parents:
        raise ValueError("Report must be a file distinct from the output directory")
    for name in ("paired_legacy.jsonl", "raw_sequences.jsonl"):
        corpus_path = (output / name).resolve()
        if report.resolve() == corpus_path or corpus_path in report.resolve().parents:
            raise ValueError("Report cannot replace or be nested under a corpus file")

    excluded, exclusion_hashes, covered, families, sources, legacy_audit = read_legacy_index(legacy_records)
    proteins, fasta_audits, invalid_genes = {}, [], set()
    for species in PROTEIN_SPECIES:
        path = protein_dir / f"{species}_pep.fa.gz"
        selections, audit, hashes, covered_genes = select_proteins(
            path, (gene for sp, gene in excluded if sp == species)
        )
        proteins.update({(species, gene): protein for gene, protein in selections.items()})
        exclusion_hashes.update(hashes)
        covered.update((species, gene) for gene in covered_genes)
        invalid_genes.update((species, gene) for gene in audit["genes_without_valid_isoform"])
        fasta_audits.append({"species": species, **audit})

    paired, present_genes, record_ids = [], set(), set()
    mismatches, unmatched, disabled_masks = Counter(), [], 0
    for original in read_jsonl(pretraining_records):
        key = gene_identity(original)
        if key[0] in TARGET_SPECIES:
            raise ValueError("Target maize/soybean records are forbidden in pretraining")
        if original.get("split") not in {"train", "val"}:
            raise ValueError("Pretraining records must have train/val splits")
        for field in ("record_id", "source", "sequence"):
            if not isinstance(original.get(field), str) or not original[field]:
                raise ValueError(f"Pretraining records need nonempty {field}")
        if original["record_id"] in record_ids:
            raise ValueError("Duplicate pretraining record_id")
        if set(original["sequence"]) - DNA_ALPHABET or not set(original["sequence"]) & set("ACGT"):
            raise ValueError("Pretraining DNA must contain observed uppercase A/C/G/T/N")
        if original.get("family_id") and not isinstance(original["family_id"], str):
            raise ValueError("family_id must be a string")
        record_ids.add(original["record_id"])
        present_genes.add(key)
        disabled_masks += bool(original.get("functional_mask"))
        row = {field: original[field] for field in PROVENANCE_FIELDS if field in original}
        known_families = set(families.get(key, ()))
        if row.get("family_id"):
            known_families.add(row["family_id"])
        row.update(
            sequence=original["sequence"], pretraining_split=original["split"],
            corpus_origin="legacy_pretraining", family_ids=sorted(known_families),
            legacy_protein_present=bool(original.get("protein_present")),
        )
        protein = proteins.get(key)
        if protein is None:
            reason = ("no_authorized_protein_fasta" if key[0] not in PROTEIN_SPECIES else
                      "no_valid_isoform" if key in invalid_genes else "no_exact_gene_header_match")
            mismatches[reason] += 1
            unmatched.append({"record_id": row["record_id"], "gene_key": row["gene_key"], "reason": reason})
        paired.append(attach_sequences(row, protein))
    if not paired:
        raise ValueError("Pretraining corpus is empty")

    enlarged = list(paired)
    exclusions = []
    for key, protein in sorted(proteins.items()):
        if key in present_genes:
            continue
        reason = ("legacy_heldout_or_quarantine_gene" if key in excluded else
                  "exact_protein_overlaps_excluded_gene" if protein["protein_sha256"] in exclusion_hashes else None)
        if reason:
            exclusions.append({"gene_key": "|".join(key), "reason": reason, "protein_sha256": protein["protein_sha256"]})
            continue
        known_families = sorted(families.get(key, ()))
        record_id = "raw_protein|" + "|".join(key)
        if record_id in record_ids:
            raise ValueError("Generated record_id collides with a pretraining record")
        record_ids.add(record_id)
        enlarged.append(attach_sequences({
            "record_id": record_id, "gene_key": "|".join(key), "species": key[0],
            "gene_id": key[1], "source": protein["protein_source"],
            "legacy_sources": sorted(sources.get(key, ())),
            "sequence": "", "split": "train", "pretraining_split": None,
            "family_id": known_families[0] if len(known_families) == 1 else "",
            "family_ids": known_families, "corpus_origin": "raw_protein_enlargement",
        }, protein))
    enlarged, split_audit = assign_components(enlarged)
    paired_audit, enlarged_audit = corpus_audit(paired), corpus_audit(enlarged)
    if not enlarged_audit["split_audit_passed"]:
        raise ValueError("Internal error: enlarged corpus has cross-split leakage")

    manifest = {
        "schema_version": 1, "model": "PhytoAdaptFM", "initialization": "from_scratch",
        "status": "development_only_not_historical_test_performance",
        "public_embeddings_used": False, "functional_labels_activated": 0,
        "input_functional_masks_disabled": disabled_masks,
        "inputs": [{"file": path.name, "sha256": file_sha256(path)} for path in (legacy_records, pretraining_records)],
        "protein_inputs": fasta_audits, "legacy_index": legacy_audit,
        "sequence_policy": {
            "dna": "unchanged uppercase A/C/G/T/N; empty only for new protein-only records",
            "protein_alphabet": "".join(sorted(PROTEIN_ALPHABET)), "max_X_fraction": 0.05,
            "normalization": "FASTA whitespace removed, uppercase, one terminal stop removed",
            "selection": SELECTION_RULE,
            "truncated_at_preparation": False, "maximum_length": None,
            "length_reference": "input to this preparation; any upstream legacy truncation is not recovered",
            "hashes": "SHA256 of UTF-8 sequence; DNA additionally canonicalized against reverse complement",
            "per_record_provenance": ["sequence_sha256", "dna_rc_sha256", "protein_sha256", "protein_input_sha256", "protein_id", "protein_header", "protein_assembly_header", "protein_selection"],
        },
        "outputs": {
            "paired_legacy.jsonl": {**paired_audit, "split_policy": "unchanged input partitions; compatibility only, inspect cross_split_counts"},
            "raw_sequences.jsonl": {**enlarged_audit, "split_policy": "seed42 connected components; development training corpus"},
        },
        "split_assignment": split_audit,
        "pairing": {"matched_records": len(paired) - len(unmatched), "mismatch_counts": dict(sorted(mismatches.items())), "unmatched_records": unmatched},
        "enlargement": {
            "added_records": len(enlarged) - len(paired),
            "excluded_counts": dict(sorted(Counter(r["reason"] for r in exclusions).items())),
            "excluded_records": exclusions,
        },
        "exclusion_coverage": {
            "policy": "exclude heldout/quarantine/unknown-partition genes and known exact proteins from NEW records only",
            "excluded_legacy_genes": len(excluded), "genes_with_protein_hash_coverage": len(covered),
            "unique_exclusion_protein_hashes": len(exclusion_hashes),
            "uncovered_genes_by_species": dict(sorted(Counter(sp for sp, gene in excluded - covered).items())),
            "target_fasta_files_read": [],
            "target_fasta_policy": "maize/soybean FASTAs never opened; legacy inline raw proteins may supply exclusion hashes only",
            "hash_sources": ["legacy_records inline raw proteins", "all valid isoforms of excluded genes in authorized FASTAs"],
            "complete": excluded <= covered,
            "original_pretraining_excluded_gene_records": sum(gene_identity(r) in excluded for r in paired),
            "original_pretraining_exclusion_protein_overlap_records": sum(r.get("protein_sha256") in exclusion_hashes for r in paired),
        },
        "family_policy": "retain known families, union all conflicting assignments; missing families are not inferred; not a strict family-transfer benchmark",
    }
    # Exclusive creation prevents accidentally replacing an existing corpus/run.
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("paired_legacy.jsonl", paired), ("raw_sequences.jsonl", enlarged)):
        path = output / name
        with path.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
        manifest["outputs"][name]["sha256"] = file_sha256(path)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n")
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-records", required=True, type=Path)
    parser.add_argument("--pretraining-records", required=True, type=Path)
    parser.add_argument("--protein-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory; must not exist")
    parser.add_argument("--report", required=True, type=Path, help="New JSON manifest file; must not exist")
    args = parser.parse_args(argv)
    manifest = prepare_corpus(args.legacy_records, args.pretraining_records, args.protein_dir, args.output, args.report)
    print(json.dumps({name: data["records"] for name, data in manifest["outputs"].items()}, sort_keys=True))


if __name__ == "__main__":
    main()
