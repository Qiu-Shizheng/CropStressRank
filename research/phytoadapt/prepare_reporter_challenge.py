"""Reserve all complete S4 positional-saturation edits for frozen-design transfer.

This is same-study GATC-design -> positional-saturation transfer, not an unseen
primitive-edit, species or family test. No fitting, inference, label-dependent
selection or new split assignment is performed. Original GATC train/val/test
values describe prior gene exposure, NOT permission to train on challenge rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from . import prepare_reporter as base
else:
    import prepare_reporter as base


MUTATION = re.compile(r"mutateNC_([acgt])2([acgt]?)_([1-9][0-9]*)")
DELETION = re.compile(r"delete_([1-9][0-9]*)_([1-9][0-9]*)")
OVERLAPPING_MOTIF = re.compile(r"(?=(" + base.MOTIF.pattern + r"))")
EMPTY_CONTROL = "No insretion (no modification)"
STRATA = (*base.SPLITS, "absent")
EDIT_CLASSES = ("single_base_substitution", "single_base_deletion", "ten_base_deletion")
CLAIM = "Frozen GATC-design to positional-saturation same-study reporter transfer"


def source_gene(value):
    if not isinstance(value, str) or not re.fullmatch(r"AT[1-5CM]G[0-9]{5}", value):
        raise ValueError("Expected exact Arabidopsis source gene")
    return value


def load_gatc(records_path, metadata_path, workbook_hash):
    metadata = json.loads(metadata_path.read_text())
    if metadata["source"]["workbook_sha256"] != workbook_hash:
        raise ValueError("Original GATC workbook provenance mismatch")
    if metadata["outputs"]["records.jsonl"]["sha256"] != base.file_sha256(records_path):
        raise ValueError("Original GATC records hash mismatch")
    rows = [json.loads(line) for line in records_path.read_text().splitlines()]
    genes, parents, membership, sequences, pairs, variants = {}, {}, {}, defaultdict(set), defaultdict(set), set()
    for row in rows:
        variant = base.identifier(row["variant_id"], "GATC OP2")
        parent = base.identifier(row["parent_id"], "GATC OP1")
        gene = source_gene(row["source_gene"])
        split, group = row["split"], row["split_group_id"]
        if variant in variants or split not in base.SPLITS or not re.fullmatch(r"[0-9a-f]{64}", group):
            raise ValueError("Invalid original GATC identity or partition")
        variants.add(variant)
        ref, alt = (base.dna(row[key], key) for key in ("ref_sequence", "alt_sequence"))
        if row["source_species"] != "arabidopsis" or row["host_species"] != "arabidopsis" or row["unit"] != "log2_activity":
            raise ValueError("Unexpected original GATC species or unit")
        for key in (("gene", gene), ("parent", parent), ("sequence", ref), ("sequence", alt)):
            if membership.setdefault(key, (split, group)) != (split, group):
                raise ValueError("Original GATC gene, parent or sequence crosses groups")
        genes[gene] = (split, group)
        values = [base.activity(row[key]) for key in
                  ("ref_activity_35S", "ref_activity_pTRP1", "alt_activity_35S", "alt_activity_pTRP1")]
        if any(value is None for value in values):
            raise ValueError("Incomplete original GATC matched activities")
        for target, modified, unmodified in (("delta_35S", values[2], values[0]),
                                            ("delta_pTRP1", values[3], values[1])):
            if base.activity(row[target]) != modified - unmodified or not math.isfinite(modified - unmodified):
                raise ValueError("Original GATC target is not its matched delta")
        identity = (gene, ref, values[0], values[1], split, group)
        if parents.setdefault(parent, identity) != identity:
            raise ValueError("Inconsistent original GATC parent")
        for sequence in (ref, alt):
            sequences[sequence].add(split)
        pairs[(ref, alt)].add(split)
    if not rows or len(rows) != metadata["totals"]["records"]:
        raise ValueError("Original GATC record count mismatch")
    for split in base.SPLITS:
        if sum(row["split"] == split for row in rows) != metadata["splits"][split]["records"]:
            raise ValueError("Original GATC split count mismatch")
    return {"metadata": metadata, "genes": genes, "parents": parents,
            "sequences": sequences, "pairs": pairs, "variants": variants}


def validate_edit(modification, ref, alt):
    match = MUTATION.fullmatch(modification)
    if match:
        old, new, position = match.groups()
        start = end = int(position)
        if not 1 <= start <= len(ref) or ref[start - 1] != old.upper() or old == new:
            raise ValueError(f"Invalid saturation substitution/deletion: {modification}")
        expected = ref[:start - 1] + new.upper() + ref[start:]
        kind = "single_base_substitution" if new else "single_base_deletion"
    else:
        match = DELETION.fullmatch(modification)
        if not match:
            raise ValueError(f"Unknown saturation modification: {modification}")
        start, end = map(int, match.groups())
        if not 1 <= start <= end <= len(ref) or end - start != 9 or start % 2 != 1:
            raise ValueError(f"Invalid saturation block deletion: {modification}")
        expected, kind = ref[:start - 1] + ref[end:], "ten_base_deletion"
    if expected != alt:
        raise ValueError(f"Modification does not reproduce edited sequence: {modification}")
    return kind, start, end


def summarize(rows):
    return {"records": len(rows), "reporter_delta_labels": 2 * len(rows),
            "parents": len({row["parent_id"] for row in rows}),
            "source_genes": len({row["source_gene"] for row in rows}),
            "unique_edited_sequences": len({row["alt_sequence"] for row in rows}),
            "unique_ref_alt_pairs": len({(row["ref_sequence"], row["alt_sequence"]) for row in rows}),
            "zero_net_motif_changes": sum(row["zero_net_motif_change"] for row in rows),
            "changed_motif_count": sum(not row["zero_net_motif_change"] for row in rows),
            "zero_net_motif_changes_overlapping": sum(row["zero_net_motif_change_overlapping"] for row in rows),
            "changed_motif_count_overlapping": sum(not row["zero_net_motif_change_overlapping"] for row in rows),
            "gatc_edited_sequence_overlap_rows": sum(bool(row["gatc_alt_sequence_overlap_splits"]) for row in rows),
            "gatc_pair_overlap_rows": sum(bool(row["gatc_pair_overlap_splits"]) for row in rows)}


def read_challenge(workbook, gatc):
    import openpyxl

    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    sources, rows, seen = {}, [], set()
    counts, missing_patterns = Counter(), Counter()
    parent_audit, modifications, baselines = {}, {}, {}
    try:
        for _, row in base.sheet_rows(book[base.S3], base.S3_FIELDS):
            parent = base.identifier(row["Sequence index OP1"], "OP1")
            if parent in sources:
                raise ValueError("Duplicate S3 parent ID")
            sources[parent] = row
        counts["s3_parent_rows"] = len(sources)
        for excel_row, row in base.sheet_rows(book[base.S4], base.S4_FIELDS):
            counts["s4_rows"] += 1
            modification = row["modification"]
            if isinstance(modification, str) and base.DESIGN.match(modification):
                counts["excluded_gatc_design_rows"] += 1
                continue
            if modification == EMPTY_CONTROL:
                counts["excluded_no_insertion_control_rows"] += 1
                continue
            if not isinstance(modification, str):
                raise ValueError("Missing saturation modification")
            parent = base.identifier(row["Sequence index OP1"], "OP1")
            variant = base.identifier(row["Sequence index OP2"], "OP2")
            if variant in seen or variant in gatc["variants"]:
                raise ValueError("Duplicate or GATC-overlapping saturation variant ID")
            seen.add(variant)
            if parent not in sources:
                raise ValueError("Saturation parent absent from S3")
            source = sources[parent]
            gene = source_gene(source["Origin"])
            ref, alt = base.dna(source["Sequence"], "reference"), base.dna(row["Sequence"], "edited")
            kind, start, end = validate_edit(modification, ref, alt)
            split, group = gatc["genes"].get(gene, ("absent", None))
            values = [base.activity(row[key]) for key in base.S4_FIELDS[4:]]
            for index, value in enumerate(values[:2]):
                if value is not None and baselines.setdefault((parent, index), value) != value:
                    raise ValueError("Inconsistent S4 saturation parent baseline")
            if parent in gatc["parents"]:
                original = gatc["parents"][parent]
                if original[:2] != (gene, ref):
                    raise ValueError("Saturation/GATC parent sequence or gene mismatch")
                if any(value is not None and value != original[2 + i] for i, value in enumerate(values[:2])):
                    raise ValueError("Saturation/GATC matched S4 baseline mismatch")
            counts["saturation_rows"] += 1
            audit = parent_audit.setdefault(parent, {
                "parent_id": parent, "source_gene": gene, "original_gatc_split": split,
                "original_gatc_split_group_id": group, "original_gatc_parent_overlap": parent in gatc["parents"],
                "rows": 0, "complete_rows": 0, "incomplete_rows": 0, "edit_classes": Counter(),
            })
            audit["rows"] += 1
            inventory = modifications.setdefault(modification, {"edit_class": kind, "rows": 0, "complete_rows": 0})
            inventory["rows"] += 1
            missing = [key for key, value in zip(base.S4_FIELDS[4:], values) if value is None]
            if missing:
                audit["incomplete_rows"] += 1
                counts["incomplete_two_backbone_rows"] += 1
                counts.update("missing_" + key for key in missing)
                missing_patterns[",".join(missing)] += 1
                continue
            u35, up, m35, mp = values
            d35, dp = m35 - u35, mp - up
            if not math.isfinite(d35) or not math.isfinite(dp):
                raise ValueError("Nonfinite matched saturation delta")
            audit["complete_rows"] += 1
            audit["edit_classes"][kind] += 1
            inventory["complete_rows"] += 1
            ref_count, alt_count = len(base.MOTIF.findall(ref)), len(base.MOTIF.findall(alt))
            ref_overlap, alt_overlap = len(OVERLAPPING_MOTIF.findall(ref)), len(OVERLAPPING_MOTIF.findall(alt))
            rows.append({
                "record_id": f"voichek2024|OP2|{variant}", "ref_sequence": ref, "alt_sequence": alt,
                "parent_id": parent, "variant_id": variant, "source_gene": gene, "modification": modification,
                "delta_35S": d35, "delta_pTRP1": dp, "ref_activity_35S": u35, "alt_activity_35S": m35,
                "ref_activity_pTRP1": up, "alt_activity_pTRP1": mp,
                "ref_gatc_motif_count": ref_count, "alt_gatc_motif_count": alt_count,
                "delta_gatc_motif_count": alt_count - ref_count, "zero_net_motif_change": ref_count == alt_count,
                "ref_gatc_motif_count_overlapping": ref_overlap, "alt_gatc_motif_count_overlapping": alt_overlap,
                "delta_gatc_motif_count_overlapping": alt_overlap - ref_overlap,
                "zero_net_motif_change_overlapping": ref_overlap == alt_overlap,
                "unit": "log2_activity", "source_species": "arabidopsis", "host_species": "arabidopsis",
                "host_accession": "Col-0", "source_position": source["Origin relative position"],
                "assay_insertion_position": "DOWN", "plasmid_mix": 2, "s4_excel_row": excel_row,
                "replicate_values_available": False, "functional_stress_mask": False,
                "split": split, "split_group_id": group, "original_gatc_split": split,
                "original_gatc_split_group_id": group, "original_gatc_parent_overlap": parent in gatc["parents"],
                "evaluation_role": "reserved_challenge", "challenge_training_allowed": False,
                "edit_class": kind, "edit_start_1based": start, "edit_end_1based": end,
                "gatc_ref_sequence_overlap_splits": sorted(gatc["sequences"].get(ref, ())),
                "gatc_alt_sequence_overlap_splits": sorted(gatc["sequences"].get(alt, ())),
                "gatc_pair_overlap_splits": sorted(gatc["pairs"].get((ref, alt), ())),
            })
    finally:
        book.close()
    if not rows:
        raise ValueError("No complete positional-saturation pairs")
    return sorted(rows, key=lambda row: row["variant_id"]), {
        "counts": dict(sorted(counts.items())), "missing_patterns": dict(sorted(missing_patterns.items())),
        "parents": [parent_audit[key] for key in sorted(parent_audit)],
        "modification_inventory": dict(sorted(modifications.items())),
    }


def prepare_challenge(workbook, gatc_records, output, report, gatc_metadata=None):
    workbook, gatc_records, output, report = map(Path, (workbook, gatc_records, output, report))
    gatc_metadata = Path(gatc_metadata) if gatc_metadata else gatc_records.with_name("metadata.json")
    base.validate_destinations(output, report)
    inputs = {"workbook": workbook, "gatc_records": gatc_records, "gatc_metadata": gatc_metadata}
    hashes = {key: base.file_sha256(path) for key, path in inputs.items()}
    gatc = load_gatc(gatc_records, gatc_metadata, hashes["workbook"])
    records, audit = read_challenge(workbook, gatc)
    metadata = {
        "schema_version": 1, "task": "matched_reporter_sequence_edit_delta",
        "status": "prepared_reserved_not_evaluated", "claim": CLAIM,
        "evaluation_completed": False, "inference_performed": False, "training_performed": False,
        "source": dict(gatc["metadata"]["source"]),
        "inputs": {key: {"filename": path.name, "sha256": hashes[key]} for key, path in inputs.items()},
        "method": {
            "script": Path(__file__).name, "script_sha256": base.file_sha256(Path(__file__)),
            "helper": Path(base.__file__).name, "helper_sha256": base.file_sha256(Path(base.__file__)),
            "selection": "All S4 mutateNC_ or delete_ rows with four finite matched S4 activities",
            "parent_join": "Exact S4 OP1 -> S3 OP1; S3 supplies reference DNA and source gene only",
            "s3_fields_read": list(base.S3_FIELDS), "s3_activities_used": False,
            "targets": {"delta_35S": "S4.modified_35S - S4.unmodified_35S",
                        "delta_pTRP1": "S4.modified_pTRP1 - S4.unmodified_pTRP1"},
            "unit": "log2_activity", "mutation_regex": MUTATION.pattern, "deletion_regex": DELETION.pattern,
            "modification_sequence_validation": "All candidates must exactly reproduce edited DNA from reference",
            "coordinate_convention": "1-based inclusive; block deletions are 10 bases with odd start",
            "motif_regex": base.MOTIF.pattern, "motif_counting": "nonoverlapping; identical to original GATC preparation",
            "overlapping_motif_regex": OVERLAPPING_MOTIF.pattern,
            "overlapping_motif_counting": "Lookahead matches in explicit *_overlapping fields; matches transfer motif baseline and prior saturation audit",
            "zero_net_motif_changes_retained": True, "reporter_effect_sign_filter": False,
            "reporter_effect_magnitude_filter": False, "motif_direction_filter": False,
            "sequence_overlap_filter": False, "sequence_truncation": False,
        },
        "split_policy": {
            "new_split_assignment": False, "random_split_performed": False,
            "split_fields": "Original GATC source-gene split/group copied verbatim; absent/null when not present",
            "warning": "train/val/test denote prior GATC gene exposure only; every row is reserved challenge data",
            "challenge_labels_for_training_or_selection": False,
        },
        "frozen_training_protocol": {
            "source": "User-declared freeze before challenge inference", "epochs_max": 15,
            "early_stopping_patience": 4, "seed": 42,
            "selection": "Original GATC source-gene-balanced validation MSE only",
            "challenge_informed_tuning_allowed": False,
        },
        "evaluation_scope": {
            "description": CLAIM, "unseen_primitive_edit_class": False,
            "independent_external_test": False, "held_out_species_test": False, "family_held_out_test": False,
            "stage_A_unlabeled_pretraining_may_see_source_genes": True, "functional_stress_labels": False,
            "limitations": [
                "Original GATC training already includes single-base substitutions and deletions",
                "Reference sequences and matched S4 controls are shared with GATC; control noise is correlated",
                "Score every complete row and report original overlap strata and edit classes without reselecting rows",
                "Variants are not independent replicates; use source-gene-balanced summaries",
                "A one-gene stratum cannot support a gene-population bootstrap confidence interval",
                "Zero net motif change is not proof of zero biological effect",
                "Published aggregate labels only; no invented replicate uncertainty or stress-tolerance claims",
            ],
        },
        "selection_counts": audit["counts"], "missing_patterns": audit["missing_patterns"],
        "parent_audit": audit["parents"], "modification_inventory": audit["modification_inventory"],
        "totals": summarize(records),
        "original_gatc_strata": {split: summarize([row for row in records if row["original_gatc_split"] == split])
                                 for split in STRATA},
        "edit_classes": {kind: summarize([row for row in records if row["edit_class"] == kind]) for kind in EDIT_CLASSES},
    }
    metadata["matches_verified_workbook_cohort"] = (
        len(records) == 11632 and len(audit["parents"]) == 20 and metadata["totals"]["source_genes"] == 18
        and metadata["totals"]["zero_net_motif_changes"] == 10971
        and metadata["totals"]["zero_net_motif_changes_overlapping"] == 10953
        and [metadata["original_gatc_strata"][key]["records"] for key in STRATA] == [8994, 1980, 658, 0]
        and [metadata["edit_classes"][key]["records"] for key in EDIT_CLASSES] == [8408, 1992, 1232]
    )
    for key, path in inputs.items():
        if base.file_sha256(path) != hashes[key]:
            raise ValueError(f"Input changed during preparation: {key}")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "records.jsonl").open("x", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with (output / "records.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
    metadata["outputs"] = {name: {"sha256": base.file_sha256(output / name), "bytes": (output / name).stat().st_size}
                           for name in base.OUTPUT_FILES[:2]}
    text = json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with (output / "metadata.json").open("x", encoding="utf-8") as handle:
        handle.write(text)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--gatc-records", type=Path, required=True)
    parser.add_argument("--gatc-metadata", type=Path, help="Default: metadata.json beside GATC records")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    metadata = prepare_challenge(args.workbook, args.gatc_records, args.output, args.report, args.gatc_metadata)
    print(json.dumps({key: metadata[key] for key in ("status", "totals", "original_gatc_strata",
                                                     "matches_verified_workbook_cohort")}, indent=2))


if __name__ == "__main__":
    main()
