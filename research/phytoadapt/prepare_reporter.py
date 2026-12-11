"""Prepare Voichek 2024 MIX2 reporter deltas without importing model code.

Keep GATC-design edits with both matched S4 responses, including zero-net motif
changes and either effect direction. S3 supplies sequence/gene provenance only.
Splits hold out connected source-gene groups' reporter labels within this study;
Stage A unlabeled pretraining may already have seen those genes. This is neither
an independent external/species test nor functional stress supervision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


S3 = "S3 - MPRA results mix 1"
S4 = "S4 - MPRA results mix 2"
S3_FIELDS = ("Sequence index OP1", "Sequence", "Origin", "Origin relative position")
S4_FIELDS = (
    "modification", "Sequence index OP2", "Sequence", "Sequence index OP1",
    "unmodified_35S", "unmodified_pTRP1", "modified_35S", "modified_pTRP1",
)
MOTIF = re.compile(r"[CT][ACG]GATC[CGT][AG]")
DESIGN = re.compile(r"^(?:add_|eliminateGATC_(?:c2a|empty|shuffle)_)")
SEED = 42
SPLITS = ("train", "val", "test")
OUTPUT_FILES = ("records.jsonl", "records.csv", "metadata.json")
DOI = "10.1038/s41588-024-01907-3"
ARTICLE_URL = "https://www.nature.com/articles/s41588-024-01907-3"
SOURCE_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-024-01907-3/"
    "MediaObjects/41588_2024_1907_MOESM4_ESM.xlsx"
)
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identifier(value, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid {field}: {value!r}")
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        return int(value)
    raise ValueError(f"Expected exact positive integer {field}: {value!r}")


def activity(value) -> float | None:
    if value is None or (isinstance(value, str) and value.strip().upper() in {
        "", "NA", "N/A", "NAN", "NULL", "NONE",
    }):
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean reporter activity")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid reporter activity: {value!r}") from exc
    return result if math.isfinite(result) else None


def dna(value, field: str) -> str:
    if not isinstance(value, str) or not value or set(value.upper()) - set("ACGT"):
        raise ValueError(f"{field} must be a complete nonempty ACGT sequence")
    return value.upper()


def sheet_rows(sheet, fields):
    rows = sheet.iter_rows(values_only=True)
    header = next(rows, ())
    if any(header.count(field) != 1 for field in fields):
        raise ValueError(f"Missing or duplicated required headers in {sheet.title}")
    indices = [header.index(field) for field in fields]
    for excel_row, values in enumerate(rows, 2):
        if any(value is not None for value in values):
            yield excel_row, dict(zip(fields, (values[i] for i in indices)))


def read_records(workbook: Path) -> tuple[list[dict], dict]:
    import openpyxl

    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    parents, records, seen_variants = {}, [], set()
    counts = Counter()
    reference_labels = {}
    try:
        for _, row in sheet_rows(book[S3], S3_FIELDS):
            parent = identifier(row["Sequence index OP1"], "OP1")
            if parent in parents:
                raise ValueError(f"Duplicate OP1 parent: {parent}")
            parents[parent] = row
        counts["s3_parent_rows"] = len(parents)
        for excel_row, row in sheet_rows(book[S4], S4_FIELDS):
            counts["s4_rows"] += 1
            modification = row["modification"]
            if not isinstance(modification, str) or not DESIGN.match(modification):
                counts["outside_gatc_design"] += 1
                continue
            counts["gatc_design_rows"] += 1
            variant = identifier(row["Sequence index OP2"], "OP2")
            if variant in seen_variants:
                raise ValueError(f"Duplicate OP2 variant: {variant}")
            seen_variants.add(variant)
            parent = identifier(row["Sequence index OP1"], "OP1")
            if parent not in parents:
                raise ValueError(f"Unmatched OP1 parent: {parent}")
            source = parents[parent]
            gene = source["Origin"]
            if not isinstance(gene, str) or not re.fullmatch(r"AT[1-5CM]G[0-9]{5}", gene):
                raise ValueError(f"Expected exact Arabidopsis source gene: {gene!r}")
            ref = dna(source["Sequence"], "reference")
            alt = dna(row["Sequence"], "edited")
            u35, utrp, m35, mtrp = [activity(row[field]) for field in S4_FIELDS[4:]]
            missing = [field for field, value in zip(S4_FIELDS[4:], (u35, utrp, m35, mtrp))
                       if value is None]
            if missing:
                counts["incomplete_two_backbone_rows"] += 1
                counts.update("missing_" + field for field in missing)
                continue
            previous = reference_labels.setdefault(parent, (u35, utrp))
            if previous != (u35, utrp):
                raise ValueError(f"Inconsistent matched S4 parent activities: {parent}")
            delta_35s, delta_ptrp1 = m35 - u35, mtrp - utrp
            if not math.isfinite(delta_35s) or not math.isfinite(delta_ptrp1):
                raise ValueError(f"Nonfinite matched reporter delta: {variant}")
            ref_count, alt_count = len(MOTIF.findall(ref)), len(MOTIF.findall(alt))
            records.append({
                "record_id": f"voichek2024|OP2|{variant}",
                "ref_sequence": ref, "alt_sequence": alt,
                "parent_id": parent, "variant_id": variant,
                "source_gene": gene, "modification": modification,
                "delta_35S": delta_35s, "delta_pTRP1": delta_ptrp1,
                "ref_activity_35S": u35, "alt_activity_35S": m35,
                "ref_activity_pTRP1": utrp, "alt_activity_pTRP1": mtrp,
                "ref_gatc_motif_count": ref_count, "alt_gatc_motif_count": alt_count,
                "delta_gatc_motif_count": alt_count - ref_count,
                "zero_net_motif_change": ref_count == alt_count,
                "unit": "log2_activity", "source_species": "arabidopsis",
                "host_species": "arabidopsis", "host_accession": "Col-0",
                "source_position": source["Origin relative position"],
                "assay_insertion_position": "DOWN", "plasmid_mix": 2,
                "s4_excel_row": excel_row, "replicate_values_available": False,
                "functional_stress_mask": False,
            })
    finally:
        book.close()
    if not records:
        raise ValueError("No complete GATC-design reporter records")
    records.sort(key=lambda row: row["variant_id"])
    return records, dict(sorted(counts.items()))


def grouping_keys(row):
    return {
        ("gene", row["source_gene"]), ("parent", str(row["parent_id"])),
        ("sequence", sha256(row["ref_sequence"])),
        ("sequence", sha256(row["alt_sequence"])),
    }


def assign_splits(records: list[dict]) -> tuple[list[dict], dict]:
    roots, sizes = list(range(len(records))), [1] * len(records)

    def find(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    seen = {}
    for index, row in enumerate(records):
        for key in grouping_keys(row):
            if key not in seen:
                seen[key] = index
                continue
            left, right = find(index), find(seen[key])
            if left != right:
                if sizes[left] < sizes[right]:
                    left, right = right, left
                roots[right] = left
                sizes[left] += sizes[right]
    components = defaultdict(list)
    for index in range(len(records)):
        components[find(index)].append(index)
    result = [dict(row) for row in records]
    for indices in components.values():
        keys = sorted({key for index in indices for key in grouping_keys(records[index])})
        group = sha256(json.dumps(keys, separators=(",", ":")))
        bucket = int(sha256(f"{SEED}|{group}")[:16], 16)
        split = "train" if bucket * 100 < 70 * 2**64 else (
            "val" if bucket * 100 < 85 * 2**64 else "test"
        )
        for index in indices:
            result[index].update(split=split, split_group_id=group)
    assignments = defaultdict(set)
    for row in result:
        for key in grouping_keys(row):
            assignments[key].add(row["split"])
    overlaps = {kind: sum(key[0] == kind and len(values) > 1
                          for key, values in assignments.items())
                for kind in ("gene", "parent", "sequence")}
    if any(overlaps.values()):
        raise ValueError("Connected-group split leakage")
    return result, {
        "seed": SEED, "target_fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "grouping": ["source_gene", "parent_id", "identical_sequence_across_ref_and_alt_roles"],
        "group_id": "sha256(compact JSON of sorted unique [kind,value] grouping tokens)",
        "assignment": "first 64 bits of sha256('42|' + group_id); [0,.70), [.70,.85), [.85,1)",
        "fractions_are_expected_not_exact": True,
        "components": len(components),
        "largest_component_records": max(map(len, components.values())),
        "cross_split_overlap_counts": overlaps,
    }


def summarize(records: list[dict]) -> dict:
    return {
        "records": len(records), "reporter_delta_labels": 2 * len(records),
        "parents": len({row["parent_id"] for row in records}),
        "source_genes": len({row["source_gene"] for row in records}),
        "components": len({row["split_group_id"] for row in records}),
        "zero_net_motif_controls": sum(row["zero_net_motif_change"] for row in records),
        "source_species": dict(Counter(row["source_species"] for row in records)),
        "host_species": dict(Counter(row["host_species"] for row in records)),
        "functional_stress_labels": 0,
    }


def validate_destinations(output: Path, report: Path):
    for path in (output, report):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing existing destination: {path}")
    output, report = output.resolve(), report.resolve()
    if output == report or report in output.parents:
        raise ValueError("Report must be a file distinct from the output directory")
    for name in OUTPUT_FILES:
        reserved = output / name
        if report == reserved or reserved in report.parents:
            raise ValueError("Report collides with a reserved output file")


def prepare_reporter(workbook: Path, output: Path, report: Path) -> dict:
    workbook, output, report = map(Path, (workbook, output, report))
    validate_destinations(output, report)
    source_hash = file_sha256(workbook)
    records, selection = read_records(workbook)
    records, split_policy = assign_splits(records)
    if file_sha256(workbook) != source_hash:
        raise ValueError("Workbook changed during preparation")
    metadata = {
        "schema_version": 1, "task": "matched_reporter_sequence_edit_delta",
        "source": {
            "doi": DOI, "title": "Widespread position-dependent transcriptional regulatory sequences in plants",
            "article_url": ARTICLE_URL, "workbook_url": SOURCE_URL,
            "workbook_filename": workbook.name, "workbook_sha256": source_hash,
            "workbook_bytes": workbook.stat().st_size,
            "license": "CC-BY-4.0", "license_url": LICENSE_URL,
            "license_scope": "Publisher article and supplementary material; not inferred for raw SRA data",
            "bioproject": "PRJNA1009032", "source_species": "Arabidopsis thaliana",
            "host_species": "Arabidopsis thaliana", "host_accession": "Col-0",
            "non_maize_non_soybean_targets_only": True,
        },
        "method": {
            "script": "research/phytoadapt/prepare_reporter.py",
            "script_sha256": file_sha256(Path(__file__)),
            "selection": "S4 add_ or eliminateGATC_{c2a,empty,shuffle}_; four finite matched activities",
            "parent_join": "S4.Sequence index OP1 == S3.Sequence index OP1 (exact ID, not row number)",
            "s3_fields_read": list(S3_FIELDS), "s3_activities_used": False,
            "targets": {"delta_35S": "S4.modified_35S - S4.unmodified_35S",
                        "delta_pTRP1": "S4.modified_pTRP1 - S4.unmodified_pTRP1"},
            "unit": "log2_activity", "delta_interpretation": "log2 reporter activity ratio edited/reference",
            "motif_regex": MOTIF.pattern, "motif_counting": "nonoverlapping matches after uppercase conversion",
            "zero_net_motif_changes_retained": True, "motif_direction_filter": False,
            "reporter_effect_sign_filter": False, "sequence_truncation": False,
            "replicate_measurements_in_records": False, "experimental_repeats_design": 3,
            "replicate_aggregation": "Published aggregate values; no invented replicate values, counts per row or SEs",
            "mix2_biosamples_35S": ["SAMN37144164", "SAMN37144166", "SAMN37144168"],
            "mix2_biosamples_pTRP1": ["SAMN37144165", "SAMN37144167", "SAMN37144169"],
        },
        "evaluation_scope": {
            "description": "Same-study reporter-label-held-out source-gene connected groups",
            "independent_external_test": False, "held_out_species_test": False,
            "stage_A_unlabeled_pretraining_may_see_source_genes": True,
            "functional_stress_labels": False,
            "limitations": ["Not a stress intervention or whole-plant tolerance label",
                            "Exact-sequence/gene grouping is not a homology-held-out test",
                            "Report parent/gene-balanced metrics; variants are not independent replicates",
                            "Matched reference/edited activities are labels, not sequence-model input features"],
        },
        "selection_counts": selection, "split_policy": split_policy,
        "totals": summarize(records),
        "splits": {split: summarize([row for row in records if row["split"] == split])
                   for split in SPLITS},
    }
    metadata["matches_verified_workbook_cohort"] = (
        metadata["totals"]["records"] == 4787 and metadata["totals"]["zero_net_motif_controls"] == 12
        and metadata["totals"]["parents"] == 1013 and metadata["totals"]["source_genes"] == 910
    )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "records.jsonl").open("x", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with (output / "records.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata["outputs"] = {name: {"sha256": file_sha256(output / name),
                                  "bytes": (output / name).stat().st_size}
                           for name in OUTPUT_FILES[:2]}
    text = json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with (output / "metadata.json").open("x", encoding="utf-8") as handle:
        handle.write(text)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory; refuse overwrite")
    parser.add_argument("--report", required=True, type=Path, help="New JSON report; refuse overwrite")
    args = parser.parse_args()
    metadata = prepare_reporter(args.workbook, args.output, args.report)
    print(json.dumps({"totals": metadata["totals"], "splits": metadata["splits"],
                      "matches_verified_workbook_cohort": metadata["matches_verified_workbook_cohort"]},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
