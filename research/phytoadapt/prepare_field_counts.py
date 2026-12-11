"""Extract four reviewed EPICON files and audit counts; never admit training data.

Run full archives on an authorized CPU node. CSVs remain byte-identical to the
archive; no author code, labels, reference mapping, filtering, or rounding runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = "epicon-3-year-transcriptome-v1.0/"
COUNT_FILES = ("counts_raw_btx642.csv", "counts_raw_rtx430.csv")
ALLOWLIST = {ROOT + "data/" + name: name for name in (*COUNT_FILES, "tableS4_metadata.csv")}
ALLOWLIST[ROOT + "README.md"] = "README.md"
METADATA_FIELDS = (
    "Barcode", "Genotype", "Condition", "Tissue", "Year", "Time.Point",
    "Library", "Plot", "n_years", "Period", "Drought_Status",
)
MAX_MEMBER_BYTES = 128 * 1024 * 1024
MAX_EXTRACTED_BYTES = 256 * 1024 * 1024
MAX_FEATURES = 500_000
MAX_SAMPLES = 4096
MAX_COUNT = 2**63 - 1
CHUNK = 1024 * 1024


class AuditError(ValueError):
    pass


class HashingReader:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        chunk = self.handle.read(size)
        self.digest.update(chunk)
        self.bytes_read += len(chunk)
        return chunk


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identifier(value: str, field: str) -> str:
    if not value or value != value.strip() or len(value) > 256 or any(ord(c) < 32 for c in value):
        raise AuditError(f"Invalid exact {field}; identifiers are never normalized")
    return value


def reviewed_members(inventory: dict, archive: Path) -> dict:
    if inventory.get("archive") != archive.name or inventory.get("compressed_bytes") != archive.stat().st_size:
        raise AuditError("Archive name/size differs from reviewed inventory")
    selected = {}
    for member in inventory.get("members", []):
        name = member.get("name")
        if name not in ALLOWLIST:
            continue
        size = member.get("bytes")
        if (name in selected or member.get("regular_file") is not True
                or member.get("unsafe_for_unreviewed_extraction") is not False
                or type(size) is not int or not 0 < size <= MAX_MEMBER_BYTES):
            raise AuditError("Duplicate, unsafe, or oversized allowlisted inventory member")
        if ALLOWLIST[name] in COUNT_FILES:
            columns = member.get("header_columns")
            if type(columns) is not int or not 1 < columns <= MAX_SAMPLES + 1:
                raise AuditError("Invalid reviewed count column count")
        selected[name] = member
    if set(selected) != set(ALLOWLIST):
        raise AuditError("Reviewed inventory does not contain all four allowed files")
    if sum(r["bytes"] for r in selected.values()) > MAX_EXTRACTED_BYTES:
        raise AuditError("Selected files exceed extraction byte limit")
    return selected


def extract_reviewed(archive: Path, output: Path, selected: dict, expected_sha256: str) -> dict:
    extracted, seen, ignored = [], set(), 0
    with archive.open("rb") as raw:
        hashed = HashingReader(raw)
        with gzip.GzipFile(fileobj=hashed, mode="rb") as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as members:
                for index, member in enumerate(members):
                    if index >= 10_000:
                        raise AuditError("Archive member-count bound exceeded")
                    if member.name not in ALLOWLIST:
                        ignored += 1
                        continue
                    if member.name in seen:
                        raise AuditError("Duplicate allowlisted archive member")
                    seen.add(member.name)
                    if (member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                            or member.issparse() or member.linkname
                            or member.size != selected[member.name]["bytes"]):
                        raise AuditError("Allowlisted member is not the reviewed regular file")
                    destination = output / ALLOWLIST[member.name]
                    digest, copied = hashlib.sha256(), 0
                    source = members.extractfile(member)
                    if source is None:
                        raise AuditError("Missing allowlisted member payload")
                    with source, destination.open("xb") as target:
                        while chunk := source.read(CHUNK):
                            copied += len(chunk)
                            if copied > member.size:
                                raise AuditError("Member payload exceeds declared size")
                            digest.update(chunk)
                            target.write(chunk)
                    if copied != member.size:
                        raise AuditError("Truncated allowlisted member payload")
                    extracted.append({"member": member.name, "file": destination.name,
                                      "bytes": copied, "sha256": digest.hexdigest()})
            # Consume through gzip EOF, including its CRC/trailer, after tar EOF.
            while compressed.read(CHUNK):
                pass
        while hashed.read(CHUNK):
            pass
        actual_sha256 = hashed.digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise AuditError("Archive SHA256 mismatch; extracted files remain quarantined")
    if seen != set(ALLOWLIST):
        raise AuditError("Archive lacks one or more exact allowlisted members")
    return {"files": extracted, "archive_sha256": actual_sha256,
            "compressed_bytes_read": hashed.bytes_read, "ignored_members": ignored,
            "gzip_eof_and_crc_verified": True, "author_code_executed": False}


def read_metadata(path: Path) -> dict:
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if next(reader, None) != list(METADATA_FIELDS):
            raise AuditError("Metadata must have the exact 11 reviewed fields in order")
        for row in reader:
            if len(row) != len(METADATA_FIELDS):
                raise AuditError("Metadata row width differs from header")
            item = dict(zip(METADATA_FIELDS, row))
            barcode = identifier(item["Barcode"], "metadata Barcode")
            if barcode in result:
                raise AuditError("Duplicate metadata Barcode, even if rows are identical")
            if len(result) >= MAX_SAMPLES:
                raise AuditError("Metadata sample-count bound exceeded")
            result[barcode] = item
    if not result:
        raise AuditError("Empty metadata table")
    return result


def parse_count(token: str) -> tuple[int | None, str]:
    """Use exact decimal arithmetic for non-integer spellings, never binary float."""
    if not token or token != token.strip() or len(token) > 128:
        return None, "invalid_numeric_format"
    if token.isascii() and token.isdecimal():
        number = int(token)
        return (number, "integer_spelling") if number <= MAX_COUNT else (None, "outside_int64_range")
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None, "invalid_numeric_format"
    if not value.is_finite():
        return None, "nonfinite"
    if any(c not in "0123456789.+-eE" for c in token):
        return None, "invalid_numeric_format"
    if value < 0:
        return None, "negative"
    if value != value.to_integral_value():
        return None, "fractional"
    if value > MAX_COUNT:
        return None, "outside_int64_range"
    return int(value), "integer_value_decimal_or_signed_spelling"


def audit_count_csv(path: Path, expected_columns: int) -> tuple[dict, set]:
    genes, examples, invalid_examples = set(), [], []
    categories, rows, zero_values, large_values, maximum = Counter(), 0, 0, 0, None
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, None)
        if (not header or header[0] != "GeneID" or len(header) != expected_columns
                or not 1 < len(header) <= MAX_SAMPLES + 1):
            raise AuditError(f"{path.name}: wrong count header or reviewed column count")
        samples = [identifier(value, "count Barcode") for value in header[1:]]
        if len(samples) != len(set(samples)) or "GeneID" in samples:
            raise AuditError(f"{path.name}: duplicate/ambiguous count sample columns")
        totals, invalid = [0] * len(samples), [0] * len(samples)
        for row in reader:
            if len(row) != len(header):
                raise AuditError(f"{path.name}: row {reader.line_num} width differs from header")
            gene = identifier(row[0], "GeneID")
            if gene in genes:
                raise AuditError(f"{path.name}: duplicate GeneID")
            if rows >= MAX_FEATURES:
                raise AuditError("Gene-count bound exceeded; no truncated dataset accepted")
            genes.add(gene)
            if len(examples) < 10:
                examples.append(gene)
            rows += 1
            for i, token in enumerate(row[1:]):
                value, category = parse_count(token)
                categories[category] += 1
                if value is None:
                    invalid[i] += 1
                    if len(invalid_examples) < 12:
                        invalid_examples.append({"GeneID": gene, "Barcode": samples[i],
                                                 "token_preview": token[:80], "reason": category})
                    continue
                totals[i] += value
                zero_values += value == 0
                large_values += value > 2**53
                maximum = value if maximum is None else max(maximum, value)
    if not rows:
        raise AuditError(f"{path.name}: no gene rows")
    invalid_count = sum(invalid)
    return {
        "file": path.name, "gene_rows": rows, "sample_columns": len(samples),
        "gene_id_examples": examples, "unique_gene_ids": True, "unique_sample_columns": True,
        "values_checked": rows * len(samples), "numeric_categories": dict(sorted(categories.items())),
        "invalid_values": invalid_count, "finite_nonnegative_integer_check_passed": invalid_count == 0,
        "zero_values": zero_values, "maximum_valid_integer": maximum,
        "integer_values_above_float64_exact_range": large_values,
        "fractional_or_invalid_values_rounded": False, "invalid_examples": invalid_examples,
        "samples": [{"Barcode": sample, "invalid_values": invalid[i],
                     "library_total": totals[i] if invalid[i] == 0 else None,
                     "zero_library": totals[i] == 0 if invalid[i] == 0 else None}
                    for i, sample in enumerate(samples)],
    }, genes


def group_counts(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    counts = Counter(tuple(row[field] for field in fields) for row in rows)
    return [dict(zip(fields, key), samples=count) for key, count in sorted(counts.items())]


def metadata_summary(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "field_value_counts": {field: dict(sorted(Counter(row[field] for row in rows).items()))
                               for field in METADATA_FIELDS if field not in {"Barcode", "Library", "Plot"}},
        "missing_like_values": {
            field: sum(row[field] in {"", "NA", "NaN", "N/A"} for row in rows)
            for field in METADATA_FIELDS
        },
        "unique_libraries": len({row["Library"] for row in rows}),
        "unique_plots": len({row["Plot"] for row in rows}),
        "genotype_tissue_year_condition_counts": group_counts(rows, ("Genotype", "Tissue", "Year", "Condition")),
        "library_context_counts": group_counts(rows, ("Genotype", "Tissue", "Year", "Time.Point", "Library", "Condition")),
        "plot_context_counts": group_counts(rows, ("Genotype", "Tissue", "Year", "Plot", "Condition")),
    }


def join_and_summarize(counts: list[dict], metadata: dict, control_condition: str, paper_samples: int | None) -> dict:
    owners = defaultdict(list)
    per_matrix = []
    for matrix in counts:
        barcodes = {sample["Barcode"] for sample in matrix["samples"]}
        for barcode in barcodes:
            owners[barcode].append(matrix["file"])
        matched = sorted(barcodes & metadata.keys())
        per_matrix.append({"file": matrix["file"], "exact_matches": len(matched),
                           "count_barcodes_without_metadata": sorted(barcodes - metadata.keys()),
                           "observed_metadata_genotype_counts": dict(sorted(Counter(metadata[b]["Genotype"] for b in matched).items()))})
    raw, annotated = set(owners), set(metadata)
    matched = sorted(raw & annotated)
    rows = [metadata[barcode] for barcode in matched]
    context_fields = ("Genotype", "Tissue", "Year", "Time.Point", "Period")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in context_fields)].append(row)
    contexts = []
    for key, members in sorted(groups.items()):
        conditions = Counter(row["Condition"] for row in members)
        contexts.append(dict(zip(context_fields, key),
                             condition_counts=dict(sorted(conditions.items())),
                             exact_control_samples=conditions[control_condition],
                             other_condition_samples=len(members) - conditions[control_condition],
                             libraries=sorted({row["Library"] for row in members}),
                             plots=sorted({row["Plot"] for row in members})))
    duplicates = [{"Barcode": barcode, "files": sorted(files)} for barcode, files in sorted(owners.items()) if len(files) > 1]
    return {
        "join_policy": "unchanged case-sensitive count header == metadata Barcode; no fallback to Library",
        "raw_sample_columns": sum(matrix["sample_columns"] for matrix in counts),
        "unique_raw_barcodes": len(raw), "metadata_rows": len(metadata),
        "exact_intersection_samples": len(matched),
        "count_barcodes_without_metadata": sorted(raw - annotated),
        "metadata_barcodes_without_counts": sorted(annotated - raw),
        "duplicate_count_barcodes_across_files": duplicates, "per_matrix": per_matrix,
        "paper_comparison": {
            "reported_samples": paper_samples, "source": "caller_supplied_not_independently_verified",
            "raw_unique_minus_reported": len(raw) - paper_samples if paper_samples is not None else None,
            "intersection_minus_reported": len(matched) - paper_samples if paper_samples is not None else None,
            "numerical_match_proves_author_QC_membership": False,
        },
        "metadata_all": metadata_summary(list(metadata.values())),
        "metadata_exact_intersection": metadata_summary(rows),
        "control_context_audit": {
            "requested_exact_condition": control_condition,
            "label_present_in_metadata": any(row["Condition"] == control_condition for row in metadata.values()),
            "exact_control_samples_in_intersection": sum(row["Condition"] == control_condition for row in rows),
            "context_fields": list(context_fields), "contexts": contexts,
            "contexts_without_controls": sum(context["exact_control_samples"] == 0 for context in contexts),
            "explicit_batch_field_available": False,
            "library_or_plot_assumed_to_be_batch": False, "control_pairings_created": 0,
            "interpretation": "Descriptive context counts only; biological replicate structure and matched control batches are unverified",
        },
    }


def prepare(archive: Path, inventory_path: Path, expected_sha256: str, output: Path,
            report: Path, control_condition: str, paper_samples: int | None = None, workers: int = 1) -> dict:
    if output.exists() or output.is_symlink() or report.exists() or report.is_symlink():
        raise FileExistsError("Output directory and report must both be new")
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise AuditError("Expected SHA256 must be 64 lowercase hex characters")
    if workers not in (1, 2) or (paper_samples is not None and paper_samples < 1):
        raise AuditError("Use one or two workers and a positive reported sample count")
    identifier(control_condition, "control condition")
    inventory_hash = file_sha256(inventory_path)
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    selected = reviewed_members(inventory, archive)
    result = {
        "schema_version": 1, "status": "field_counts_audit_incomplete_not_admitted",
        "inputs": {"archive": archive.name, "archive_expected_sha256": expected_sha256,
                   "inventory": inventory_path.name, "inventory_sha256": inventory_hash},
        "scope": {"training_admitted": False, "expression_training_performed": False,
                  "functional_labels_created": 0, "author_code_executed": False,
                  "reference_mapping_performed": False, "genotype_reassignment": False,
                  "sample_filtering_applied": False, "normalization_applied": False,
                  "gene_id_normalization": False, "biological_replicates_inferred": False,
                  "output_role": "quarantined byte-identical raw files and descriptive audit only"},
        "limits": {"count_workers": workers, "matrix_in_memory": False,
                   "max_member_bytes": MAX_MEMBER_BYTES, "max_extracted_bytes": MAX_EXTRACTED_BYTES,
                   "max_gene_rows": MAX_FEATURES, "max_sample_columns": MAX_SAMPLES,
                   "max_valid_count_value": MAX_COUNT, "on_limit": "fail_without_truncation"},
        "errors": [],
    }
    output.mkdir(parents=True, mode=0o700)
    stage = "archive_extraction"
    try:
        result["extraction"] = extract_reviewed(archive, output, selected, expected_sha256)
        stage = "metadata_validation"
        metadata = read_metadata(output / "tableS4_metadata.csv")
        stage = "streaming_count_validation"
        arguments = [(output / name, selected[ROOT + "data/" + name]["header_columns"]) for name in COUNT_FILES]
        if workers == 1:
            audited = [audit_count_csv(*args) for args in arguments]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(audit_count_csv, *args) for args in arguments]
                audited = [future.result() for future in futures]
        counts, gene_sets = [item[0] for item in audited], [item[1] for item in audited]
        result["counts"] = counts
        shared = gene_sets[0] & gene_sets[1]
        result["gene_identifiers"] = {
            "exact_cross_matrix_string_overlap": len(shared), "overlap_examples": sorted(shared)[:10],
            "interpretation": "String identity only; no assumed common reference, orthology, or genotype mapping",
        }
        stage = "exact_metadata_join"
        result["sample_audit"] = join_and_summarize(counts, metadata, control_condition, paper_samples)
        valid = all(row["finite_nonnegative_integer_check_passed"] for row in counts)
        unique = not result["sample_audit"]["duplicate_count_barcodes_across_files"]
        result["status"] = "field_counts_audited_not_admitted" if valid and unique else "field_counts_blocked_not_admitted"
        if not valid:
            result["errors"].append({"stage": "streaming_count_validation", "reason": "Count values failed finite nonnegative integer/range check; nothing rounded"})
        if not unique:
            result["errors"].append({"stage": stage, "reason": "Duplicate count barcodes across files; no reassignment or merging"})
        stage = "input_stability"
        if file_sha256(inventory_path) != inventory_hash:
            raise AuditError("Inventory changed during audit")
        for row in result["extraction"]["files"]:
            if file_sha256(output / row["file"]) != row["sha256"]:
                raise AuditError("Extracted input changed during audit")
    except (AuditError, OSError, EOFError, tarfile.TarError, csv.Error, UnicodeError, KeyError) as error:
        reason = (error.strerror or str(error)) if isinstance(error, OSError) else str(error)
        for path in (archive, inventory_path, output, report):
            reason = (reason or type(error).__name__).replace(str(path), path.name)
        result["status"] = "field_counts_blocked_not_admitted"
        result["errors"].append({"stage": stage, "type": type(error).__name__, "reason": reason})
    result["output_files_present"] = sorted(path.name for path in output.iterdir() if path.is_file())
    report.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with report.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--control-condition", required=True, help="Exact metadata Condition value; no aliases inferred")
    parser.add_argument("--paper-samples", type=int)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        result = prepare(args.archive, args.inventory, args.archive_sha256, args.output,
                         args.report, args.control_condition, args.paper_samples, args.workers)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Field audit preflight failed: {error}\n")
    print(json.dumps({"status": result["status"], "report": args.report.name,
                      "exact_intersection_samples": result.get("sample_audit", {}).get("exact_intersection_samples")}, sort_keys=True))
    if result["status"] != "field_counts_audited_not_admitted":
        parser.exit(2)


if __name__ == "__main__":
    main()
