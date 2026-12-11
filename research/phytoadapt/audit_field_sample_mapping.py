"""Audit the published Library <-> Barcode crosswalk; never rewrite counts.

Only four hash-pinned, small archive members are read as evidence. R code is
quoted, never evaluated. The 1476-sample comparison is a condition-scope audit,
not a recovered QC exclusion list or admission to expression training.
"""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


ROOT = "epicon-3-year-transcriptome-v1.0/"
ARCHIVE_SHA256 = "b2b3c07fb89449be728d46fa3352bdb48f1ffa9aeb4d2436a18a84a2cd9076e9"
TARGETS = ROOT + "_targets.R"
FUNCTIONS = ROOT + "src/target_functions.R"
META_ROOT = ROOT + "data/reportsV5/mRNASeq/RemapYear123/data/"
MEMBER_HASHES = {
    TARGETS: "c569034dd32ee7ade72e0b702a17a52cb0256a955f26a2b5ba26cd7deedab3d9",
    FUNCTIONS: "edf433c081e93dbb5e12dee98b193440e66d1c45a484d3427f5519ce3cfcb32d",
    META_ROOT + "leaf_meta.txt": "a58f6607bef0a432860de20010f6be32719f07c5fa6e4dbf69ef578667e3869e",
    META_ROOT + "root_meta.txt": "b411db3e4772f9593b8bd8ec74b95d994d9daac9117b583a462b3066c15997ec",
}
COUNT_FILES = ("counts_raw_btx642.csv", "counts_raw_rtx430.csv")
METADATA_FILE = "tableS4_metadata.csv"
METADATA_FIELDS = (
    "Barcode", "Genotype", "Condition", "Tissue", "Year", "Time.Point",
    "Library", "Plot", "n_years", "Period", "Drought_Status",
)
CONDITIONS = ("Preflowering", "Postflowering", "Control")
QC_FIELDS = ("badSamples", "questionableSamples", "Mislabeled", "isCorrectedBarcode")
AUTHOR_IDS = ("Barcode", "sampleName", "BarcodeJGI")
MAX_SMALL_BYTES = 1024 * 1024
MAX_SAMPLES = 4096


class AuditError(ValueError):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.bytes_read += len(data)
        if self.bytes_read > 2 * 1024**3:
            raise AuditError("Compressed archive exceeds 2 GiB bound")
        self.digest.update(data)
        return data


def read_evidence(archive, expected_sha256=ARCHIVE_SHA256, member_hashes=None):
    """Stream without extraction; reject ambiguous or substituted evidence."""
    if member_hashes is None:
        member_hashes = MEMBER_HASHES
    found = {}
    declared_bytes = 0
    selected_bytes = 0
    with Path(archive).open("rb") as stream:
        reader = HashReader(stream)
        with gzip.GzipFile(fileobj=reader, mode="rb") as uncompressed:
            with tarfile.open(fileobj=uncompressed, mode="r|") as tar:
                for ordinal, member in enumerate(tar, 1):
                    declared_bytes += member.size
                    if ordinal > 1024 or declared_bytes > 3 * 1024**3:
                        raise AuditError("Archive inventory exceeds audit bounds")
                    if member.name not in member_hashes:
                        continue
                    if member.name in found:
                        raise AuditError("Duplicate evidence member: " + member.name)
                    if not member.isfile() or member.issparse():
                        raise AuditError("Evidence must be a regular nonsparse file")
                    selected_bytes += member.size
                    if not 0 <= member.size <= MAX_SMALL_BYTES or selected_bytes > 2 * MAX_SMALL_BYTES:
                        raise AuditError("Selected evidence exceeds size bound")
                    with tar.extractfile(member) as source:
                        data = source.read(member.size + 1)
                    if len(data) != member.size or sha256(data) != member_hashes[member.name]:
                        raise AuditError("Evidence hash/size mismatch: " + member.name)
                    found[member.name] = data
            # Consume the gzip trailer too; tar EOF alone does not verify its CRC.
            trailing = 0
            for chunk in iter(lambda: uncompressed.read(MAX_SMALL_BYTES), b""):
                trailing += len(chunk)
                if trailing > 16 * MAX_SMALL_BYTES:
                    raise AuditError("Excessive data after tar EOF")
        if reader.digest.hexdigest() != expected_sha256:
            raise AuditError("Archive SHA256 mismatch")
    if set(found) != set(member_hashes):
        raise AuditError("Missing required author evidence")
    return found, {"archive_sha256": expected_sha256,
                   "compressed_bytes_read": reader.bytes_read,
                   "gzip_eof_and_crc_verified": True,
                   "selected_bytes": selected_bytes,
                   "archive_members_extracted": 0, "author_code_executed": False}


def read_table(data, delimiter, required_fields):
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""),
                        delimiter=delimiter, strict=True)
    header = next(reader, [])
    if not header or len(header) != len(set(header)) or not set(required_fields) <= set(header):
        raise AuditError("Missing or duplicate metadata columns")
    rows = []
    for values in reader:
        if len(values) != len(header):
            raise AuditError("Metadata row width mismatch")
        rows.append(dict(zip(header, values)))
        if len(rows) > MAX_SAMPLES:
            raise AuditError("Metadata exceeds sample bound")
    if not rows:
        raise AuditError("Empty metadata")
    return rows


def exact_id(value, context):
    if not value or value in {"NA", "N/A"} or value != value.strip():
        raise AuditError("Invalid exact identifier: " + context)
    return value


def unique_index(rows, field):
    index = {}
    for ordinal, row in enumerate(rows, 1):
        key = exact_id(row[field], field)
        if key in index:
            raise AuditError("Duplicate " + field + ": " + key)
        index[key] = (ordinal, row)
    return index


def read_header(path):
    with Path(path).open("rb") as stream:
        data = stream.readline(MAX_SMALL_BYTES + 1)
    if len(data) > MAX_SMALL_BYTES:
        raise AuditError("Count header exceeds size bound")
    rows = list(csv.reader(io.StringIO(data.decode("utf-8")), strict=True))
    if len(rows) != 1 or not 2 <= len(rows[0]) <= MAX_SAMPLES + 1 or rows[0][0] != "GeneID":
        raise AuditError("Invalid count header")
    headers = rows[0][1:]
    for header in headers:
        exact_id(header, Path(path).name)
    if len(headers) != len(set(headers)):
        raise AuditError("Duplicate raw count header")
    return headers, sha256(data)


def build_mapping(headers_by_file, metadata, author_tables):
    by_library = unique_index(metadata, "Library")
    by_barcode = unique_index(metadata, "Barcode")
    author_by_library = {}
    for member, rows in author_tables.items():
        for ordinal, row in enumerate(rows, 1):
            library = exact_id(row["libraryName"], "libraryName")
            if library in author_by_library:
                raise AuditError("Duplicate author libraryName: " + library)
            author_by_library[library] = (member, ordinal, row)
    raw = [item for headers in headers_by_file.values() for item in headers]
    for item in raw:
        exact_id(item, "raw header")
    if len(raw) != len(set(raw)):
        raise AuditError("Duplicate raw library across count columns")
    if set(raw) != set(by_library):
        raise AuditError("Exact Library set mismatch; raw_only=" +
                         repr(sorted(set(raw) - set(by_library))) + "; metadata_only=" +
                         repr(sorted(set(by_library) - set(raw))))
    if set(raw) != set(author_by_library):
        raise AuditError("Exact author libraryName set mismatch")
    mapping = []
    # These comparisons reproduce only the explicit author display-label table
    # (_targets.R:80-86); neither identifiers nor stored metadata are changed.
    author_genotypes = {"BT642": "BTx642", "RT430": "RTx430", "GenoDiff": "GenoDiff"}
    author_tissues = {"Roots": "Root", "Leaves": "Leaf"}
    for filename, headers in headers_by_file.items():
        for column, library in enumerate(headers, 2):
            metadata_ordinal, row = by_library[library]
            member, author_ordinal, author = author_by_library[library]
            if (author_genotypes.get(author["Genotype"]) != row["Genotype"] or
                    author_tissues.get(author["Sample.type"]) != row["Tissue"]):
                raise AuditError("Author genotype/tissue disagreement: " + library)
            for field in ("Condition", "Year", "Time.Point"):
                if author[field] != row[field]:
                    raise AuditError("Author " + field + " disagreement: " + library)
            for field in QC_FIELDS:
                if author[field] not in {"TRUE", "FALSE"}:
                    raise AuditError("Unknown author QC flag: " + field)
            if by_barcode[row["Barcode"]][1]["Library"] != library:
                raise AuditError("Nonreversible Library/Barcode mapping")
            mapping.append({
                "count_file": filename, "csv_column_1based": column,
                "raw_header": library, "Library": row["Library"], "Barcode": row["Barcode"],
                "metadata_record_1based": metadata_ordinal,
                "metadata": dict(row), "author_member": member,
                "author_record_1based": author_ordinal,
                "author_identifiers": {field: author[field] for field in AUTHOR_IDS},
                "author_qc_flags": {field: author[field] for field in QC_FIELDS},
                "author_condition_scope_member": row["Condition"] in CONDITIONS,
            })
    return mapping


def grouped(rows, fields):
    counts = Counter(tuple(row[field] for field in fields) for row in rows)
    return [dict(zip(fields, values), samples=count) for values, count in sorted(counts.items())]


def summarize(mapping, paper_samples):
    rows = [item["metadata"] for item in mapping]
    selected = [row for row in rows if row["Condition"] in CONDITIONS]
    outside = [item for item in mapping if not item["author_condition_scope_member"]]
    raw = {item["raw_header"] for item in mapping}
    barcodes = {row["Barcode"] for row in rows}
    per_matrix = []
    for filename in sorted({item["count_file"] for item in mapping}):
        subset = [item["metadata"] for item in mapping if item["count_file"] == filename]
        per_matrix.append({"file": filename, "samples": len(subset),
                           "genotype_counts": dict(Counter(r["Genotype"] for r in subset)),
                           "condition_scope_samples": sum(r["Condition"] in CONDITIONS for r in subset)})
    qc_counts = {field: dict(Counter(item["author_qc_flags"][field] for item in mapping))
                 for field in QC_FIELDS}
    mismatches = {}
    for field in AUTHOR_IDS:
        differences = [{"Library": item["Library"], "tableS4_Barcode": item["Barcode"],
                        "author_value": item["author_identifiers"][field]}
                       for item in mapping if item["author_identifiers"][field] != item["Barcode"]]
        mismatches[field] = {"count": len(differences), "examples": differences[:12]}
    return {
        "raw_samples": len(mapping), "metadata_rows": len(rows),
        "literal_Barcode_intersection": len(raw & barcodes),
        "exact_Library_intersection": len(mapping),
        "exact_author_libraryName_intersection": len(mapping),
        "raw_only_libraries": [], "metadata_only_libraries": [],
        "mapping_is_bijective_and_roundtrips": True,
        "join_policy": "case-sensitive raw header == Table S4 Library == author libraryName; use the published Barcode verbatim",
        "per_matrix": per_matrix,
        "condition_counts": dict(Counter(row["Condition"] for row in rows)),
        "groups": grouped(rows, ("Genotype", "Tissue", "Year", "Condition")),
        "control_contexts": grouped([r for r in rows if r["Condition"] == "Control"],
                                    ("Genotype", "Tissue", "Year", "Time.Point")),
        "author_qc_flags": qc_counts,
        "author_identifier_differences": mismatches,
        "barcode_difference_interpretation": (
            "Table S4 is the explicit published crosswalk. The author cleans sampleName "
            "in _targets.R:90 using target_functions.R:1031-1064, including Row 0 to 2. "
            "No such transformation is executed or reimplemented here. Differing author "
            "Barcode/sampleName/BarcodeJGI values remain separate provenance fields."),
        "paper_comparison": {
            "reported_samples": paper_samples,
            "reported_number_source": "caller supplied; paper membership not independently verified",
            "author_conditions": list(CONDITIONS),
            "condition_scope_samples": len(selected),
            "condition_scope_equals_reported": len(selected) == paper_samples,
            "outside_condition_scope_samples": len(outside),
            "outside_condition_scope_groups": grouped([r["metadata"] for r in outside],
                ("Genotype", "Tissue", "Year", "Condition", "Time.Point", "Drought_Status")),
            "outside_condition_scope": [{"Library": r["Library"], "Barcode": r["Barcode"],
                                         "author_qc_flags": r["author_qc_flags"]} for r in outside],
            "interpretation": (
                "The published condition restriction explains the numerical difference. "
                "This is evidence for a condition-scope difference, not a recovered "
                "sample-level paper QC list. No samples are removed by this audit."),
            "paper_exact_sample_membership_proven": False,
            "qc_exclusion_inferred_from_count_difference": False,
        },
    }


def code_evidence(members):
    snippets = []
    for member, start, end, role in (
        (TARGETS, 16, 31, "Author conditions and source metadata files"),
        (TARGETS, 75, 97, "Published metadata fields and author barcode cleaning"),
        (TARGETS, 555, 576, "Table S4 export and Library-named expression columns"),
        (FUNCTIONS, 2, 26, "Figure 1 condition restriction, also requiring counts membership"),
        (FUNCTIONS, 1031, 1064, "Author barcode parser, read only and not reproduced"),
    ):
        lines = members[member].decode("utf-8").splitlines()
        snippets.append({"member": member, "sha256": sha256(members[member]),
                         "line_start": start, "line_end": end, "role": role,
                         "text": "\n".join(lines[start - 1:end])})
    return snippets


def audit(archive, counts_dir, previous_report, output, report, paper_samples=1476):
    archive, counts_dir, previous_report, output, report = map(
        Path, (archive, counts_dir, previous_report, output, report))
    if output.exists() or output.is_symlink() or report.exists() or report.is_symlink():
        raise AuditError("Refusing existing output or report")
    if report.resolve() == (output / "sample_mapping.jsonl").resolve():
        raise AuditError("Report cannot overwrite mapping ledger")
    previous_bytes = previous_report.read_bytes()
    previous = json.loads(previous_bytes)
    if previous.get("status") != "field_counts_audited_not_admitted" or previous.get("errors"):
        raise AuditError("Previous full-count audit did not pass")
    if previous["extraction"]["archive_sha256"] != ARCHIVE_SHA256:
        raise AuditError("Previous audit refers to a different archive")
    source_files = {entry["file"]: entry for entry in previous["extraction"]["files"]}
    inputs = []
    for filename in (*COUNT_FILES, METADATA_FILE):
        path = counts_dir / filename
        expected = source_files[filename]
        if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            raise AuditError("Previously audited file changed: " + filename)
        inputs.append({"file": filename, "bytes": expected["bytes"],
                       "sha256": expected["sha256"], "sha256_reverified": True})
    metadata_bytes = (counts_dir / METADATA_FILE).read_bytes()
    if len(metadata_bytes) > MAX_SMALL_BYTES:
        raise AuditError("Table S4 exceeds size bound")
    metadata = read_table(metadata_bytes, ",", METADATA_FIELDS)
    headers = {}
    header_hashes = {}
    prior_counts = {entry["file"]: entry for entry in previous["counts"]}
    for filename in COUNT_FILES:
        headers[filename], header_hashes[filename] = read_header(counts_dir / filename)
        if headers[filename] != [row["Barcode"] for row in prior_counts[filename]["samples"]]:
            raise AuditError("Header order differs from previous audit: " + filename)
    members, archive_evidence = read_evidence(archive)
    author_tables = {name: read_table(data, "\t", (
        "libraryName", "Genotype", "Sample.type", "Condition", "Year", "Time.Point",
        *AUTHOR_IDS, *QC_FIELDS)) for name, data in members.items() if name.endswith("_meta.txt")}
    mapping = build_mapping(headers, metadata, author_tables)
    result = {
        "schema_version": 1, "status": "field_sample_mapping_audited_not_admitted",
        "inputs": {"archive": archive.name, "files": inputs,
                   "count_header_sha256": header_hashes,
                   "previous_report": previous_report.name,
                   "previous_report_sha256": sha256(previous_bytes)},
        "archive_evidence": archive_evidence,
        "author_members": [{"member": name, "bytes": len(data), "sha256": sha256(data)}
                           for name, data in sorted(members.items())],
        "code_evidence": code_evidence(members),
        "sample_audit": summarize(mapping, paper_samples),
        "limitations": [
            "Raw CSV export construction was not located in the reviewed author code; Library identity is verified from exact published tables and headers.",
            "Figure 1 additionally intersects sample_barcodes from processed Counts.zip; those matrices were not read, so its exact membership is not independently reproduced.",
            "QC flags describe these supplied metadata rows, not samples removed upstream.",
            "No genotype/reference reassignment, gene ID mapping, family completeness, batch pairing or biological-replicate inference is established.",
            "Library is a sample-library identifier, not an inferred batch label. Control contexts are descriptive only.",
        ],
        "scope": {"training_admitted": False, "expression_training_performed": False,
                  "functional_labels_created": 0, "author_code_executed": False,
                  "sample_filtering_applied": False, "sample_id_normalization": False,
                  "gene_id_mapping_performed": False, "reference_mapping_performed": False,
                  "batch_pairings_created": 0, "old_report_modified": False,
                  "full_count_numeric_audit_rerun": False},
    }
    if sha256(previous_report.read_bytes()) != sha256(previous_bytes):
        raise AuditError("Previous report changed during this audit")
    output.mkdir(parents=True, exist_ok=False)
    ledger = output / "sample_mapping.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        for item in mapping:
            stream.write(json.dumps(item, sort_keys=True, ensure_ascii=True) + "\n")
    result["mapping_output"] = {"file": ledger.name, "rows": len(mapping),
                                "sha256": file_sha256(ledger),
                                "record_ordinals_exclude_header": True,
                                "raw_column_ordinal_includes_GeneID": True}
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, ensure_ascii=True)
        stream.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--counts-dir", required=True, type=Path)
    parser.add_argument("--previous-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--paper-samples", type=int, default=1476)
    args = parser.parse_args(argv)
    try:
        if args.paper_samples < 1:
            raise AuditError("Paper sample count must be positive")
        result = audit(args.archive, args.counts_dir, args.previous_report,
                       args.output, args.report, args.paper_samples)
    except (AuditError, OSError, EOFError, tarfile.TarError, csv.Error, UnicodeError,
            KeyError, json.JSONDecodeError) as error:
        print("Field sample mapping blocked: " + str(error), file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"],
                      "exact_matches": result["sample_audit"]["exact_Library_intersection"],
                      "condition_scope_samples": result["sample_audit"]["paper_comparison"]["condition_scope_samples"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
