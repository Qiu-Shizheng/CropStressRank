"""Synthetic, bounded tests; no real archive, R code, network or training."""

import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "research/phytoadapt/audit_field_sample_mapping.py"
SPEC = importlib.util.spec_from_file_location("audit_field_sample_mapping", MODULE_PATH)
FIELD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIELD)


def table_bytes(rows, delimiter=","):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=delimiter)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


class FieldMappingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.headers = {FIELD.COUNT_FILES[0]: ["BOCAS"], FIELD.COUNT_FILES[1]: ["BOCAU", "GOCZS"]}
        values = [
            ["0615163L11", "BTx642", "Control", "Leaf", "Year1", "14", "BOCAS", "11", "3", "Early", "Watered"],
            ["0615163L12", "RTx430", "Preflowering", "Leaf", "Year1", "14", "BOCAU", "12", "3", "Early", "Drought"],
            ["0913182R27", "RTx430", "Postrewater", "Root", "Year3", "91", "GOCZS", "27", "1", "Late", "NA"],
        ]
        self.metadata = [dict(zip(FIELD.METADATA_FIELDS, row)) for row in values]
        self.author_tables = {FIELD.META_ROOT + "leaf_meta.txt": [], FIELD.META_ROOT + "root_meta.txt": []}
        for row in self.metadata:
            author = {
                "libraryName": row["Library"], "Genotype": {"BTx642": "BT642", "RTx430": "RT430"}[row["Genotype"]],
                "Sample.type": {"Leaf": "Leaves", "Root": "Roots"}[row["Tissue"]],
                "Condition": row["Condition"], "Year": row["Year"], "Time.Point": row["Time.Point"],
                **{field: row["Barcode"] for field in FIELD.AUTHOR_IDS},
                **{field: "FALSE" for field in FIELD.QC_FIELDS},
            }
            if row["Library"] == "GOCZS":
                author["Barcode"] = "0913180R27.1"
                author["sampleName"] = "0913180R27redo"
                author["isCorrectedBarcode"] = "TRUE"
            member = FIELD.META_ROOT + ("leaf_meta.txt" if row["Tissue"] == "Leaf" else "root_meta.txt")
            self.author_tables[member].append(author)

    def mapping(self):
        return FIELD.build_mapping(self.headers, self.metadata, self.author_tables)

    def test_exact_bijection_roundtrip_and_raw_column_provenance(self):
        mapping = self.mapping()
        forward = {row["raw_header"]: row["Barcode"] for row in mapping}
        inverse = {row["Barcode"]: row["raw_header"] for row in mapping}
        for raw, barcode in forward.items():
            self.assertEqual(inverse[barcode], raw)
        self.assertEqual([row["csv_column_1based"] for row in mapping], [2, 2, 3])
        self.assertEqual([row["metadata_record_1based"] for row in mapping], [1, 2, 3])
        self.assertEqual(mapping[-1]["author_record_1based"], 1)
        self.assertEqual(FIELD.summarize(mapping, 2)["literal_Barcode_intersection"], 0)

    def test_published_crosswalk_preserved_without_barcode_parser(self):
        before = copy.deepcopy((self.metadata, self.author_tables))
        row = self.mapping()[-1]
        self.assertEqual(row["Barcode"], "0913182R27")
        self.assertEqual(row["author_identifiers"]["sampleName"], "0913180R27redo")
        self.assertEqual(row["author_identifiers"]["Barcode"], "0913180R27.1")
        self.assertEqual((self.metadata, self.author_tables), before)

    def test_condition_scope_explains_count_without_filtering_or_qc_claim(self):
        mapping = self.mapping()
        summary = FIELD.summarize(mapping, 2)
        paper = summary["paper_comparison"]
        self.assertEqual(summary["exact_Library_intersection"], 3)
        self.assertEqual(paper["condition_scope_samples"], 2)
        self.assertEqual(paper["outside_condition_scope_samples"], 1)
        self.assertTrue(paper["condition_scope_equals_reported"])
        self.assertFalse(paper["paper_exact_sample_membership_proven"])
        self.assertFalse(paper["qc_exclusion_inferred_from_count_difference"])
        self.assertEqual(summary["author_qc_flags"]["badSamples"], {"FALSE": 3})
        self.assertEqual(summary["author_identifier_differences"]["sampleName"]["count"], 1)
        self.assertEqual(len(mapping), 3)
        self.assertFalse(FIELD.summarize(mapping, 999)["paper_comparison"]["condition_scope_equals_reported"])

    def test_casefold_and_barcode_fallback_not_permitted(self):
        for header in ("bocas", self.metadata[0]["Barcode"]):
            with self.subTest(header=header):
                self.headers[FIELD.COUNT_FILES[0]] = [header]
                with self.assertRaisesRegex(FIELD.AuditError, "Library set mismatch"):
                    self.mapping()

    def test_duplicate_library_or_barcode_is_blocked(self):
        for field in ("Library", "Barcode"):
            with self.subTest(field=field):
                metadata = copy.deepcopy(self.metadata)
                metadata[1][field] = metadata[0][field]
                with self.assertRaisesRegex(FIELD.AuditError, "Duplicate " + field):
                    FIELD.build_mapping(self.headers, metadata, self.author_tables)

    def test_whitespace_identifier_is_not_stripped(self):
        self.metadata[0]["Library"] = " BOCAS"
        with self.assertRaisesRegex(FIELD.AuditError, "Invalid exact identifier"):
            self.mapping()

    def test_missing_and_extra_library_are_blocked(self):
        self.metadata.pop()
        with self.assertRaisesRegex(FIELD.AuditError, "Library set mismatch"):
            self.mapping()

    def test_duplicate_raw_library_across_files_is_blocked(self):
        self.headers[FIELD.COUNT_FILES[1]].append("BOCAS")
        with self.assertRaisesRegex(FIELD.AuditError, "Duplicate raw library"):
            self.mapping()

    def test_duplicate_or_missing_author_evidence_is_blocked(self):
        leaf = self.author_tables[FIELD.META_ROOT + "leaf_meta.txt"]
        leaf.append(copy.deepcopy(leaf[0]))
        with self.assertRaisesRegex(FIELD.AuditError, "Duplicate author libraryName"):
            self.mapping()
        leaf.pop()
        leaf.pop()
        with self.assertRaisesRegex(FIELD.AuditError, "author libraryName set mismatch"):
            self.mapping()

    def test_author_context_and_unknown_qc_fail_closed(self):
        author = self.author_tables[FIELD.META_ROOT + "leaf_meta.txt"][0]
        for field, wrong in (("Genotype", "RT430"), ("Sample.type", "Roots"), ("Condition", "Other"),
                             ("Year", "Year2"), ("Time.Point", "99"), ("badSamples", "NA")):
            with self.subTest(field=field):
                old = author[field]
                author[field] = wrong
                with self.assertRaises(FIELD.AuditError):
                    self.mapping()
                author[field] = old

    def test_header_only_no_numeric_reaudit_and_duplicate_gate(self):
        path = self.root / "counts.csv"
        path.write_bytes(b"GeneID,A,B\nbody-not-parsed\n")
        self.assertEqual(FIELD.read_header(path)[0], ["A", "B"])
        path.write_bytes(b"GeneID,A,A\n")
        with self.assertRaisesRegex(FIELD.AuditError, "Duplicate raw count header"):
            FIELD.read_header(path)

    def test_metadata_duplicate_columns_and_ragged_rows(self):
        for data in (b"Library,Library\nA,A\n", b"Library,Barcode\nA\n", b"Library,Barcode\n"):
            with self.subTest(data=data), self.assertRaises(FIELD.AuditError):
                FIELD.read_table(data, ",", ("Library", "Barcode"))

    def archive(self, entries):
        path = self.root / "evidence.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name, data, kind in entries:
                member = tarfile.TarInfo(name)
                member.type = kind
                if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                    member.linkname = "../../escape"
                else:
                    member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        return path

    def test_safe_tar_read_returns_bytes_never_executes_or_extracts(self):
        payload = b"stop('this author code must never run')\n"
        path = self.archive([(FIELD.TARGETS, payload, tarfile.REGTYPE),
                             ("../../escape", b"ignored", tarfile.REGTYPE)])
        data, info = FIELD.read_evidence(path, FIELD.file_sha256(path), {FIELD.TARGETS: FIELD.sha256(payload)})
        self.assertEqual(data, {FIELD.TARGETS: payload})
        self.assertEqual(info["compressed_bytes_read"], path.stat().st_size)
        self.assertFalse(info["author_code_executed"])
        self.assertEqual(info["archive_members_extracted"], 0)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_tar_selected_links_duplicate_missing_and_size_are_rejected(self):
        name, data = FIELD.TARGETS, b"small"
        entry = (name, data, tarfile.REGTYPE)
        cases = [([(name, b"", tarfile.SYMTYPE)], "regular"),
                 ([(name, b"", tarfile.LNKTYPE)], "regular"),
                 ([entry, entry], "Duplicate"),
                 ([], "Missing"),
                 ([(name, b"x" * (FIELD.MAX_SMALL_BYTES + 1), tarfile.REGTYPE)], "size bound")]
        for entries, error in cases:
            with self.subTest(error=error):
                path = self.archive(entries)
                with self.assertRaisesRegex(FIELD.AuditError, error):
                    FIELD.read_evidence(path, FIELD.file_sha256(path), {name: FIELD.sha256(data)})

    def test_tar_member_and_compressed_hash_mismatch_rejected(self):
        path = self.archive([(FIELD.TARGETS, b"data", tarfile.REGTYPE)])
        with self.assertRaisesRegex(FIELD.AuditError, "Evidence hash"):
            FIELD.read_evidence(path, FIELD.file_sha256(path), {FIELD.TARGETS: "0" * 64})
        with self.assertRaisesRegex(FIELD.AuditError, "Archive SHA256"):
            FIELD.read_evidence(path, "0" * 64, {FIELD.TARGETS: FIELD.sha256(b"data")})

    def fixture(self):
        directory = self.root / "input"
        directory.mkdir()
        payloads = {FIELD.METADATA_FILE: table_bytes(self.metadata)}
        for name, headers in self.headers.items():
            payloads[name] = ("GeneID," + ",".join(headers) + "\ngene," + ",".join("1" for _ in headers) + "\n").encode()
        for name, data in payloads.items():
            (directory / name).write_bytes(data)
        previous = self.root / "old.json"
        previous.write_text(json.dumps({
            "status": "field_counts_audited_not_admitted", "errors": [],
            "extraction": {"archive_sha256": FIELD.ARCHIVE_SHA256,
                           "files": [{"file": name, "bytes": len(data), "sha256": FIELD.sha256(data)}
                                     for name, data in payloads.items()]},
            "counts": [{"file": name, "samples": [{"Barcode": h} for h in headers]}
                       for name, headers in self.headers.items()],
        }))
        members = {name: table_bytes(rows, "\t") for name, rows in self.author_tables.items()}
        members.update({FIELD.TARGETS: b"# synthetic read-only source", FIELD.FUNCTIONS: b"# synthetic"})
        return directory, previous, members

    def test_end_to_end_new_outputs_only_and_old_report_unchanged(self):
        directory, previous, members = self.fixture()
        before = {p: p.read_bytes() for p in [previous, *directory.iterdir()]}
        output, report = self.root / "output", self.root / "new.json"
        with mock.patch.object(FIELD, "read_evidence", return_value=(members, {})):
            result = FIELD.audit(self.root / "archive.tar.gz", directory, previous, output, report, 2)
        self.assertEqual(result["status"], "field_sample_mapping_audited_not_admitted")
        self.assertEqual(result["mapping_output"]["rows"], 3)
        self.assertEqual(len((output / "sample_mapping.jsonl").read_text().splitlines()), 3)
        self.assertFalse(result["scope"]["training_admitted"])
        self.assertEqual(result["scope"]["functional_labels_created"], 0)
        self.assertFalse(result["scope"]["sample_filtering_applied"])
        self.assertFalse(result["scope"]["old_report_modified"])
        self.assertNotIn(str(self.root), report.read_text())
        self.assertEqual(json.loads(report.read_text()), result)
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)
        with self.assertRaisesRegex(FIELD.AuditError, "Refusing existing"):
            FIELD.audit(self.root / "archive", directory, previous, output, report)

    def test_changed_input_blocks_before_archive_scan_or_output(self):
        directory, previous, _ = self.fixture()
        path = directory / FIELD.COUNT_FILES[0]
        path.write_bytes(path.read_bytes().replace(b"gene,1", b"gene,2"))
        output = self.root / "output"
        with mock.patch.object(FIELD, "read_evidence") as read:
            with self.assertRaisesRegex(FIELD.AuditError, "file changed"):
                FIELD.audit(self.root / "archive", directory, previous, output, self.root / "new.json")
            read.assert_not_called()
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
