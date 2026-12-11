"""Small synthetic archives only; never scan the real field archive in tests."""

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "research/phytoadapt/prepare_field_counts.py"
SPEC = importlib.util.spec_from_file_location("prepare_field_counts", MODULE_PATH)
FIELD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = FIELD
SPEC.loader.exec_module(FIELD)


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue().encode("utf-8")


class FieldCountTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "epicon-3-year-transcriptome-v1.0.tar.gz"
        self.inventory = self.root / "inventory.json"
        self.output = self.root / "output"
        self.report = self.root / "report.json"
        self.btx = [["GeneID", "B1", "B2", "RAW_ONLY"], ["native.a", "1", "2.0", "0"], ["native.b", "3e0", "4", "5"]]
        self.rtx = [["GeneID", "R1", "R2"], ["other.a", "1", "2"], ["other.b", "3", "4"]]
        self.metadata = [list(FIELD.METADATA_FIELDS)] + [
            ["B1", "Author-B", "Control", "Leaves", "2016", "14", "LB1", "P1", "1", "Pre", "Watered"],
            ["B2", "Author-B", "Drought", "Leaves", "2016", "14", "LB2", "P2", "1", "Pre", "Dry"],
            ["R1", "Author-R", "Control", "Roots", "2017", "21", "LR1", "P3", "2", "Post", "Watered"],
            ["R2", "Author-R", "Drought", "Roots", "2017", "21", "LR2", "P4", "2", "Post", "Dry"],
            ["META_ONLY", "Author-R", "Control", "Roots", "2018", "28", "LR3", "P5", "3", "Post", "Watered"],
        ]

    def fixture(self, extra_members=(), replace_member=None, omit=None):
        payloads = {
            FIELD.ROOT + "data/counts_raw_btx642.csv": csv_bytes(self.btx),
            FIELD.ROOT + "data/counts_raw_rtx430.csv": csv_bytes(self.rtx),
            FIELD.ROOT + "data/tableS4_metadata.csv": csv_bytes(self.metadata),
            FIELD.ROOT + "README.md": b"Author README; do not execute anything.\n",
        }
        inventory_members = []
        with tarfile.open(self.archive, "w:gz") as archive:
            for name, payload in payloads.items():
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                item = {"name": name, "bytes": len(payload), "regular_file": True,
                        "unsafe_for_unreviewed_extraction": False}
                if name.endswith("counts_raw_btx642.csv"):
                    item["header_columns"] = len(self.btx[0])
                if name.endswith("counts_raw_rtx430.csv"):
                    item["header_columns"] = len(self.rtx[0])
                inventory_members.append(item)
                if name == omit:
                    continue
                if replace_member and name == replace_member[0]:
                    member.type, member.linkname, member.size = replace_member[1], "../../escape", 0
                    archive.addfile(member)
                else:
                    archive.addfile(member, io.BytesIO(payload))
            for member, payload in extra_members:
                archive.addfile(member, io.BytesIO(payload) if payload is not None else None)
        self.inventory.write_text(json.dumps({"archive": self.archive.name,
                                              "compressed_bytes": self.archive.stat().st_size,
                                              "members": inventory_members}), encoding="utf-8")
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def run_fixture(self, **kwargs):
        digest = self.fixture(**kwargs)
        return FIELD.prepare(self.archive, self.inventory, digest, self.output, self.report,
                             "Control", paper_samples=4)

    def test_safe_extraction_and_exact_intersection_no_admission(self):
        result = self.run_fixture()
        self.assertEqual(result["status"], "field_counts_audited_not_admitted")
        self.assertEqual(set(result["output_files_present"]), set(FIELD.ALLOWLIST.values()))
        self.assertEqual((self.output / FIELD.COUNT_FILES[0]).read_bytes(), csv_bytes(self.btx))
        sample = result["sample_audit"]
        self.assertEqual(sample["raw_sample_columns"], 5)
        self.assertEqual(sample["exact_intersection_samples"], 4)
        self.assertEqual(sample["count_barcodes_without_metadata"], ["RAW_ONLY"])
        self.assertEqual(sample["metadata_barcodes_without_counts"], ["META_ONLY"])
        self.assertEqual(sample["paper_comparison"]["intersection_minus_reported"], 0)
        self.assertFalse(sample["paper_comparison"]["numerical_match_proves_author_QC_membership"])
        self.assertFalse(result["scope"]["training_admitted"])
        self.assertFalse(result["scope"]["reference_mapping_performed"])
        self.assertEqual(result["counts"][0]["gene_id_examples"], ["native.a", "native.b"])
        self.assertEqual([r["library_total"] for r in result["counts"][0]["samples"]], [4, 6, 5])
        self.assertEqual(json.loads(self.report.read_text()), result)
        self.assertNotIn(str(self.root), self.report.read_text())

    def test_float_spelling_checked_exactly_without_rounding(self):
        for token, expected in (("1.0", 1), ("1e2", 100), ("-0.0", 0), ("9007199254740993.0", 9007199254740993)):
            self.assertEqual(FIELD.parse_count(token)[0], expected)
        for token, reason in (("1.00000000000000001", "fractional"), ("NaN", "nonfinite"),
                              ("Infinity", "nonfinite"), ("-1", "negative"), ("1e10000", "outside_int64_range"),
                              ("", "invalid_numeric_format"), ("1_000", "invalid_numeric_format"),
                              (" 1", "invalid_numeric_format")):
            self.assertEqual(FIELD.parse_count(token), (None, reason))

    def test_invalid_values_reported_not_silently_rounded_or_summed(self):
        self.btx[1][1:] = ["1.25", "NaN", "-2"]
        result = self.run_fixture()
        self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
        counts = result["counts"][0]
        self.assertEqual(counts["invalid_values"], 3)
        self.assertEqual(counts["numeric_categories"]["fractional"], 1)
        self.assertTrue(all(r["library_total"] is None for r in counts["samples"]))
        self.assertIn("1.25", (self.output / FIELD.COUNT_FILES[0]).read_text())

    def test_no_casefold_or_library_fallback_join(self):
        self.metadata[1][0] = "b1"
        self.metadata[1][6] = "B1"
        result = self.run_fixture()["sample_audit"]
        self.assertIn("B1", result["count_barcodes_without_metadata"])
        self.assertIn("b1", result["metadata_barcodes_without_counts"])
        self.assertEqual(result["exact_intersection_samples"], 3)

    def test_control_and_batch_context_not_inferred_pairings(self):
        result = self.run_fixture()["sample_audit"]
        context = result["control_context_audit"]
        self.assertEqual(context["exact_control_samples_in_intersection"], 2)
        self.assertEqual(len(context["contexts"]), 2)
        self.assertTrue(all(row["exact_control_samples"] == 1 for row in context["contexts"]))
        self.assertFalse(context["explicit_batch_field_available"])
        self.assertFalse(context["library_or_plot_assumed_to_be_batch"])
        self.assertEqual(context["control_pairings_created"], 0)
        self.assertEqual(result["per_matrix"][0]["observed_metadata_genotype_counts"], {"Author-B": 2})

    def test_absent_literal_control_does_not_guess_alias(self):
        for row in self.metadata[1:]:
            if row[2] == "Control":
                row[2] = "control"
        context = self.run_fixture()["sample_audit"]["control_context_audit"]
        self.assertFalse(context["label_present_in_metadata"])
        self.assertEqual(context["exact_control_samples_in_intersection"], 0)

    def test_duplicate_metadata_is_blocked(self):
        self.metadata.append(self.metadata[1])
        result = self.run_fixture()
        self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
        self.assertIn("Duplicate metadata Barcode", result["errors"][0]["reason"])

    def test_duplicate_gene_and_count_columns_are_blocked(self):
        for duplicate in ("gene", "sample"):
            with self.subTest(duplicate=duplicate), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "counts.csv"
                rows = [["GeneID", "A", "B"], ["g1", "1", "2"], ["g2", "3", "4"]]
                if duplicate == "gene":
                    rows[2][0] = "g1"
                else:
                    rows[0][2] = "A"
                path.write_bytes(csv_bytes(rows))
                with self.assertRaises(FIELD.AuditError):
                    FIELD.audit_count_csv(path, 3)

    def test_cross_file_duplicate_barcode_not_merged(self):
        self.rtx[0][1] = "B1"
        result = self.run_fixture()
        self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
        self.assertEqual(result["sample_audit"]["duplicate_count_barcodes_across_files"][0]["Barcode"], "B1")

    def test_ragged_rows_are_blocked(self):
        self.btx[1].pop()
        result = self.run_fixture()
        self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
        self.assertIn("width", result["errors"][0]["reason"])

    def test_unselected_code_and_traversal_never_extracted(self):
        extras = []
        for name in ("../../escape", FIELD.ROOT + "_targets.R", FIELD.ROOT + "README.html"):
            member = tarfile.TarInfo(name)
            member.size = 4
            extras.append((member, b"code"))
        link = tarfile.TarInfo(FIELD.ROOT + "not_selected_link")
        link.type, link.linkname = tarfile.SYMTYPE, "../../escape"
        extras.append((link, None))
        result = self.run_fixture(extra_members=extras)
        self.assertEqual(result["status"], "field_counts_audited_not_admitted")
        self.assertEqual(set(p.name for p in self.output.iterdir()), set(FIELD.ALLOWLIST.values()))
        self.assertEqual(result["extraction"]["ignored_members"], 4)
        self.assertFalse((self.root / "escape").exists())

    def test_allowlisted_symlink_and_hardlink_blocked(self):
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                digest = self.fixture(replace_member=(FIELD.ROOT + "README.md", kind))
                output, report = Path(directory) / "output", Path(directory) / "report.json"
                result = FIELD.prepare(self.archive, self.inventory, digest, output, report, "Control")
                self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
                self.assertFalse((output / "README.md").exists())

    def test_missing_or_duplicate_allowed_member_blocked(self):
        result = self.run_fixture(omit=FIELD.ROOT + "README.md")
        self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
        with tempfile.TemporaryDirectory() as directory:
            member = tarfile.TarInfo(FIELD.ROOT + "README.md")
            member.size = 4
            digest = self.fixture(extra_members=[(member, b"dupe")])
            result = FIELD.prepare(self.archive, self.inventory, digest, Path(directory) / "out",
                                   Path(directory) / "report.json", "Control")
            self.assertIn("Duplicate allowlisted", result["errors"][0]["reason"])

    def test_checksum_and_gzip_crc_fail_closed(self):
        self.fixture()
        result = FIELD.prepare(self.archive, self.inventory, "0" * 64, self.output, self.report, "Control")
        self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
        self.assertIn("SHA256", result["errors"][0]["reason"])
        raw = bytearray(self.archive.read_bytes())
        raw[-8] ^= 1
        self.archive.write_bytes(raw)
        with tempfile.TemporaryDirectory() as directory:
            result = FIELD.prepare(self.archive, self.inventory, hashlib.sha256(raw).hexdigest(),
                                   Path(directory) / "out", Path(directory) / "report.json", "Control")
            self.assertEqual(result["status"], "field_counts_blocked_not_admitted")
            self.assertIn("CRC", result["errors"][0]["reason"])

    def test_existing_output_and_report_preserved(self):
        digest = self.fixture()
        self.report.write_text("preserve")
        with self.assertRaises(FileExistsError):
            FIELD.prepare(self.archive, self.inventory, digest, self.output, self.report, "Control")
        self.assertEqual(self.report.read_text(), "preserve")
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            FIELD.prepare(self.archive, self.inventory, digest, self.output, self.root / "new.json", "Control")

    def test_cli_two_workers_small_fixture(self):
        digest = self.fixture()
        process = subprocess.run([
            sys.executable, "-B", str(MODULE_PATH), "--archive", str(self.archive),
            "--inventory", str(self.inventory), "--archive-sha256", digest,
            "--output", str(self.output), "--report", str(self.report),
            "--control-condition", "Control", "--paper-samples", "4", "--workers", "2",
        ], capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)["exact_intersection_samples"], 4)

    def test_limits_fail_without_truncation_or_extraction(self):
        digest = self.fixture()
        inventory = json.loads(self.inventory.read_text())
        inventory["members"][0]["bytes"] = FIELD.MAX_MEMBER_BYTES + 1
        self.inventory.write_text(json.dumps(inventory))
        with self.assertRaises(FIELD.AuditError):
            FIELD.prepare(self.archive, self.inventory, digest, self.output, self.report, "Control")
        self.assertFalse(self.output.exists())

    def test_invalid_cli_counts_return_blocked_exit_status(self):
        self.btx[1][1] = "1.5"
        digest = self.fixture()
        process = subprocess.run([
            sys.executable, "-B", str(MODULE_PATH), "--archive", str(self.archive),
            "--inventory", str(self.inventory), "--archive-sha256", digest,
            "--output", str(self.output), "--report", str(self.report),
            "--control-condition", "Control", "--workers", "2",
        ], capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 2, process.stderr)
        self.assertEqual(json.loads(process.stdout)["status"], "field_counts_blocked_not_admitted")
        self.assertEqual(json.loads(self.report.read_text())["counts"][0]["invalid_values"], 1)


if __name__ == "__main__":
    unittest.main()
