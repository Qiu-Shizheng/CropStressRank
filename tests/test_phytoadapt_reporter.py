import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import openpyxl


# Avoid the package initializer and its model imports for this CPU-only utility.
MODULE_PATH = Path(__file__).resolve().parents[1] / "research/phytoadapt/prepare_reporter.py"
SPEC = importlib.util.spec_from_file_location("phytoadapt_prepare_reporter", MODULE_PATH)
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


def parent(identifier=4, gene="AT5G39760", sequence="ctccgacccggatccaaccgg"):
    return [identifier, sequence, gene, "TSS+201:TSS+360", 999999, -999999]


def edit(identifier=2138, parent_id=4, sequence="ctccgacccggatacaaccgg",
         modification="eliminateGATC_c2a_1_9", values=(3.85, 2.69, 3.4, 2.35)):
    return [modification, identifier, sequence, parent_id, *values]


class ReporterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workbook = self.root / "input.xlsx"
        self.output = self.root / "prepared"
        self.report = self.root / "report.json"

    def write_workbook(self, parents=None, edits=None):
        book = openpyxl.Workbook()
        source = book.active
        source.title = reporter.S3
        source.append([*reporter.S3_FIELDS, "Arabidopsis_35S_DOWN", "Arabidopsis_pTRP1_DOWN"])
        for row in parents if parents is not None else [parent()]:
            source.append(row)
        target = book.create_sheet(reporter.S4)
        target.append(reporter.S4_FIELDS)
        for row in edits if edits is not None else [edit()]:
            target.append(row)
        # Worksheet dimensions must not be used as populated row counts.
        source.cell(row=100, column=1).number_format = "0"
        book.save(self.workbook)
        book.close()

    def test_matched_s4_only_uppercase_and_roundtrip(self):
        self.write_workbook()
        manifest = reporter.prepare_reporter(self.workbook, self.output, self.report)
        row = json.loads((self.output / "records.jsonl").read_text().strip())
        self.assertEqual(row["ref_sequence"], parent()[1].upper())
        self.assertEqual(row["alt_sequence"], edit()[2].upper())
        self.assertAlmostEqual(row["delta_35S"], -0.45)
        self.assertAlmostEqual(row["delta_pTRP1"], -0.34)
        self.assertEqual(row["parent_id"], 4)
        self.assertEqual(row["variant_id"], 2138)
        self.assertEqual((row["ref_gatc_motif_count"], row["alt_gatc_motif_count"]), (1, 0))
        self.assertFalse(row["functional_stress_mask"])
        self.assertFalse(row["replicate_values_available"])
        self.assertEqual(row["unit"], "log2_activity")
        self.assertEqual(manifest["selection_counts"]["s3_parent_rows"], 1)
        self.assertFalse(manifest["method"]["s3_activities_used"])
        self.assertEqual(manifest["source"]["workbook_sha256"],
                         hashlib.sha256(self.workbook.read_bytes()).hexdigest())
        self.assertEqual(json.loads(self.report.read_text()), manifest)
        self.assertEqual(json.loads((self.output / "metadata.json").read_text()), manifest)
        with (self.output / "records.csv").open(newline="") as handle:
            csv_row = next(csv.DictReader(handle))
        self.assertEqual(csv_row["ref_sequence"], row["ref_sequence"])
        self.assertEqual(float(csv_row["delta_35S"]), row["delta_35S"])
        # Altering every S3 activity must leave the records unchanged.
        changed = parent()
        changed[4:] = [-3e12, 9e10]
        self.write_workbook(parents=[changed])
        reread, _ = reporter.read_records(self.workbook)
        self.assertEqual(reporter.assign_splits(reread)[0], [row])

    def test_missing_na_and_nonfinite_are_excluded_not_zero_filled(self):
        variants = [edit()]
        for index, token in enumerate([None, "NA", "na", "N/A", "", "NaN", "inf", "-inf"]):
            for column in range(4):
                values = [3.85, 2.69, 3.4, 2.35]
                values[column] = token
                variants.append(edit(3000 + 4 * index + column, values=values))
        self.write_workbook(edits=variants)
        records, counts = reporter.read_records(self.workbook)
        self.assertEqual(len(records), 1)
        self.assertEqual(counts["incomplete_two_backbone_rows"], 32)
        for value in (False, "broken"):
            with self.assertRaises(ValueError):
                reporter.activity(value)

    def test_zero_net_controls_and_unexpected_effect_sign_are_retained(self):
        self.write_workbook(edits=[
            edit(sequence="ATCCGACCCGGATCCAACCGG", modification="add_1",
                 values=(3.85, 2.69, 2.85, 1.69)),
            edit(2139, values=(3.85, 2.69, 4.85, 3.69)),
            edit(2140, modification="mutateNC_c2a_3"),
            ["No insretion (no modification)", None, "", 12001, 4, 3, 4, 3],
        ])
        records, counts = reporter.read_records(self.workbook)
        self.assertEqual(len(records), 2)
        self.assertTrue(records[0]["zero_net_motif_change"])
        self.assertEqual(records[0]["delta_35S"], -1)
        self.assertAlmostEqual(records[1]["delta_35S"], 1)
        self.assertEqual(counts["outside_gatc_design"], 2)

    def test_parent_join_is_exact_and_fails_closed(self):
        for parents, edits in [
            ([parent()], [edit(parent_id=5)]),
            ([parent(), parent()], [edit()]),
            ([parent()], [edit(), edit()]),
            ([parent(gene="Zm00001")], [edit()]),
            ([parent(sequence="ACGTN")], [edit()]),
            ([parent()], [edit(sequence="AC GT")]),
            ([parent()], [edit(parent_id="04")]),
            ([parent()], [edit(), edit(2140, values=(4, 2.69, 3.4, 2.35))]),
            ([parent()], [edit(values=(-1e308, 2.69, 1e308, 2.35))]),
        ]:
            with self.subTest(parents=parents, edits=edits):
                self.write_workbook(parents, edits)
                with self.assertRaises(ValueError):
                    reporter.prepare_reporter(self.workbook, self.output, self.report)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.report.exists())

    def test_no_complete_rows_or_missing_header_produces_no_outputs(self):
        self.write_workbook(edits=[edit(values=("NA", 2.69, 3.4, 2.35))])
        with self.assertRaisesRegex(ValueError, "No complete"):
            reporter.prepare_reporter(self.workbook, self.output, self.report)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report.exists())
        book = openpyxl.load_workbook(self.workbook)
        book[reporter.S4]["E1"] = "wrong_baseline"
        book.save(self.workbook)
        book.close()
        with self.assertRaisesRegex(ValueError, "headers"):
            reporter.prepare_reporter(self.workbook, self.output, self.report)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report.exists())

    def test_connected_groups_cover_gene_parent_and_cross_role_sequences(self):
        def row(index, gene, parent_id, ref, alt):
            return dict(record_id=str(index), source_gene=gene, parent_id=parent_id,
                        ref_sequence=ref, alt_sequence=alt)
        rows = [
            row(0, "A", 1, "AAAA", "AAAC"),
            row(1, "A", 2, "CCCC", "CCCG"),  # same gene, different parent
            row(2, "B", 2, "GGGG", "GGGT"),  # parent bridge
            row(3, "C", 3, "GGGT", "TTTC"),  # alt-to-ref bridge
            row(4, "D", 4, "TATA", "TTTC"),  # alt-to-alt bridge
            row(5, "E", 5, "TATA", "CGCG"),  # ref-to-ref bridge
        ]
        result, audit = reporter.assign_splits(rows)
        self.assertEqual(audit["components"], 1)
        self.assertEqual(len({r["split_group_id"] for r in result}), 1)
        self.assertEqual(len({r["split"] for r in result}), 1)
        self.assertEqual(audit["cross_split_overlap_counts"], {"gene": 0, "parent": 0, "sequence": 0})
        reverse, _ = reporter.assign_splits(list(reversed(rows)))
        self.assertEqual(result, list(reversed(reverse)))
        self.assertNotIn("split", rows[0])

    def test_hash_assignment_is_deterministic_and_uses_all_partitions(self):
        rows = [dict(source_gene=f"G{i}", parent_id=i, ref_sequence=f"REF{i}", alt_sequence=f"ALT{i}")
                for i in range(200)]
        result, _ = reporter.assign_splits(rows)
        self.assertEqual({r["split"] for r in result}, {"train", "val", "test"})
        for row in result:
            value = int(reporter.sha256("42|" + row["split_group_id"])[:16], 16) / 2**64
            expected = "train" if value < .70 else "val" if value < .85 else "test"
            self.assertEqual(row["split"], expected)

    def test_refuses_overwrite_and_reserved_report_paths(self):
        self.write_workbook()
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            reporter.prepare_reporter(self.workbook, self.output, self.report)
        self.output.rmdir()
        self.report.write_text("keep")
        with self.assertRaises(FileExistsError):
            reporter.prepare_reporter(self.workbook, self.output, self.report)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.report.read_text(), "keep")
        self.report.unlink()
        self.output.symlink_to(self.root / "absent", target_is_directory=True)
        with self.assertRaises(FileExistsError):
            reporter.prepare_reporter(self.workbook, self.output, self.report)
        self.output.unlink()
        for name in reporter.OUTPUT_FILES:
            with self.assertRaises(ValueError):
                reporter.prepare_reporter(self.workbook, self.output, self.output / name)
        with self.assertRaises(ValueError):
            reporter.prepare_reporter(self.workbook, self.output, self.output)

    def test_cli_and_label_holdout_metadata(self):
        self.write_workbook()
        run = subprocess.run([sys.executable, str(MODULE_PATH), "--workbook", str(self.workbook),
                              "--output", str(self.output), "--report", str(self.report)],
                             check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(run.stdout)["totals"]["records"], 1)
        metadata = json.loads(self.report.read_text())
        scope = metadata["evaluation_scope"]
        self.assertTrue(scope["stage_A_unlabeled_pretraining_may_see_source_genes"])
        self.assertFalse(scope["independent_external_test"])
        self.assertFalse(scope["held_out_species_test"])
        self.assertFalse(scope["functional_stress_labels"])
        self.assertEqual(metadata["source"]["license_url"], reporter.LICENSE_URL)
        self.assertEqual(metadata["method"]["script_sha256"], reporter.file_sha256(MODULE_PATH))


if __name__ == "__main__":
    unittest.main()
