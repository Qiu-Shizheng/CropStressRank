import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import openpyxl

MODULE = Path(__file__).resolve().parents[1] / "research/phytoadapt/prepare_reporter_challenge.py"
sys.path.insert(0, str(MODULE.parent))
SPEC = importlib.util.spec_from_file_location("prepare_reporter_challenge", MODULE)
challenge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(challenge)
base = challenge.base


class ChallengeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workbook = self.root / "input.xlsx"
        self.gatc = self.root / "gatc.jsonl"
        self.metadata = self.root / "metadata.json"
        self.output = self.root / "challenge"
        self.report = self.root / "report.json"
        self.ref = "CCGGATCCACGTACGT"
        self.sources = [[4, self.ref.lower(), "AT1G00004", "TSS+201:TSS+216", 1e12, -1e12]]
        self.edits = [self.edit()]
        self.originals = [self.original()]
        self.write_inputs()

    def edit(self, variant=100, mod="mutateNC_c2a_1", alt=None, values=(2., 3., 1.99, 3.), parent=4):
        return [mod, variant, alt or ("A" + self.ref[1:]).lower(), parent, *values]

    def original(self, parent=4, gene="AT1G00004", split="train", ref=None):
        return {"variant_id": parent, "parent_id": parent, "source_gene": gene,
                "split": split, "split_group_id": base.sha256(str(parent)),
                "ref_sequence": ref or self.ref, "alt_sequence": "T" * 15 + "A",
                "source_species": "arabidopsis", "host_species": "arabidopsis", "unit": "log2_activity",
                "ref_activity_35S": 2., "ref_activity_pTRP1": 3.,
                "alt_activity_35S": 2.5, "alt_activity_pTRP1": 3.5, "delta_35S": .5, "delta_pTRP1": .5}

    def write_inputs(self):
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.title = base.S3
        sheet.append([*base.S3_FIELDS, "S3_activity_35S", "S3_activity_pTRP1"])
        for row in self.sources:
            sheet.append(row)
        sheet = book.create_sheet(base.S4)
        sheet.append(base.S4_FIELDS)
        for row in self.edits:
            sheet.append(row)
        sheet.cell(row=100, column=1).number_format = "0"
        book.save(self.workbook)
        book.close()
        self.gatc.write_text("".join(json.dumps(row) + "\n" for row in self.originals))
        self.metadata.write_text(json.dumps({
            "source": {"workbook_sha256": base.file_sha256(self.workbook), "doi": base.DOI,
                       "license_url": base.LICENSE_URL, "source_species": "Arabidopsis thaliana",
                       "host_species": "Arabidopsis thaliana"},
            "outputs": {"records.jsonl": {"sha256": base.file_sha256(self.gatc)}},
            "totals": {"records": len(self.originals)},
            "splits": {split: {"records": sum(row["split"] == split for row in self.originals)} for split in base.SPLITS},
        }))

    def prepare(self):
        return challenge.prepare_challenge(self.workbook, self.gatc, self.output, self.report)

    def read(self):
        return [json.loads(line) for line in (self.output / "records.jsonl").read_text().splitlines()]

    def test_s4_only_negative_nearzero_and_zero_motif_changes_retained(self):
        self.edits += [self.edit(101, "mutateNC_c2a_7", self.ref[:6] + "A" + self.ref[7:], (2, 3, 2.1, 2.8)),
                       self.edit(102, "mutateNC_c2_1", self.ref[1:], (2, 3, 2, 3)),
                       self.edit(103, "delete_1_10", self.ref[10:], (2, 3, 1, 4))]
        self.write_inputs()
        metadata = self.prepare()
        rows = self.read()
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(rows[0]["delta_35S"], -.01)
        self.assertEqual(rows[0]["delta_pTRP1"], 0)
        self.assertTrue(rows[0]["zero_net_motif_change"])
        self.assertLess(rows[1]["delta_gatc_motif_count"], 0)
        self.assertGreater(rows[1]["delta_35S"], 0)
        self.assertEqual(rows[2]["delta_35S"], 0)
        self.assertEqual(rows[0]["ref_sequence"], self.ref)
        self.assertEqual(rows[0]["split_group_id"], self.originals[0]["split_group_id"])
        self.assertEqual(rows[0]["original_gatc_split"], "train")
        self.assertFalse(rows[0]["challenge_training_allowed"])
        self.assertEqual(metadata["status"], "prepared_reserved_not_evaluated")
        self.assertFalse(metadata["inference_performed"])
        self.assertFalse(metadata["method"]["s3_activities_used"])
        self.assertEqual(self.report.read_bytes(), (self.output / "metadata.json").read_bytes())
        self.sources[0][4:] = [-3e12, 7e12]
        self.write_inputs()
        gatc = challenge.load_gatc(self.gatc, self.metadata, base.file_sha256(self.workbook))
        self.assertEqual(challenge.read_challenge(self.workbook, gatc)[0], rows)

    def test_incomplete_rows_and_parents_are_audited_not_imputed(self):
        for i, token in enumerate((None, "NA", "NaN", "inf")):
            for column in range(4):
                values = [2, 3, 2.1, 3.1]
                values[column] = token
                self.edits.append(self.edit(200 + i * 4 + column, values=values))
        self.sources.append([9, "A" * 16, "AT1G00009", "TSS+1:TSS+16", 500, 600])
        self.edits.append(self.edit(300, "mutateNC_a2c_1", "C" + "A" * 15, (2, None, 2.1, None), 9))
        self.write_inputs()
        metadata = self.prepare()
        self.assertEqual(metadata["totals"]["records"], 1)
        self.assertEqual(metadata["selection_counts"]["incomplete_two_backbone_rows"], 17)
        parent = metadata["parent_audit"][1]
        self.assertEqual(parent["original_gatc_split"], "absent")
        self.assertEqual(parent["complete_rows"], 0)

    def test_original_val_test_and_absent_metadata_never_reassigned(self):
        for split in ("val", "test"):
            with self.subTest(split=split):
                self.originals[0]["split"] = split
                self.write_inputs()
                gatc = challenge.load_gatc(self.gatc, self.metadata, base.file_sha256(self.workbook))
                row = challenge.read_challenge(self.workbook, gatc)[0][0]
                self.assertEqual(row["split"], split)
                self.assertEqual(row["original_gatc_split"], split)
                self.assertEqual(row["split_group_id"], self.originals[0]["split_group_id"])
        self.sources.append([9, "A" * 16, "AT1G00009", "TSS+1:TSS+16", 5, 6])
        self.edits.append(self.edit(200, "mutateNC_a2c_1", "C" + "A" * 15, parent=9))
        self.write_inputs()
        metadata = self.prepare()
        row = self.read()[1]
        self.assertEqual(row["split"], "absent")
        self.assertIsNone(row["split_group_id"])
        self.assertEqual(metadata["original_gatc_strata"]["absent"]["records"], 1)

    def test_invalid_edits_joins_sequences_and_baselines_fail_before_writing(self):
        bad_rows = [self.edit(mod="mutateNC_c2c_1", alt=self.ref), self.edit(mod="mutateNC_c2a_2"),
                    self.edit(mod="mutateNC_c2a_01"), self.edit(mod="delete_2_11", alt=self.ref[:1] + self.ref[11:]),
                    self.edit(mod="delete_1_9", alt=self.ref[9:]), self.edit(mod="unknown"),
                    self.edit(alt="ACGTN"), self.edit(parent="04"), self.edit(parent=99),
                    self.edit(values=(2.1, 3, 2, 3)), self.edit(variant=4), self.edit(values=(2, 3, "bad", 3))]
        for bad in bad_rows:
            with self.subTest(row=bad):
                self.edits = [bad]
                self.write_inputs()
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assertFalse(self.output.exists())
                self.assertFalse(self.report.exists())

    def test_duplicate_id_missing_headers_and_no_complete_pairs_fail(self):
        for edits in ([self.edit(), self.edit()], [self.edit(values=(2, None, 2, None))]):
            self.edits = edits
            self.write_inputs()
            with self.assertRaises(ValueError):
                self.prepare()
        self.edits = [self.edit()]
        self.sources.append(copy.deepcopy(self.sources[0]))
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "Duplicate S3"):
            self.prepare()
        self.sources.pop()
        self.write_inputs()
        book = openpyxl.load_workbook(self.workbook)
        book[base.S4]["E1"] = "wrong_baseline"
        book.save(self.workbook)
        book.close()
        metadata = json.loads(self.metadata.read_text())
        metadata["source"]["workbook_sha256"] = base.file_sha256(self.workbook)
        self.metadata.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "headers"):
            self.prepare()

    def test_original_gene_parent_cross_role_leakage_and_hash_drift_rejected(self):
        self.originals.append({**self.originals[0], "variant_id": 99, "split": "test"})
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "crosses groups"):
            self.prepare()
        for shared in ("gene", "cross_role_sequence"):
            self.originals = [self.original()]
            second = self.original(parent=9, gene="AT1G00009", split="test", ref="A" * 16)
            second["alt_sequence"] = "C" * 16
            if shared == "gene":
                second["source_gene"] = self.originals[0]["source_gene"]
            else:
                second["alt_sequence"] = self.originals[0]["ref_sequence"]
            self.originals.append(second)
            self.write_inputs()
            with self.assertRaisesRegex(ValueError, "crosses groups"):
                self.prepare()
        self.originals = [self.original()]
        self.write_inputs()
        self.gatc.write_text(self.gatc.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.prepare()

    def test_nonfinite_delta_from_finite_activities_rejected(self):
        self.originals[0].update(ref_activity_35S=-1e308, alt_activity_35S=-1e308, delta_35S=0.)
        self.edits = [self.edit(values=(-1e308, 3, 1e308, 3))]
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "Nonfinite matched saturation delta"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_input_change_detected_before_output_creation(self):
        read_challenge = challenge.read_challenge
        def changed(*args):
            result = read_challenge(*args)
            self.metadata.write_text(self.metadata.read_text() + "\n")
            return result
        with patch.object(challenge, "read_challenge", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Input changed"):
                self.prepare()
        self.assertFalse(self.output.exists())

    def test_gatc_and_empty_control_excluded_by_design_not_effect(self):
        self.edits.extend([
            ["add_1", 4, self.originals[0]["alt_sequence"], 4, 2, 3, 2.5, 3.5],
            [challenge.EMPTY_CONTROL, None, "", 12001, 4, 3, 4, 3]])
        self.write_inputs()
        metadata = self.prepare()
        self.assertEqual(metadata["totals"]["records"], 1)
        self.assertEqual(metadata["selection_counts"]["excluded_gatc_design_rows"], 1)
        self.assertEqual(metadata["selection_counts"]["excluded_no_insertion_control_rows"], 1)

    def test_exact_sequence_overlap_is_annotated_not_filtered(self):
        self.originals[0]["alt_sequence"] = "A" + self.ref[1:]
        self.write_inputs()
        metadata = self.prepare()
        row = self.read()[0]
        self.assertEqual(row["gatc_alt_sequence_overlap_splits"], ["train"])
        self.assertEqual(row["gatc_pair_overlap_splits"], ["train"])
        self.assertEqual(metadata["totals"]["records"], 1)

    def test_overlapping_and_legacy_motif_counts_are_explicit(self):
        self.ref = "CGGATCCAGATCCG"
        self.sources[0][1] = self.ref
        self.originals = [self.original()]
        self.edits = [self.edit(mod="mutateNC_c2a_12", alt=self.ref[:11] + "A" + self.ref[12:])]
        self.write_inputs()
        self.prepare()
        row = self.read()[0]
        self.assertEqual(row["ref_gatc_motif_count"], 1)
        self.assertEqual(row["ref_gatc_motif_count_overlapping"], 2)
        self.assertTrue(row["zero_net_motif_change"])
        self.assertFalse(row["zero_net_motif_change_overlapping"])
        self.assertEqual(row["delta_gatc_motif_count_overlapping"], -1)

    def test_refuse_overwrite_reserved_paths_and_symlinks(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.output.rmdir()
        self.report.symlink_to(self.root / "absent")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.report.unlink()
        self.report = self.output / "records.jsonl"
        with self.assertRaises(ValueError):
            self.prepare()

    def test_cli_requires_no_torch_and_records_provenance(self):
        wrapper = (
            "import runpy, sys; from pathlib import Path; "
            "sys.argv = sys.argv[1:]; "
            "sys.path.insert(0, str(Path(sys.argv[0]).parent)); "
            "runpy.run_path(sys.argv[0], run_name='__main__'); "
            "assert 'torch' not in sys.modules, 'Challenge CLI imported torch'"
        )
        completed = subprocess.run([sys.executable, "-c", wrapper, str(MODULE), "--workbook", str(self.workbook),
                                    "--gatc-records", str(self.gatc), "--output", str(self.output),
                                    "--report", str(self.report)], capture_output=True, text=True,
                                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        metadata = json.loads(self.report.read_text())
        self.assertEqual(metadata["inputs"]["gatc_records"]["sha256"], base.file_sha256(self.gatc))
        self.assertEqual(metadata["method"]["script_sha256"], base.file_sha256(MODULE))
        self.assertEqual(metadata["source"]["license_url"], base.LICENSE_URL)
        self.assertFalse(metadata["evaluation_completed"])
        self.assertEqual(metadata["frozen_training_protocol"]["early_stopping_patience"], 4)


if __name__ == "__main__":
    unittest.main()
