import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "research/phytoadapt/reporter_merge.py"
SPEC = importlib.util.spec_from_file_location("reporter_merge", SCRIPT)
merge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(merge)


class ReporterMergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.scratch, self.pretrained = self.root / "scratch", self.root / "pretrained"
        self.records, self.output = self.root / "records.jsonl", self.root / "merged"
        rows = []
        for index, (split, sequence) in enumerate(zip(("train", "val", "test"), ("AAAA", "CCCC", "GGGG")), 1):
            rows.append({"variant_id": index, "parent_id": index, "source_gene": f"AT1G{index:05}",
                         "split": split, "ref_sequence": sequence, "alt_sequence": sequence + "T",
                         "delta_35S": .5, "delta_pTRP1": -.25})
        self.records.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.common = {**merge.POLICY, "records_sha256": merge.digest(self.records.read_bytes()),
                       "training": {"epochs": 3, "patience": 2, "batch_size": 64, "learning_rate": .0001, "seed": 42},
                       "audit": {"passed": True, "rows": 3, "source_genes": 3, "interpretation": "same_study"},
                       "split_sizes": {"train": 1, "val": 1, "test": 1}}
        for directory, initialization in ((self.scratch, merge.SCRATCH), (self.pretrained, merge.PRETRAINED)):
            directory.mkdir()
            metric = {target: {"n_variants": 1, "mse": .2} for target in merge.COLUMNS[3:5]}
            summary = {**copy.deepcopy(self.common), "worker_sha256": ("a" if initialization == merge.SCRATCH else "b") * 64,
                       "pretraining_checkpoint_sha256": ("c" if initialization == merge.SCRATCH else "d") * 64}
            self.write_json(directory / "training_manifest.json", summary)
            summary["models"] = {name: {"test": copy.deepcopy(metric)} for name in (*merge.BASELINES, initialization)}
            summary["models"][initialization].update({"best_epoch": 1, "completed_epochs": 2, "validation_mse": .2,
                                                     "pretraining_epoch": None if initialization == merge.SCRATCH else 6})
            self.write_json(directory / "results.json", summary)
            (directory / initialization).mkdir()
            self.write_json(directory / initialization / "history.json", [
                {"epoch": 1, "train_gene_balanced_huber": .3, "val_gene_balanced_mse": .2},
                {"epoch": 2, "train_gene_balanced_huber": .2, "val_gene_balanced_mse": .4}])
            (directory / initialization / "best.pt").write_bytes(b"must not be read or copied")
            with (directory / "test_predictions.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(merge.COLUMNS)
                for name in summary["models"]:
                    writer.writerow([3, "AT1G00003", name, .5, -.25, .4, -.2])

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value))

    def change(self, directory, filename, mutate):
        path = directory / filename
        value = json.loads(path.read_text())
        mutate(value)
        self.write_json(path, value)

    def run_merge(self):
        return merge.merge_runs(self.scratch, self.pretrained, self.records, self.output)

    def test_merge_preserves_epochs_predictions_histories_and_provenance(self):
        original = {path: path.read_bytes() for directory in (self.scratch, self.pretrained) for path in directory.rglob("*") if path.is_file()}
        provenance = self.run_merge()
        result = json.loads((self.output / "results.json").read_text())
        self.assertEqual(set(result["models"]), {*merge.BASELINES, merge.SCRATCH, merge.PRETRAINED})
        self.assertFalse(result["merge_model_selection"])
        self.assertTrue(result["analysis_only"])
        self.assertNotIn("pretraining_checkpoint_sha256", result)
        with (self.output / "test_predictions.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)
        self.assertFalse(list(self.output.rglob("*.pt")))
        for directory, initialization in ((self.scratch, merge.SCRATCH), (self.pretrained, merge.PRETRAINED)):
            self.assertEqual(json.loads((directory / initialization / "history.json").read_text()),
                             json.loads((self.output / initialization / "history.json").read_text()))
            self.assertEqual(result["models"][initialization]["best_epoch"], 1)
        self.assertNotEqual(provenance["inputs"][0]["pretraining_checkpoint_sha256"], provenance["inputs"][1]["pretraining_checkpoint_sha256"])
        for item in provenance["outputs"]:
            path = self.output / item["model"] / item["name"] if item["model"] else self.output / item["name"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["sha256"])
        self.assertEqual(original, {path: path.read_bytes() for path in original})

    def test_cross_run_training_hash_audit_and_policy_must_match(self):
        for key, value in (("training", {**self.common["training"], "batch_size": 32}),
                           ("records_sha256", "f" * 64), ("audit", {**self.common["audit"], "source_genes": 2}),
                           ("metric_weighting", "pooled"), ("split_sizes", {"train": 2, "val": 1, "test": 1})):
            with self.subTest(key=key):
                originals = {name: (self.pretrained / name).read_bytes() for name in ("results.json", "training_manifest.json")}
                for name in originals:
                    self.change(self.pretrained, name, lambda data: data.update({key: value}))
                with self.assertRaises(ValueError):
                    self.run_merge()
                self.assertFalse(self.output.exists())
                for name, content in originals.items():
                    (self.pretrained / name).write_bytes(content)

    def test_predictions_must_be_unique_complete_finite_and_baselines_identical(self):
        path = self.pretrained / "test_predictions.csv"
        original = path.read_text()
        for changed in (original + original.splitlines()[1] + "\n",
                        "\n".join(original.splitlines()[:-1]) + "\n",
                        original.replace("0.4,-0.2", "nan,-0.2", 1),
                        original.replace("0.4,-0.2", "0.41,-0.2", 1),
                        original.replace("0.5,-0.25", "0.6,-0.25"),
                        original.replace("AT1G00003", "AT1G00004")):
            with self.subTest(changed=changed[:100]):
                path.write_text(changed)
                with self.assertRaises(ValueError):
                    self.run_merge()
                self.assertFalse(self.output.exists())
        path.write_text(original)

    def test_baseline_summaries_cannot_be_silently_chosen(self):
        self.change(self.pretrained, "results.json", lambda data: data["models"][merge.BASELINES[0]]["test"]["delta_35S"].update(mse=.3))
        with self.assertRaisesRegex(ValueError, "baseline summaries"):
            self.run_merge()

    def test_incomplete_manifest_or_history_rejected(self):
        self.change(self.pretrained, "training_manifest.json", lambda data: data["training"].update(batch_size=1))
        with self.assertRaisesRegex(ValueError, "Manifest/result mismatch"):
            self.run_merge()
        self.change(self.pretrained, "training_manifest.json", lambda data: data["training"].update(batch_size=64))
        self.change(self.pretrained, f"{merge.PRETRAINED}/history.json", lambda history: history.pop())
        with self.assertRaisesRegex(ValueError, "Incomplete history"):
            self.run_merge()
        self.assertFalse(self.output.exists())

    def test_missing_completed_export_rejected(self):
        (self.pretrained / "results.json").rename(self.pretrained / "partial_results.json")
        with self.assertRaises(FileNotFoundError):
            self.run_merge()
        self.assertFalse(self.output.exists())

    def test_does_not_reselect_epoch_and_accepts_reordered_predictions(self):
        self.change(self.scratch, f"{merge.SCRATCH}/history.json",
                    lambda history: history[1].update(val_gene_balanced_mse=.1999999))
        path = self.pretrained / "test_predictions.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
        self.run_merge()
        result = json.loads((self.output / "results.json").read_text())
        self.assertEqual(result["models"][merge.SCRATCH]["best_epoch"], 1)

    def test_additional_initialization_is_not_silently_dropped(self):
        self.change(self.scratch, "results.json", lambda data: data["models"].update({merge.PRETRAINED: {}}))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.run_merge()

    def test_active_writer_detected_before_output_creation(self):
        audit = merge.audit_prepared
        def change_after_read(*args):
            result = audit(*args)
            self.change(self.scratch, "results.json", lambda data: data.update(elapsed_seconds=123))
            return result
        with patch.object(merge, "audit_prepared", side_effect=change_after_read):
            with self.assertRaisesRegex(ValueError, "changed during merge"):
                self.run_merge()
        self.assertFalse(self.output.exists())

    def test_nonfinite_and_duplicate_json_rejected(self):
        for content in ('{"x":NaN}', '{"x":1e999}', '{"x":1,"x":2}'):
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    merge.parse_json(content)

    def test_actual_records_hash_and_cross_split_overlap_checked(self):
        self.records.write_text(self.records.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "records hash"):
            self.run_merge()
        rows = [json.loads(line) for line in self.records.read_text().splitlines() if line]
        rows[0]["alt_sequence"] = rows[2]["ref_sequence"]
        self.records.write_text("".join(json.dumps(row) + "\n" for row in rows))
        new_hash = merge.digest(self.records.read_bytes())
        for directory in (self.scratch, self.pretrained):
            for name in ("results.json", "training_manifest.json"):
                self.change(directory, name, lambda data: data.update(records_sha256=new_hash))
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            self.run_merge()

    def test_overwrite_and_dangling_symlink_refused(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_merge()
        self.output.rmdir()
        self.output.symlink_to(self.root / "absent")
        with self.assertRaises(FileExistsError):
            self.run_merge()

    def test_public_paths_are_basenames_and_cli_is_stdlib_only(self):
        def add_paths(data):
            data["models"][merge.SCRATCH]["source_manifest"] = {
                "records_sha256": self.common["records_sha256"], "training": self.common["training"],
                "checkpoint_path": "/private/source/run/best.pt", "recovery": "Read /private/log/run.log",
                "records_path": "research/data/private/records.jsonl",
                "output_directory": "C:\\private\\exports\\run",
                "doi": "10.1038/s41588-024-01907-3", "url": "https://example.org/paper"}
        self.change(self.scratch, "results.json", add_paths)
        command = [sys.executable, "-S", str(SCRIPT), "--scratch", str(self.scratch), "--pretrained", str(self.pretrained),
                   "--records", str(self.records), "--output", str(self.output)]
        completed = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for path in self.output.rglob("*.json"):
            self.assertNotIn(str(self.root), path.read_text())
            self.assertNotIn("/private/", path.read_text())
        model = json.loads((self.output / "results.json").read_text())["models"][merge.SCRATCH]
        self.assertEqual(model["source_manifest"]["checkpoint_path"], "best.pt")
        self.assertEqual(model["source_manifest"]["records_path"], "records.jsonl")
        self.assertEqual(model["source_manifest"]["output_directory"], "run")
        self.assertEqual(model["source_manifest"]["url"], "https://example.org/paper")
        self.assertEqual(model["source_manifest"]["doi"], "10.1038/s41588-024-01907-3")


if __name__ == "__main__":
    unittest.main()
