"""Focused numerical and input-gating checks for the isolated rice diagnostic."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "research/phytoadapt/audit_rice_replicates.py"
SPEC = importlib.util.spec_from_file_location("audit_rice_replicates", MODULE_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class NumericalTests(unittest.TestCase):
    def test_tied_pearson_spearman(self):
        pairs = np.array([[1, 1], [1, 2], [2, 2], [3, 3]], dtype=float)
        metrics = AUDIT.replicate_agreement(pairs)
        self.assertAlmostEqual(metrics["pearson"], 2 / np.sqrt(5.5))
        self.assertAlmostEqual(metrics["spearman"], 5 / 6)
        np.testing.assert_array_equal(AUDIT.average_ranks(pairs[:, 0]), [1.5, 1.5, 3, 4])

    def test_zero_sign_is_explicit_and_directional_subset_separate(self):
        pairs = np.array([[0, 0], [0, 1], [1, 1], [-1, 1], [1, -1]], dtype=float)
        metrics = AUDIT.replicate_agreement(pairs)
        self.assertEqual(metrics["sign_agreement"], 2 / 5)
        self.assertEqual(metrics["nonzero_sign_agreement"], 1 / 3)
        self.assertEqual(metrics["n_both_nonzero"], 3)
        self.assertEqual(metrics["n_both_zero"], 1)
        self.assertEqual(metrics["n_exactly_one_zero"], 1)

    def test_disagreement_and_descriptive_variance_not_se(self):
        metrics = AUDIT.replicate_agreement(np.array([[1., 3.], [2., 0.]]))
        self.assertEqual(metrics["replicate_disagreement_mse"], 4)
        self.assertEqual(metrics["descriptive_noise_mse"], 2)
        self.assertEqual(metrics["replicate_disagreement_mae"], 2)
        self.assertEqual(metrics["replicate_1_minus_2_mean"], 0)

    def test_train_only_baseline_and_negative_r2(self):
        result = AUDIT.condition_mean_baseline(np.array([1., 3.]), np.array([4., 6.]))
        self.assertEqual(result["fitted_constant"], 2)
        self.assertEqual(result["train_condition_mean"], {"n_genes": 2, "mse": 10, "mae": 3, "r2": -9})
        self.assertEqual(result["zero"], {"n_genes": 2, "mse": 26, "mae": 5, "r2": -25})
        self.assertEqual(result["mse_improvement_vs_zero"], 16)
        self.assertAlmostEqual(result["relative_mse_reduction_vs_zero"], 1 - 10 / 26)
        changed = AUDIT.condition_mean_baseline(np.array([1., 3.]), np.array([100., 900.]))
        self.assertEqual(changed["fitted_constant"], 2)

    def test_empty_and_constant_metrics_are_null_not_fabricated(self):
        for pairs in (np.empty((0, 2)), np.array([[1., 2.]]), np.array([[1., 2.], [1., 3.]])):
            result = AUDIT.replicate_agreement(pairs)
            self.assertIsNone(result["pearson"])
            self.assertIsNone(result["spearman"])
            json.dumps(result, allow_nan=False)
        self.assertIsNone(AUDIT.prediction_metrics(np.zeros(2), 0)["r2"])
        self.assertIsNone(AUDIT.prediction_metrics(np.full(100, 0.1), 0)["r2"])
        decimal_constant = np.column_stack((np.full(100, 0.1), np.arange(100)))
        self.assertIsNone(AUDIT.replicate_agreement(decimal_constant)["pearson"])
        no_train = AUDIT.condition_mean_baseline(np.array([]), np.array([4., 6.]))
        self.assertIsNone(no_train["fitted_constant"])
        self.assertIsNone(no_train["train_condition_mean"])
        self.assertEqual(no_train["zero"]["mse"], 26)
        no_val = AUDIT.condition_mean_baseline(np.array([1.]), np.array([]))
        self.assertIsNone(no_val["train_condition_mean"]["mse"])
        self.assertIsNone(no_val["relative_mse_reduction_vs_zero"])
        zero = AUDIT.condition_mean_baseline(np.array([1.]), np.zeros(2))
        self.assertIsNone(zero["relative_mse_reduction_vs_zero"])


class InputAndMaskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.contrasts = self.root / "contrasts.npz"
        self.genes = self.root / "genes.jsonl"
        self.mapping = self.root / "mapping.json"
        self.report = self.root / "reproducibility.json"
        genes = [f"Os01g{i:07d}" for i in range(6)]
        base = np.array([[0., 2.], [2., 4.], [3., 5.], [5., 7.], [1e6, np.nan], [np.nan, 1e6]])
        delta = np.repeat(base[:, None, :], 4, axis=1)
        observed = np.isfinite(delta)
        complete = observed.all(axis=2)
        mean, variance = np.full((6, 4), np.nan), np.full((6, 4), np.nan)
        mean[complete] = delta[complete].mean(axis=1)
        variance[complete] = delta[complete].var(axis=1, ddof=1)
        self.arrays = {
            "gene_ids": np.array(genes), "gene_keys": np.array(["rice|" + g for g in genes]),
            "splits": np.array(["train", "train", "val", "val", "train", "val"]),
            "conditions": np.array(AUDIT.CONDITIONS), "count_feature_indices": np.arange(6),
            "treatment_samples": np.array([[f"t{c}a", f"t{c}b"] for c in range(4)]),
            "control_samples": np.array([["water1", "water2"]] * 4),
            "batches": np.array([["1", "2"]] * 4),
            "replicate_delta": delta, "replicate_observed": observed,
            "summary_observed": complete, "mean_delta": mean,
            "replicate_variance": variance, "observed_replicates": observed.sum(axis=2),
            "functional_mask": np.zeros((6, 4), dtype=bool),
        }
        self.rows = [{
            "output_gene_index": i, "gene_id": gene, "gene_key": "rice|" + gene,
            "species": "rice", "split": str(self.arrays["splits"][i]), "count_feature_index": i,
            "reference_gene_id": gene, "reference_assembly": "IRGSP-1.0",
            "functional_mask": False, "family_ids": [], "protein_sha256s": [], "dna_rc_sha256s": [],
        } for i, gene in enumerate(genes)]
        self.preparation = {
            "status": "development_batch_matched_pseudobulk_targets_prepared",
            "biological_replicates_per_condition": 2, "samples": 10, "nuclei": 100,
            "scope": {"development_only": True, "functional_labels_created": 0,
                      "deg_labels_created": 0, "genotype": "Nipponbare", "tissue": "developing leaf"},
            "split": {"partition_reassignment": False, "gene_counts": {"train": 3, "val": 3}},
            "mapping": {"admitted_genes": 6},
            "pairs": [[{
                "condition": condition, "replicate": r + 1,
                "batch": str(self.arrays["batches"][c, r]),
                "treatment_sample": str(self.arrays["treatment_samples"][c, r]),
                "control_sample": str(self.arrays["control_samples"][c, r]),
                "genotype": "Nipponbare", "tissue": "developing leaf",
            } for r in range(2)] for c, condition in enumerate(AUDIT.CONDITIONS)],
        }

    def write_inputs(self):
        np.savez_compressed(self.contrasts, **self.arrays)
        self.genes.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        self.preparation["outputs"] = {
            path.name: {"sha256": AUDIT.file_sha256(path)} for path in (self.contrasts, self.genes)
        }
        self.mapping.write_text(json.dumps(self.preparation), encoding="utf-8")

    def run_audit(self):
        self.write_inputs()
        return AUDIT.audit(self.contrasts, self.genes, self.mapping, self.report)

    def test_complete_masks_only_and_same_validation_population(self):
        result = self.run_audit()
        for condition in result["conditions"].values():
            agreement = condition["replicate_agreement"]
            self.assertEqual(agreement["train"]["n_complete_genes"], 2)
            self.assertEqual(agreement["val"]["n_complete_genes"], 2)
            self.assertEqual(agreement["joint"]["n_complete_genes"], 4)
            self.assertEqual(agreement["joint"]["n_incomplete_genes"], 2)
            self.assertEqual(agreement["joint"]["replicate_disagreement_mse"], 4)
            baseline = condition["condition_mean_baseline"]
            self.assertEqual(baseline["fitted_constant"], 2)
            self.assertEqual(baseline["fit_gene_count"], 2)
            self.assertEqual(baseline["validation_gene_count"], 2)
            self.assertEqual(baseline["train_condition_mean"]["mse"], 10)
            self.assertEqual(baseline["validation_replicate_disagreement_mse"], 4)
        self.assertEqual(json.loads(self.report.read_text()), result)
        self.assertNotIn(str(self.root), self.report.read_text())
        self.assertFalse(result["scope"]["confidence_intervals"])
        self.assertFalse(result["scope"]["external_performance_claim"])
        self.assertEqual(result["scope"]["biological_replicates_per_condition"], 2)
        self.assertEqual(result["scope"]["functional_labels_created"], 0)

    def test_gene_alignment_and_exact_identity_fail_closed(self):
        self.rows[0]["gene_id"] = self.rows[0]["gene_id"].lower()
        with self.assertRaisesRegex(ValueError, "identity/order/frozen split"):
            self.run_audit()
        self.assertFalse(self.report.exists())

    def test_gene_order_and_frozen_split_cannot_change(self):
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaisesRegex(ValueError, "identity/order/frozen split"):
            self.run_audit()
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        self.rows[0]["split"] = "val"
        with self.assertRaisesRegex(ValueError, "identity/order/frozen split"):
            self.run_audit()

    def test_actual_test_partition_forbidden(self):
        self.arrays["splits"][0] = "test"
        with self.assertRaisesRegex(ValueError, "no test"):
            self.run_audit()

    def test_active_functional_masks_forbidden(self):
        self.arrays["functional_mask"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "functional"):
            self.run_audit()
        self.arrays["functional_mask"][:] = False
        self.rows[0]["functional_mask"] = True
        with self.assertRaisesRegex(ValueError, "functional"):
            self.run_audit()

    def test_group_overlap_rejected_without_family_completeness_claim(self):
        for key in ("protein_sha256s", "dna_rc_sha256s", "family_ids"):
            with self.subTest(key=key):
                self.rows[0][key] = self.rows[2][key] = ["shared"]
                with self.assertRaisesRegex(ValueError, "train/val overlap"):
                    self.run_audit()
                self.rows[0][key] = self.rows[2][key] = []

    def test_mask_finiteness_and_stored_summaries_verified(self):
        mutations = [
            ("replicate_delta", (0, 0, 0), np.nan),
            ("replicate_delta", (4, 0, 1), 0),
            ("summary_observed", (4, 0), True),
            ("observed_replicates", (0, 0), 1),
            ("mean_delta", (0, 0), 5),
            ("replicate_variance", (0, 0), 0.5),
        ]
        for key, index, value in mutations:
            with self.subTest(key=key, index=index):
                original = self.arrays[key][index]
                self.arrays[key][index] = value
                with self.assertRaises(ValueError):
                    self.run_audit()
                self.arrays[key][index] = original

    def test_preparation_hashes_required(self):
        self.write_inputs()
        self.genes.write_text(self.genes.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            AUDIT.audit(self.contrasts, self.genes, self.mapping, self.report)
        self.assertFalse(self.report.exists())

    def test_pairing_provenance_required(self):
        self.preparation["pairs"][0][0]["control_sample"] = "different_water"
        with self.assertRaisesRegex(ValueError, "pairing provenance"):
            self.run_audit()

    def test_existing_report_is_never_overwritten(self):
        self.report.write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_audit()
        self.assertEqual(self.report.read_text(), "preserve")

    def test_cli_writes_finite_report(self):
        self.write_inputs()
        process = subprocess.run([
            sys.executable, "-B", str(MODULE_PATH), "--contrasts", str(self.contrasts),
            "--genes", str(self.genes), "--mapping-report", str(self.mapping), "--report", str(self.report),
        ], capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        summary = json.loads(process.stdout)
        self.assertEqual(summary["gene_counts"], {"train": 3, "val": 3})
        self.assertNotIn("NaN", self.report.read_text())
        self.assertNotIn("Infinity", self.report.read_text())


if __name__ == "__main__":
    unittest.main()
