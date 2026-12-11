import copy
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "research/phytoadapt/prepare_rice_contrasts.py"
SPEC = importlib.util.spec_from_file_location("prepare_rice_contrasts", MODULE_PATH)
rice = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rice)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def corpus_row(gene, split="train", protein="MACDE", family="", dna=""):
    return {
        "record_id": "record|" + gene, "gene_id": gene, "gene_key": "rice|" + gene,
        "species": "rice", "source": "fixture", "split": split, "original_split": split,
        "sequence": dna, "protein_sequence": protein, "family_id": family,
        "family_ids": [family] if family else [], "functional_mask": False,
    }


class RiceContrastsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.paths = {key: self.root / name for key, name in {
            "counts": "sample_counts.npz", "counts_report": "counts.json",
            "corpus": "quality.jsonl", "quality_report": "quality.json",
            "legacy_records": "legacy.jsonl", "reference_fasta": "rice_pep.fa.gz",
            "sample_registry": "registry.json", "output": "output", "report": "mapping.json",
        }.items()}
        self.genes = ["OsA", "OsB", "OsTest", "OsQuarantine", "Mt-A", "LOC_OsA", "OsA.1", "OsMismatch", "OsNoCorpus", "OsNoRef", "osblocked"]
        self.samples = [f"S{i}" for i in range(11)]
        self.counts = np.arange(1, len(self.genes) * 11 + 1, dtype=np.int64).reshape(-1, 11)
        self.observed = np.ones(self.counts.shape, dtype=bool)
        self.counts[0, 3] = 0
        self.observed[1, 4] = False
        self.counts[1, 4] = 0
        self.counts[4] = 100000
        self.corpus = [
            corpus_row("OsA", protein="MACDE", family="FA", dna="AAAACG"),
            corpus_row("OsB", split="val", protein="MKKKK", family="FB", dna="CCGGAT"),
            corpus_row("OsQuarantine", protein="MTTTT"),
            corpus_row("OsMismatch", protein="MYYYY"),
            corpus_row("OsNoRef", protein="MWWWW"),
            corpus_row("osblocked", protein="MSSSS"),
        ]
        self.legacy = [
            corpus_row("OsTest", split="test"),
            corpus_row("OsQuarantine", split="quarantine"),
            corpus_row("OSBLOCKED", split="quarantine"),
        ]
        self.reference = {
            "OsA": "MACDE", "OsB": "MKKKK", "OsTest": "MHHHH", "OsQuarantine": "MTTTT",
            "OsMismatch": "MFFFF", "OsNoCorpus": "MGGGG", "osblocked": "MSSSS",
        }
        schedule = [
            ("water", 1, "1"), ("water", 2, "2"), ("water", 3, "3"),
            ("mild_drought", 1, "1"), ("mild_drought", 2, "2"),
            ("moderate_drought", 1, "2"), ("moderate_drought", 2, "3"),
            ("mild_salt", 1, "2"), ("mild_salt", 2, "3"),
            ("moderate_salt", 1, "2"), ("moderate_salt", 2, "3"),
        ]
        doses = {value: key for key, value in rice.TREATMENTS.items()}
        self.metadata, source_samples = [], []
        for sample, (condition, replicate, batch) in zip(self.samples, schedule):
            treatment = doses[condition]
            title = "Rice leaf, " + treatment.partition(";")[0].lower() + f", rep {replicate}"
            characteristics = ["tissue: Developing third leaf, ~6cm", "cultivar: Nipponbare",
                               "treatment: " + treatment, "batch: " + batch]
            self.metadata.append({"sample": sample, "title": title, "characteristics": characteristics, "cells": 100})
            source_samples.append({"accession": sample, "title": title, "characteristics": list(characteristics),
                                   "processing": ["Assembly: IRGSP1.0"]})
        self.registry = {"resources": [{"id": "fixture"}], "samples": source_samples}
        self.flush()

    def flush(self):
        np.savez_compressed(self.paths["counts"], gene_ids=np.asarray(self.genes), samples=np.asarray(self.samples),
                            counts=self.counts, gene_observed=self.observed)
        for i, row in enumerate(self.metadata):
            row.update(genes=int(self.observed[:, i].sum()), total_counts=int(self.counts[:, i].sum()))
        self.audit = {
            "status": "raw_counts_verified_not_yet_admitted", "samples": self.metadata,
            "union_genes": len(self.genes), "matrix_shape": list(self.counts.shape),
            "cells": 1100, "replicates": 11, "aggregation": "whole_sample_pseudobulk_without_cell_type_claim",
            "absence_is_missing_feature": True, "functional_labels_created": 0,
        }
        write_json(self.paths["counts_report"], self.audit)
        write_json(self.paths["sample_registry"], self.registry)
        write_jsonl(self.paths["corpus"], self.corpus)
        write_jsonl(self.paths["legacy_records"], self.legacy)
        write_json(self.paths["quality_report"], {
            "status": "development_sequence_quality_filter", "partition_reassignment": False,
            "output_sha256": hashlib.sha256(self.paths["corpus"].read_bytes()).hexdigest(),
            "retained_rows": len(self.corpus),
        })
        with gzip.open(self.paths["reference_fasta"], "wt") as handle:
            for gene, protein in self.reference.items():
                handle.write(f">{gene}.1 pep chromosome:IRGSP-1.0:1:1:100:1 gene:{gene}\n{protein}\n")

    def prepare(self):
        return rice.prepare(**self.paths)

    def load_output(self):
        with np.load(self.paths["output"] / "contrasts.npz", allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def change_characteristic(self, sample_index, field, content):
        for row in (self.metadata[sample_index], self.registry["samples"][sample_index]):
            row["characteristics"] = [field + ": " + content if value.startswith(field + ":") else value
                                      for value in row["characteristics"]]

    def test_exact_mapping_exclusion_and_frozen_splits(self):
        self.corpus.append({**self.corpus[0], "record_id": "second|OsA"})
        self.flush()
        report = self.prepare()
        output = self.load_output()
        self.assertEqual(output["gene_ids"].tolist(), ["OsA", "OsB"])
        self.assertEqual(output["splits"].tolist(), ["train", "val"])
        self.assertEqual(report["mapping"]["admitted_genes"], 2)
        self.assertEqual(report["mapping"]["status_counts"]["excluded_legacy_or_corpus_partition"], 2)
        self.assertEqual(report["mapping"]["status_counts"]["excluded_case_only_collision_not_remapped"], 1)
        self.assertEqual(report["mapping"]["status_counts"]["corpus_protein_reference_mismatch"], 1)
        records = list(rice.read_jsonl(self.paths["output"] / "genes.jsonl"))
        self.assertEqual(records[0]["corpus_record_ids"], ["record|OsA", "second|OsA"])
        self.assertEqual(records[1]["family_ids"], ["FB"])
        self.assertFalse(report["split"]["partition_reassignment"])

    def test_pairs_match_batch_not_replicate_number(self):
        pairs = rice.build_pairs(self.audit, self.registry, np.asarray(self.samples))
        self.assertEqual([[r["control_sample"] for r in group] for group in pairs],
                         [["S0", "S1"], ["S1", "S2"], ["S1", "S2"], ["S1", "S2"]])
        self.assertEqual(pairs[1][0]["replicate"], 1)
        self.assertEqual(pairs[1][0]["batch"], "2")

    def test_cpm_uses_full_libraries_and_variance_is_between_two_deltas(self):
        report = self.prepare()
        output = self.load_output()
        totals = self.counts.sum(axis=0)
        cpm = np.log2(1 + self.counts.astype(float) * 1e6 / totals)
        expected = np.asarray([cpm[0, 5] - cpm[0, 1], cpm[0, 6] - cpm[0, 2]])
        np.testing.assert_allclose(output["replicate_delta"][0, 1], expected)
        self.assertAlmostEqual(output["mean_delta"][0, 1], expected.mean())
        self.assertAlmostEqual(output["replicate_variance"][0, 1], (expected[0] - expected[1]) ** 2 / 2)
        self.assertEqual(report["normalization"]["library_totals"]["S0"], int(totals[0]))
        self.assertFalse(output["functional_mask"].any())

    def test_missing_features_remain_masked_but_provided_zero_is_observed(self):
        report = self.prepare()
        output = self.load_output()
        self.assertTrue(output["replicate_observed"][0, 0, 0])
        self.assertTrue(np.isfinite(output["replicate_delta"][0, 0, 0]))
        self.assertLess(output["replicate_delta"][0, 0, 0], 0)
        self.assertEqual(output["replicate_observed"][1, 0].tolist(), [True, False])
        self.assertTrue(np.isnan(output["replicate_delta"][1, 0, 1]))
        self.assertFalse(output["summary_observed"][1, 0])
        self.assertTrue(np.isnan(output["mean_delta"][1, 0]))
        self.assertTrue(np.isnan(output["replicate_variance"][1, 0]))
        self.assertEqual(report["targets"]["mild_drought"]["one_replicate_only_genes"], 1)

    def test_missing_control_feature_masks_pair(self):
        self.observed[0, 1] = False
        self.counts[0, 1] = 0
        self.flush()
        self.prepare()
        output = self.load_output()
        self.assertFalse(output["replicate_observed"][0, 1, 0])
        self.assertTrue(np.isnan(output["replicate_delta"][0, 1, 0]))

    def test_sample_order_does_not_change_pairing(self):
        arrays = rice.load_counts(self.paths["counts"], self.audit)
        pairs = rice.build_pairs(self.audit, self.registry, arrays["samples"])
        first = rice.compute_targets(arrays, [0, 1], pairs)
        for key in ("counts", "gene_observed"):
            arrays[key] = arrays[key][:, ::-1]
        for key in ("samples", "library_totals"):
            arrays[key] = arrays[key][::-1]
        second = rice.compute_targets(arrays, [0, 1], rice.build_pairs(self.audit, self.registry, arrays["samples"]))
        np.testing.assert_allclose(first["replicate_delta"], second["replicate_delta"], equal_nan=True)

    def test_metadata_mismatch_or_missing_batch_fails_closed(self):
        for field, value, message in (("cultivar", "Other", "genotype"), ("tissue", "Root", "tissue"),
                                      ("batch", "99", "batch-matched"), ("treatment", "unknown", "Unrecognized")):
            with self.subTest(field=field):
                audit, registry = copy.deepcopy(self.audit), copy.deepcopy(self.registry)
                for row in (audit["samples"][3], registry["samples"][3]):
                    row["characteristics"] = [field + ": " + value if c.startswith(field + ":") else c for c in row["characteristics"]]
                with self.assertRaisesRegex(ValueError, message):
                    rice.build_pairs(audit, registry, np.asarray(self.samples))

    def test_ambiguous_controls_or_replicates_are_rejected(self):
        self.change_characteristic(0, "batch", "2")
        with self.assertRaisesRegex(ValueError, "water controls"):
            rice.build_pairs(self.audit, self.registry, np.asarray(self.samples))
        self.change_characteristic(0, "batch", "1")
        self.change_characteristic(4, "batch", "1")
        with self.assertRaisesRegex(ValueError, "two distinct"):
            rice.build_pairs(self.audit, self.registry, np.asarray(self.samples))

    def test_reference_and_registry_assembly_are_required(self):
        self.registry["samples"][0]["processing"] = ["Assembly: other"]
        with self.assertRaisesRegex(ValueError, "IRGSP1.0"):
            rice.build_pairs(self.audit, self.registry, np.asarray(self.samples))
        with gzip.open(self.paths["reference_fasta"], "wt") as handle:
            handle.write(">OsA.1 pep chromosome:other:1:1:10:1 gene:OsA\nMACDE\n")
        with self.assertRaisesRegex(ValueError, "IRGSP-1.0"):
            rice.read_reference(self.paths["reference_fasta"])

    def test_inconsistent_mask_or_noninteger_counts_rejected(self):
        self.counts[1, 4] = 1
        self.flush()
        with self.assertRaisesRegex(ValueError, "mask contradicts"):
            rice.load_counts(self.paths["counts"], self.audit)
        self.counts[1, 4] = 0
        self.counts = self.counts.astype(float)
        self.flush()
        with self.assertRaisesRegex(ValueError, "integers"):
            rice.load_counts(self.paths["counts"], self.audit)

    def test_duplicate_ids_and_audit_total_mismatch_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["samples"][0]["total_counts"] += 1
        with self.assertRaisesRegex(ValueError, "audit mismatch"):
            rice.load_counts(self.paths["counts"], audit)
        self.genes[1] = self.genes[0]
        self.flush()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            rice.load_counts(self.paths["counts"], self.audit)

    def test_hash_gate_and_frozen_family_overlap(self):
        with self.paths["corpus"].open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "hash/count"):
            self.prepare()
        self.corpus[1].update(family_id="FA", family_ids=["FA"])
        self.flush()
        with self.assertRaisesRegex(ValueError, "cross-split overlap: family"):
            self.prepare()
        self.assertFalse(self.paths["output"].exists())

    def test_gene_identity_mismatch_is_never_repaired(self):
        self.corpus[0]["gene_id"] = "OsA.1"
        self.flush()
        with self.assertRaisesRegex(ValueError, "no remapping"):
            self.prepare()
        self.assertFalse(self.paths["output"].exists())

    def test_original_external_partition_cannot_be_readmitted(self):
        self.corpus[0]["original_split"] = "external_validation"
        self.flush()
        self.prepare()
        self.assertEqual(self.load_output()["gene_ids"].tolist(), ["OsB"])

    def test_zero_mapping_writes_blocked_audit_not_targets(self):
        self.reference = {"OtherGene": "MACDE"}
        self.flush()
        report = self.prepare()
        self.assertEqual(report["status"], "blocked_no_eligible_exact_gene_matches")
        self.assertFalse((self.paths["output"] / "contrasts.npz").exists())
        self.assertTrue((self.paths["output"] / "gene_mapping.jsonl").is_file())

    def test_overwrite_refusal_and_report_scope(self):
        report = self.prepare()
        self.assertTrue(report["scope"]["developmental_and_composition_confounded"])
        self.assertFalse(report["scope"]["cell_type_annotations_available"])
        self.assertFalse(report["scope"]["family_completeness_established"])
        self.assertEqual(report["scope"]["deg_labels_created"], 0)
        self.assertEqual(report["scope"]["functional_labels_created"], 0)
        self.assertNotIn(str(self.root), self.paths["report"].read_text())
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_cli_runs_without_model_imports(self):
        command = [sys.executable, "-B", str(MODULE_PATH)]
        for key, value in self.paths.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["mapping"]["admitted"], 2)


if __name__ == "__main__":
    unittest.main()
