"""Descriptive rice replicate diagnostics; no models, inference, or new labels.

Only the frozen train/val genes in the hash-pinned contrast preparation are used.
Genes are observations for descriptive metrics, not biological replicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CONDITIONS = ("mild_drought", "moderate_drought", "mild_salt", "moderate_salt")
ARRAYS = (
    "gene_ids", "gene_keys", "splits", "conditions", "count_feature_indices",
    "treatment_samples", "control_samples", "batches", "replicate_delta",
    "replicate_observed", "mean_delta", "replicate_variance", "summary_observed",
    "observed_replicates", "functional_mask",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_ranks(values: np.ndarray) -> np.ndarray:
    """One-based ranks, with exact ties assigned their average rank."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    if len(values):
        ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    x = x - x.mean()
    y = y - y.mean()
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denominator == 0:
        return None
    return float(np.clip(np.dot(x, y) / denominator, -1.0, 1.0))


def replicate_agreement(pairs: np.ndarray) -> dict:
    """Summarize complete gene pairs only; no p-values or confidence intervals."""
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all():
        raise ValueError("Replicate metrics require finite complete pairs")
    x, y = pairs.T
    nonzero = (x != 0) & (y != 0)
    n = len(x)
    mse = float(np.mean((x - y) ** 2)) if n else None
    return {
        "n_complete_genes": n,
        "pearson": pearson(x, y),
        "spearman": pearson(average_ranks(x), average_ranks(y)),
        "sign_agreement": float(np.mean(np.sign(x) == np.sign(y))) if n else None,
        "n_both_nonzero": int(nonzero.sum()),
        "nonzero_sign_agreement": (
            float(np.mean(np.sign(x[nonzero]) == np.sign(y[nonzero])))
            if nonzero.any() else None
        ),
        "n_both_zero": int(((x == 0) & (y == 0)).sum()),
        "n_exactly_one_zero": int(((x == 0) ^ (y == 0)).sum()),
        "replicate_disagreement_mse": mse,
        "replicate_disagreement_mae": float(np.mean(np.abs(x - y))) if n else None,
        "replicate_1_minus_2_mean": float(np.mean(x - y)) if n else None,
        "descriptive_noise_mse": mse / 2 if n else None,
    }


def prediction_metrics(target: np.ndarray, prediction: float) -> dict:
    if not np.isfinite(target).all() or not np.isfinite(prediction):
        raise ValueError("Prediction metrics require finite observed targets")
    if not len(target):
        return {"n_genes": 0, "mse": None, "mae": None, "r2": None}
    residual = target - prediction
    sse = float(np.dot(residual, residual))
    centered = target - target.mean()
    sst = float(np.dot(centered, centered))
    return {
        "n_genes": len(target),
        "mse": sse / len(target),
        "mae": float(np.abs(residual).mean()),
        "r2": 1 - sse / sst if len(target) > 1 and np.any(target != target[0]) and sst > 0 else None,
    }


def condition_mean_baseline(train: np.ndarray, validation: np.ndarray) -> dict:
    """Fit a single constant on complete training-gene means, never validation."""
    if not np.isfinite(train).all():
        raise ValueError("Baseline fit requires finite observed training targets")
    fitted = float(train.mean()) if len(train) else None
    constant = prediction_metrics(validation, fitted) if fitted is not None else None
    zero = prediction_metrics(validation, 0.0)
    comparable = constant is not None and zero["mse"] is not None
    return {
        "status": "fitted_train_only" if fitted is not None else "no_complete_training_genes",
        "fit_gene_count": len(train),
        "fitted_constant": fitted,
        "validation_gene_count": len(validation),
        "train_condition_mean": constant,
        "zero": zero,
        "mse_improvement_vs_zero": zero["mse"] - constant["mse"] if comparable else None,
        "relative_mse_reduction_vs_zero": (
            1 - constant["mse"] / zero["mse"] if comparable and zero["mse"] > 0 else None
        ),
    }


def validate_arrays(arrays: dict) -> None:
    if not set(ARRAYS) <= arrays.keys():
        raise ValueError("Contrast archive lacks required arrays")
    genes = arrays["gene_ids"]
    if genes.ndim != 1 or not len(genes):
        raise ValueError("Expected a nonempty gene vector")
    n = len(genes)
    for key in ("gene_ids", "gene_keys", "splits"):
        values = arrays[key]
        if values.shape != (n,) or values.dtype.kind != "U":
            raise ValueError(f"Invalid {key} shape/type")
        if any(not value or value != value.strip() for value in values):
            raise ValueError(f"Empty or whitespace-altered {key}")
    if len(set(genes.tolist())) != n:
        raise ValueError("Duplicate gene IDs")
    if arrays["gene_keys"].tolist() != ["rice|" + gene for gene in genes]:
        raise ValueError("Exact rice gene_key/gene_id mismatch")
    if not set(arrays["splits"].tolist()) <= {"train", "val"}:
        raise ValueError("Only frozen train/val partitions are allowed; no test")
    if arrays["conditions"].shape != (4,) or arrays["conditions"].tolist() != list(CONDITIONS):
        raise ValueError("Expected the four prepared conditions in frozen order")
    indices = arrays["count_feature_indices"]
    if (indices.shape != (n,) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or len(set(indices.tolist())) != n):
        raise ValueError("Invalid count-feature indices")
    for key in ("treatment_samples", "control_samples", "batches"):
        values = arrays[key]
        if values.shape != (4, 2) or values.dtype.kind != "U":
            raise ValueError(f"Invalid {key}")
        if any(not a or not b or a == b for a, b in values):
            raise ValueError(f"Expected two distinct {key} per condition")
    treatments = arrays["treatment_samples"].ravel().tolist()
    controls = arrays["control_samples"].ravel().tolist()
    if len(set(treatments)) != 8 or set(treatments) & set(controls):
        raise ValueError("Treatment biological samples must be distinct from each other/controls")
    for key, shape in (("replicate_observed", (n, 4, 2)),
                       ("summary_observed", (n, 4)), ("functional_mask", (n, 4))):
        if arrays[key].shape != shape or arrays[key].dtype.kind != "b":
            raise ValueError(f"Invalid boolean {key}")
    if arrays["functional_mask"].any():
        raise ValueError("Active functional labels are forbidden")
    observed = arrays["replicate_observed"]
    complete = observed.all(axis=2)
    if not np.array_equal(arrays["summary_observed"], complete):
        raise ValueError("Summary mask differs from complete replicate mask")
    if (arrays["observed_replicates"].dtype.kind not in "iu"
            or not np.array_equal(arrays["observed_replicates"], observed.sum(axis=2))):
        raise ValueError("Observed replicate counts contradict mask")
    for key, mask in (("replicate_delta", observed), ("mean_delta", complete),
                      ("replicate_variance", complete)):
        values = arrays[key]
        if values.shape != mask.shape or values.dtype.kind != "f":
            raise ValueError(f"Invalid floating-point {key}")
        if not np.isfinite(values[mask]).all() or not np.isnan(values[~mask]).all():
            raise ValueError(f"{key}: observed values must be finite; missing values must be NaN")
    pairs = arrays["replicate_delta"][complete]
    for key, expected in (("mean_delta", pairs.mean(axis=1)),
                          ("replicate_variance", pairs.var(axis=1, ddof=1))):
        if not np.allclose(arrays[key][complete], expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f"{key} disagrees with the two observed replicate deltas")


def validate_genes(path: Path, arrays: dict) -> dict:
    owners = {key: {} for key in ("gene_key", "dna_rc_sha256s", "protein_sha256s", "family_ids")}
    n, without_family = 0, 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not isinstance(row, dict) or n >= len(arrays["gene_ids"]):
                raise ValueError("Unexpected genes.jsonl row")
            expected = {
                "output_gene_index": n, "gene_id": str(arrays["gene_ids"][n]),
                "gene_key": str(arrays["gene_keys"][n]), "species": "rice",
                "split": str(arrays["splits"][n]),
                "count_feature_index": int(arrays["count_feature_indices"][n]),
                "reference_gene_id": str(arrays["gene_ids"][n]),
                "reference_assembly": "IRGSP-1.0",
            }
            if any(row.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Gene identity/order/frozen split mismatch at row {n}")
            if row.get("functional_mask") is not False:
                raise ValueError("Gene functional mask must be explicitly false")
            without_family += not bool(row.get("family_ids"))
            for key, seen in owners.items():
                values = [row[key]] if key == "gene_key" else row.get(key)
                if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
                    raise ValueError(f"Missing/invalid gene grouping metadata: {key}")
                for value in values:
                    if seen.setdefault(value, row["split"]) != row["split"]:
                        raise ValueError(f"Frozen train/val overlap in {key}")
            n += 1
    if n != len(arrays["gene_ids"]):
        raise ValueError("genes.jsonl row count differs from contrast archive")
    return {"aligned_gene_rows": n, "genes_without_existing_family": without_family,
            "cross_split_overlap_counts": {key: 0 for key in owners}}


def load_inputs(contrasts: Path, genes: Path, mapping_report: Path) -> tuple:
    inputs = {key: {"file": path.name, "sha256": file_sha256(path)} for key, path in
              (("contrasts", contrasts), ("genes", genes), ("mapping_report", mapping_report))}
    preparation = json.loads(mapping_report.read_text(encoding="utf-8"))
    if preparation.get("status") != "development_batch_matched_pseudobulk_targets_prepared":
        raise ValueError("Expected completed developmental contrast preparation")
    for key, output in (("contrasts", "contrasts.npz"), ("genes", "genes.jsonl")):
        if preparation.get("outputs", {}).get(output, {}).get("sha256") != inputs[key]["sha256"]:
            raise ValueError(f"Preparation SHA256 mismatch: {key}")
    scope = preparation.get("scope", {})
    if (scope.get("development_only") is not True or scope.get("functional_labels_created") != 0
            or scope.get("deg_labels_created") != 0
            or preparation.get("biological_replicates_per_condition") != 2
            or preparation.get("split", {}).get("partition_reassignment") is not False):
        raise ValueError("Incompatible preparation scope, labels, replicates, or frozen splits")
    with np.load(contrasts, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ARRAYS if key in archive.files}
    validate_arrays(arrays)
    gene_audit = validate_genes(genes, arrays)
    split_counts = {split: int((arrays["splits"] == split).sum()) for split in ("train", "val")}
    if (preparation.get("split", {}).get("gene_counts") != split_counts
            or preparation.get("mapping", {}).get("admitted_genes") != len(arrays["gene_ids"])):
        raise ValueError("Preparation and frozen gene counts disagree")
    pairs = preparation.get("pairs", [])
    if len(pairs) != 4 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Missing biological-replicate pair provenance")
    for c, condition in enumerate(CONDITIONS):
        for r, pair in enumerate(pairs[c]):
            expected = {"condition": condition, "replicate": r + 1,
                        "genotype": scope.get("genotype"), "tissue": scope.get("tissue")}
            expected.update({key: str(arrays[array][c, r]) for key, array in
                             (("batch", "batches"), ("treatment_sample", "treatment_samples"),
                              ("control_sample", "control_samples"))})
            if any(not value or pair.get(key) != value for key, value in expected.items()):
                raise ValueError("Biological-replicate pairing provenance mismatch")
    gene_audit.update(gene_counts=split_counts, input_hashes_verified=True,
                     summary_masks_and_values_verified=True, frozen_gene_order_verified=True,
                     partition_reassignment=False, test_genes=0, functional_labels_active=0)
    return arrays, preparation, inputs, gene_audit


def build_diagnostics(arrays: dict) -> dict:
    result = {}
    splits, complete = arrays["splits"], arrays["summary_observed"]
    for c, condition in enumerate(CONDITIONS):
        agreement = {}
        for split in ("train", "val", "joint"):
            population = np.ones(len(splits), dtype=bool) if split == "joint" else splits == split
            selected = population & complete[:, c]
            metrics = replicate_agreement(arrays["replicate_delta"][selected, c])
            metrics.update(n_partition_genes=int(population.sum()),
                           n_incomplete_genes=int((population & ~complete[:, c]).sum()))
            agreement[split] = metrics
        train = arrays["mean_delta"][(splits == "train") & complete[:, c], c]
        validation = arrays["mean_delta"][(splits == "val") & complete[:, c], c]
        baseline = condition_mean_baseline(train, validation)
        baseline["validation_replicate_disagreement_mse"] = agreement["val"]["replicate_disagreement_mse"]
        baseline["validation_descriptive_noise_mse"] = agreement["val"]["descriptive_noise_mse"]
        result[condition] = {"replicate_agreement": agreement, "condition_mean_baseline": baseline}
    return result


def audit(contrasts: Path, genes: Path, mapping_report: Path, report: Path) -> dict:
    if report.exists() or report.is_symlink():
        raise FileExistsError(f"Refusing existing report: {report.name}")
    arrays, preparation, inputs, input_audit = load_inputs(contrasts, genes, mapping_report)
    result = {
        "schema_version": 1,
        "status": "development_rice_replicate_diagnostic_complete",
        "inputs": inputs,
        "implementation": {"file": Path(__file__).name, "sha256": file_sha256(Path(__file__)),
                           "numpy_version": np.__version__},
        "input_audit": input_audit,
        "scope": {
            "development_only": True, "external_performance_claim": False,
            "validation_unit": "frozen held-out genes in the same study and biological samples",
            "held_out_biological_samples": False, "test_evaluation": False,
            "biological_replicates_per_condition": 2,
            "gene_correlation_is_descriptive_not_biological_replicate_n": True,
            "samples": preparation["samples"], "nuclei": preparation["nuclei"],
            "genotype": preparation["scope"]["genotype"],
            "tissue": preparation["scope"]["tissue"],
            "whole_sample_pseudobulk": True,
            "developmental_and_composition_confounded": True,
            "cell_type_annotations_available": False, "cell_intrinsic_claim": False,
            "family_completeness_established": False, "strict_family_transfer_claim": False,
            "controls_reused_across_conditions": True,
            "independent_conditions_claim": False,
            "confidence_intervals": False, "p_values": False, "gene_bootstrap": False,
            "functional_labels_created": 0, "deg_labels_created": 0,
            "tuned_models": 0, "automatic_expansion_decision": False,
            "interpretation": (
                "Descriptive consistency of whole-sample developing-leaf responses only. "
                "Genes share samples and controls; gene count is not biological-replicate n. "
                "Development, cell composition, and within-cell expression are not separated. "
                "This audit does not establish external prediction or an irreducible noise floor."
            ),
        },
        "definitions": {
            "mask": "BOTH biological-replicate deltas observed and finite; no imputation",
            "target": "arithmetic mean of the two batch-matched log2(CPM+1) differences",
            "pearson": "centered correlation across complete genes; null if <2 genes or constant",
            "spearman": "Pearson of average ranks with exact ties; same undefined policy",
            "sign_agreement": "fraction with identical np.sign; exact zero is a third state",
            "nonzero_sign_agreement": "same sign fraction restricted to both deltas nonzero",
            "replicate_disagreement_mse": "mean_gene((delta_1 - delta_2)^2)",
            "descriptive_noise_mse": (
                "replicate_disagreement_mse / 2, equal to average per-gene ddof=1 "
                "variance of two deltas; descriptive, includes systematic disagreement, "
                "not SE, CI, variance of the mean target, or independent-gene variance"
            ),
            "baseline_fit": "one arithmetic mean of complete training-gene targets per condition",
            "baseline_evaluation": "MSE/MAE/R2 on complete validation-gene mean targets only",
            "r2": "1 - SSE/SST, SST centered on validation mean for scoring only; null if <2 or constant",
            "relative_mse_reduction_vs_zero": "1 - train_mean_MSE/zero_MSE; not centered R2; null if zero_MSE=0",
            "empty_masks": "counts zero, metrics null; no fit or fallback to validation",
            "units": "delta/MAE: log2(CPM+1) difference; MSE/variance: squared delta units",
        },
        "pairs": preparation["pairs"],
        "conditions": build_diagnostics(arrays),
    }
    for key, path in (("contrasts", contrasts), ("genes", genes), ("mapping_report", mapping_report)):
        if file_sha256(path) != inputs[key]["sha256"]:
            raise ValueError(f"Input changed during audit: {key}")
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrasts", required=True, type=Path)
    parser.add_argument("--genes", required=True, type=Path)
    parser.add_argument("--mapping-report", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.contrasts, args.genes, args.mapping_report, args.report)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print(json.dumps({"status": result["status"], "gene_counts": result["input_audit"]["gene_counts"],
                      "report": args.report.name}, sort_keys=True))


if __name__ == "__main__":
    main()
