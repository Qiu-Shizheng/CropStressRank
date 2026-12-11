"""Analyze a completed reporter-transfer run; never load models or infer results.

Usage: python -m research.phytoadapt.reporter_analysis --run RUN --output OUTPUT
Only completed results.json, test_predictions.csv and both history.json files
are consumed. Output paths in the public artifacts are relative bundle names.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TARGETS = ("delta_35S", "delta_pTRP1")
TARGET_LABELS = ("35S", "pTRP1")
PREDICTION_COLUMNS = ("predicted_35S", "predicted_pTRP1")
PRETRAINED = "PhytoAdaptFM_pretrained"
SCRATCH = "PhytoAdaptFM_from_scratch"
RIDGE = "Exact 4-mer Ridge"
GATC = "GATC motif Ridge"
MODEL_ORDER = (PRETRAINED, SCRATCH, RIDGE, GATC, "Training mean", "Zero change")
LABELS = dict(zip(MODEL_ORDER, ("Pretrained", "From scratch", "4-mer Ridge", "GATC motif Ridge", "Training mean", "Zero change")))
COLORS = dict(zip(MODEL_ORDER, ("#197F83", "#BC7650", "#59636F", "#807295", "#888E95", "#B2B6BA")))
MARKERS = dict(zip(MODEL_ORDER, ("o", "D", "s", "P", "^", "v")))
METRICS = ("mse", "mae", "direction_accuracy")
BOOTSTRAPS = 2000
SEED = 42
SCOPE = "development_regulatory_sequence_intervention_not_stress_gene_benchmark"
CAVEAT = (
    "Same-study reporter-label-held-out source genes, not family/homology-held-out. "
    "Source genes may have appeared in unlabeled pretraining. This is not an "
    "independent external/species test or a stress/whole-plant tolerance assay."
)


@dataclass
class ReporterRun:
    models: tuple[str, ...]
    variants: tuple[str, ...]
    genes: tuple[str, ...]
    truth: np.ndarray
    predictions: dict[str, np.ndarray]
    results: dict
    histories: dict[str, list[dict]]
    input_hashes: dict[str, str]


def _finite(value, label):
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value: {label}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value: {label}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite value: {label}")
    return number


def _positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected positive integer: {label}")
    return value


def _close(actual, expected, label):
    # numpy float32 predictions are rounded when reporter_transfer writes CSV.
    if not math.isclose(_finite(actual, label), expected, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"Summary mismatch: {label}")


def _identifier(value):
    if not value or value.strip() != value or any(c in value for c in "/\\\n\r\t"):
        raise ValueError("Invalid prediction identifier")
    return value


def load_run(directory: Path) -> ReporterRun:
    """Fail closed on unfinished exports or non-paired model predictions."""
    directory = Path(directory)
    hashes = {}

    def read(relative):
        try:
            content = (directory / relative).read_bytes()
        except OSError as exc:
            raise ValueError(f"Missing or unreadable completed-run input: {relative}") from exc
        hashes[relative] = hashlib.sha256(content).hexdigest()
        return content.decode("utf-8")

    results = json.loads(read("results.json"))
    if results.get("audit", {}).get("passed") is not True or results.get("scope") != SCOPE:
        raise ValueError("A passed reporter audit and supported evaluation scope are required")
    if results.get("units") != "published_log2_reporter_activity_difference":
        raise ValueError("Unsupported reporter units")
    if results.get("selection") != "source_gene_balanced_validation_MSE_only":
        raise ValueError("Expected validation-only model selection")
    if results.get("metric_weighting") != "equal_source_gene_total_weight_except_explicitly_pooled_spearman":
        raise ValueError("Expected source-gene-balanced metric weighting")
    if results.get("replicate_uncertainty_available") is not False:
        raise ValueError("Expected published aggregate reporter labels, not replicate estimates")
    _positive_int(results.get("seed"), "training seed")
    sizes = results.get("split_sizes", {})
    for split in ("train", "val", "test"):
        _positive_int(sizes.get(split), f"{split} size")
    summaries = results.get("models", {})
    if not isinstance(summaries, dict) or not {PRETRAINED, SCRATCH, RIDGE} <= summaries.keys():
        raise ValueError("Completed results must include pretrained, from-scratch and exact 4-mer models")
    for name in summaries:
        _identifier(name)
    models = tuple(name for name in MODEL_ORDER if name in summaries) + tuple(sorted(summaries.keys() - set(MODEL_ORDER)))
    indexed = {name: {} for name in models}
    reader = csv.DictReader(io.StringIO(read("test_predictions.csv")))
    required = {"variant_id", "source_gene", "model", *TARGETS, *PREDICTION_COLUMNS}
    header = reader.fieldnames or []
    if not required <= set(header) or len(header) != len(set(header)):
        raise ValueError("Missing or duplicate prediction columns")
    for row in reader:
        if None in row or any(row.get(key) is None for key in required):
            raise ValueError("Incomplete prediction row")
        model = row["model"]
        if model not in indexed:
            raise ValueError("Prediction model is absent from completed results")
        variant, gene = _identifier(row["variant_id"]), _identifier(row["source_gene"])
        if variant in indexed[model]:
            raise ValueError("Duplicate model/variant prediction")
        truth = tuple(_finite(row[key], key) for key in TARGETS)
        prediction = tuple(_finite(row[key], key) for key in PREDICTION_COLUMNS)
        indexed[model][variant] = (gene, truth, prediction)
    variants = tuple(sorted(indexed[PRETRAINED]))
    if len(variants) != sizes["test"]:
        raise ValueError("Prediction count does not match completed test size")
    genes = tuple(indexed[PRETRAINED][key][0] for key in variants)
    truth = np.array([indexed[PRETRAINED][key][1] for key in variants])
    if len(set(genes)) < 2:
        raise ValueError("Gene-cluster confidence intervals require at least two source genes")
    predictions = {}
    for model in models:
        if set(indexed[model]) != set(variants):
            raise ValueError("Cross-model variant sets differ")
        aligned = [indexed[model][key] for key in variants]
        if tuple(row[0] for row in aligned) != genes:
            raise ValueError("Cross-model source genes differ")
        if not np.array_equal(np.array([row[1] for row in aligned]), truth):
            raise ValueError("Cross-model truths differ")
        predictions[model] = np.array([row[2] for row in aligned])
        _, values, _ = gene_statistics(genes, truth, predictions[model])
        for target_index, target in enumerate(TARGETS):
            summary = summaries[model].get("test", {}).get(target, {})
            if summary.get("n_variants") != len(variants):
                raise ValueError("Summary variant count differs from predictions")
            for metric_index, metric in enumerate(METRICS):
                _close(summary.get(metric), values[:, target_index, metric_index].mean(), f"{model}/{target}/{metric}")

    histories = {}
    for model in (PRETRAINED, SCRATCH):
        history = json.loads(read(f"{model}/history.json"))
        fit = summaries[model]
        if not isinstance(history, list) or not history or fit.get("completed_epochs") != len(history):
            raise ValueError("Incomplete training history")
        best_epoch = _positive_int(fit.get("best_epoch"), "best epoch")
        if best_epoch > len(history):
            raise ValueError("Selected epoch is absent from training history")
        for epoch, row in enumerate(history, 1):
            if type(row.get("epoch")) is not int or row["epoch"] != epoch:
                raise ValueError("Training history epochs must be contiguous from one")
            for key in ("train_gene_balanced_huber", "val_gene_balanced_mse"):
                if _finite(row.get(key), key) < 0:
                    raise ValueError("Training and validation losses must be nonnegative")
            target_mse = []
            for target in TARGETS:
                value = _finite(row.get("val_metrics", {}).get(target, {}).get("mse"), "target validation MSE")
                if value < 0:
                    raise ValueError("Target validation MSE must be nonnegative")
                target_mse.append(value)
            _close(row["val_gene_balanced_mse"], float(np.mean(target_mse)), "target-averaged validation MSE")
        _close(fit.get("validation_mse"), history[best_epoch - 1]["val_gene_balanced_mse"], "selected validation MSE")
        if fit["validation_mse"] > min(row["val_gene_balanced_mse"] for row in history) + 1.01e-6:
            raise ValueError("Selected epoch is inconsistent with validation-only early stopping")
        histories[model] = history
    return ReporterRun(models, variants, genes, truth, predictions, results, histories, hashes)


def gene_statistics(genes, truth, prediction):
    """Return per-gene means (gene x target x metric), not pooled variants."""
    truth, prediction = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    if truth.shape != (len(genes), len(TARGETS)) or prediction.shape != truth.shape:
        raise ValueError("Expected aligned two-target arrays")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite predictions or truth")
    names, inverse, counts = np.unique(genes, return_inverse=True, return_counts=True)
    residual = prediction - truth
    with np.errstate(over="raise", invalid="raise"):
        losses = np.stack((residual ** 2, np.abs(residual), np.sign(prediction) == np.sign(truth)), axis=-1)
        sums = np.zeros((len(names), len(TARGETS), len(METRICS)))
        np.add.at(sums, inverse, losses)
    return names, sums / counts[:, None, None], counts


def bootstrap_statistics(run: ReporterRun, replicates=BOOTSTRAPS, seed=SEED):
    """Paired percentile bootstrap, resampling whole genes with multiplicity."""
    _positive_int(replicates, "bootstrap replicates")
    statistics, per_gene = {}, []
    for model in run.models:
        names, values, counts = gene_statistics(run.genes, run.truth, run.predictions[model])
        statistics[model] = values
        for i, name in enumerate(names):
            for j, target in enumerate(TARGETS):
                per_gene.append({"model": model, "source_gene": str(name), "target": target,
                                 "n_variants": int(counts[i]), **dict(zip(METRICS, values[i, j].tolist()))})
    n_genes = len(names)
    if n_genes < 2:
        raise ValueError("Gene-cluster confidence intervals require at least two source genes")
    rng = np.random.default_rng(seed)
    draws = {model: np.empty((replicates, len(TARGETS), len(METRICS))) for model in run.models}
    # Reuse each gene draw for every model and target; repeated genes retain weight.
    for replicate in range(replicates):
        indices = rng.integers(0, n_genes, size=n_genes)
        for model in run.models:
            draws[model][replicate] = statistics[model][indices].mean(axis=0)

    def interval(estimate, samples):
        low, high = np.quantile(samples, [.025, .975], method="linear")
        return {"estimate": float(estimate), "ci_low": float(low), "ci_high": float(high),
                "n_genes": n_genes, "n_variants": len(run.variants),
                "bootstrap_replicates": replicates, "seed": seed, "ci_level": .95}

    metrics, comparisons = [], []
    for model in run.models:
        for j, target in enumerate(TARGETS):
            for k, metric in enumerate(METRICS):
                metrics.append({"model": model, "target": target, "metric": metric,
                                **interval(statistics[model][:, j, k].mean(), draws[model][:, j, k])})
    for comparator in comparison_models(run):
        for j, target in enumerate(TARGETS):
            difference = statistics[PRETRAINED][:, j, 0] - statistics[comparator][:, j, 0]
            samples = draws[PRETRAINED][:, j, 0] - draws[comparator][:, j, 0]
            comparisons.append({"model": PRETRAINED, "comparator": comparator, "target": target,
                                "metric": "mse_difference", **interval(difference.mean(), samples)})
    return {"metrics": metrics, "comparisons": comparisons, "per_gene": per_gene}


def comparison_models(run):
    return tuple(model for model in (RIDGE, GATC, SCRATCH) if model in run.models)


def figure_sizes(run):
    rows = math.ceil(len(run.models) / 3) * len(TARGETS)
    return {"benchmark": (7.2, 7.4 + max(0, len(run.models) - 5) * .5),
            "training_curves": (7.2, 2.8), "heldout_predictions": (7.2, rows * 2.35)}


def model_styles(run):
    extra_colors = ("#839568", "#AB778E", "#6E8AAB")
    return {model: {"label": textwrap.fill(LABELS.get(model, model.replace("_", " ")), width=24),
                    "color": COLORS.get(model, extra_colors[i % len(extra_colors)]),
                    "marker": MARKERS.get(model, ("X", "p", "h")[i % 3])}
            for i, model in enumerate(run.models)}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "lines.linewidth": 1., "legend.frameon": False, "legend.fontsize": 7,
    "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "reporter-analysis",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
}
def _panel(ax, letter):
    ax.text(-.13, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=9)


def _save(fig, output, name, plt):
    try:
        for extension in ("pdf", "svg", "png"):
            fig.savefig(output / f"{name}.{extension}", dpi=300)
    finally:
        plt.close(fig)


def plot_figures(run, stats, output, plt):
    sizes, styles = figure_sizes(run), model_styles(run)
    comparators = comparison_models(run)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 2, figsize=sizes["benchmark"], layout="constrained")
        labels = ("MSE (log2 activity squared)", "MAE (log2 activity)", "Direction accuracy")
        for j, target in enumerate(TARGETS):
            for k, metric in enumerate(METRICS):
                ax = axes[k, j]
                for i, model in enumerate(run.models):
                    row = next(r for r in stats["metrics"] if (r["model"], r["target"], r["metric"]) == (model, target, metric))
                    ax.hlines(i, row["ci_low"], row["ci_high"], color=styles[model]["color"], linewidth=1.2)
                    ax.plot(row["estimate"], i, marker=styles[model]["marker"], color=styles[model]["color"], markersize=4, clip_on=False)
                ax.set_yticks(range(len(run.models)), [styles[name]["label"] if j == 0 else "" for name in run.models])
                ax.set_ylim(len(run.models) - .5, -.5)
                upper = max(max(r["ci_high"], r["estimate"]) for r in stats["metrics"] if r["metric"] == metric)
                ax.set_xlim(0, 1 if metric == "direction_accuracy" else max(upper * 1.08, 1e-6))
                ax.set_xlabel(labels[k])
                if k == 0:
                    ax.set_title(TARGET_LABELS[j])
                _panel(ax, chr(ord("a") + 2 * k + j))
            ax = axes[3, j]
            ax.axvline(0, color="#9A9A9A", linestyle="--", linewidth=.7)
            for i, comparator in enumerate(comparators):
                row = next(r for r in stats["comparisons"] if r["target"] == target and r["comparator"] == comparator)
                ax.hlines(i, row["ci_low"], row["ci_high"], color=COLORS[comparator], linewidth=1.2)
                ax.plot(row["estimate"], i, marker=MARKERS[comparator], color=COLORS[comparator], markersize=4)
            ax.set_yticks(range(len(comparators)), ["vs " + styles[m]["label"] if j == 0 else "" for m in comparators])
            ax.set_ylim(len(comparators) - .5, -.5)
            low = min(0., *(r["ci_low"] for r in stats["comparisons"]), *(r["estimate"] for r in stats["comparisons"]))
            high = max(0., *(r["ci_high"] for r in stats["comparisons"]), *(r["estimate"] for r in stats["comparisons"]))
            margin = max((high - low) * .08, 1e-6)
            ax.set_xlim(low - margin, high + margin)
            ax.set_xlabel("MSE difference (pretrained - comparator)")
            _panel(ax, chr(ord("g") + j))
        _save(fig, output, "benchmark", plt)

        fig, axes = plt.subplots(1, 2, figsize=sizes["training_curves"], layout="constrained")
        for model in (PRETRAINED, SCRATCH):
            history = run.histories[model]
            epochs = [r["epoch"] for r in history]
            for ax, key in zip(axes, ("train_gene_balanced_huber", "val_gene_balanced_mse")):
                ax.plot(epochs, [r[key] for r in history], color=COLORS[model], label=LABELS[model],
                        linestyle="-" if model == PRETRAINED else "--", marker=MARKERS[model], markersize=2.5)
            selected = run.results["models"][model]["best_epoch"]
            axes[1].plot(selected, history[selected - 1]["val_gene_balanced_mse"], marker="o",
                         markersize=7, markerfacecolor="none", markeredgecolor=COLORS[model])
        for i, (ax, title, ylabel) in enumerate(zip(axes, ("Training", "Validation"), ("Gene-balanced Huber loss", "Gene-balanced MSE"))):
            ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(plt.matplotlib.ticker.MaxNLocator(integer=True))
            _panel(ax, chr(ord("a") + i))
        axes[0].legend()
        _save(fig, output, "training_curves", plt)

        columns = min(3, len(run.models))
        rows_per_target = math.ceil(len(run.models) / columns)
        fig, axes = plt.subplots(rows_per_target * 2, columns, figsize=sizes["heldout_predictions"], layout="constrained", squeeze=False)
        for j, target in enumerate(TARGETS):
            all_values = np.concatenate([run.truth[:, j], *(run.predictions[m][:, j] for m in run.models)])
            low, high = float(all_values.min()), float(all_values.max())
            margin = max((high - low) * .05, .05)
            limits = (low - margin, high + margin)
            for i in range(rows_per_target * columns):
                ax = axes[j * rows_per_target + i // columns, i % columns]
                if i >= len(run.models):
                    ax.set_visible(False)
                    continue
                model = run.models[i]
                ax.scatter(run.truth[:, j], run.predictions[model][:, j], s=7, alpha=.5,
                           color=styles[model]["color"], linewidths=0, rasterized=True)
                ax.plot(limits, limits, linestyle="--", color="#8F969C", linewidth=.7)
                ax.set(xlim=limits, ylim=limits, xlabel="Observed delta (log2 activity)",
                       title=f"{TARGET_LABELS[j]}: {styles[model]['label']}")
                ax.set_aspect("equal", adjustable="box")
                if i % columns == 0:
                    ax.set_ylabel("Predicted delta (log2 activity)")
                panel = j * len(run.models) + i
                _panel(ax, chr(ord("a") + panel) if panel < 26 else str(panel + 1))
        _save(fig, output, "heldout_predictions", plt)


def _csv(output, name, rows):
    with (output / name).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(run_directory: Path, output: Path):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refusing existing analysis destination")
    run = load_run(run_directory)
    stats = bootstrap_statistics(run)
    plt = _pyplot()
    output.mkdir(parents=True, exist_ok=False)
    _csv(output, "benchmark_source.csv", stats["metrics"])
    _csv(output, "paired_mse_source.csv", stats["comparisons"])
    _csv(output, "gene_metrics_source.csv", stats["per_gene"])
    genes, inverse, counts = np.unique(run.genes, return_inverse=True, return_counts=True)
    predictions = []
    for model in run.models:
        for i, variant in enumerate(run.variants):
            for j, target in enumerate(TARGETS):
                predictions.append({"model": model, "variant_id": variant, "source_gene": run.genes[i],
                                    "target": target, "observed": float(run.truth[i, j]),
                                    "predicted": float(run.predictions[model][i, j]),
                                    "gene_balanced_weight": 1. / (len(genes) * counts[inverse[i]])})
    _csv(output, "predictions_source.csv", predictions)
    curves = []
    for model, history in run.histories.items():
        for row in history:
            curves.append({"model": model, "epoch": row["epoch"],
                           "train_gene_balanced_huber": row["train_gene_balanced_huber"],
                           "val_gene_balanced_mse": row["val_gene_balanced_mse"],
                           **{f"val_{target}_mse": row["val_metrics"][target]["mse"] for target in TARGETS},
                           "selected_epoch": row["epoch"] == run.results["models"][model]["best_epoch"]})
    _csv(output, "training_source.csv", curves)
    plot_figures(run, stats, output, plt)
    comparison_labels = ", ".join(LABELS[name] for name in comparison_models(run))
    model_labels = ", ".join(LABELS.get(name, name) for name in run.models)
    motif_note = (
        "GATC motif Ridge uses exact overlapping YVGATCBR matches: reference count, "
        "edited-minus-reference count, and edited-minus-reference sequence length; "
        "these motif counts differ from the preparation report's nonoverlapping descriptive counts."
        if GATC in run.models else "GATC motif Ridge is absent from this run and is not inferred."
    )
    legend = f"""# Reporter transfer figures

## Scope and uncertainty
{CAVEAT}
The test set contains {len(run.variants)} variants from {len(genes)} source genes.
The source assay is described in [Voichek et al.](https://doi.org/10.1038/s41588-024-01907-3).
Held-out status follows the supplied run audit; this analysis does not re-audit
training records or infer cohort membership from the published full-cohort size.

Metrics first average variants within each source gene, then average genes equally.
Direction accuracy is exact sign agreement, including zero: a zero prediction is
correct only for a zero observed delta. Error bars are pointwise 95% percentile
gene-cluster bootstrap intervals (2,000 draws, NumPy default_rng seed 42); each draw
samples the original number of genes with replacement and retains all their variants.
The same gene draws are used for all models and targets. Variants are not independent
replicates. Intervals condition on fitted models and do not measure experimental
replicate uncertainty, training-seed variability or dependence among homologous genes.
Only published aggregate activities are available here; no replicate SEs are inferred.
There are no hypothesis tests, p-values or multiple-comparison adjustments.

## Benchmark (benchmark.pdf / benchmark.svg / benchmark.png)
Panels a/b: 35S/pTRP1 MSE; c/d: MAE; e/f: direction accuracy. Points are
source-gene-balanced estimates, with the gene-bootstrap intervals above.
All exported models are shown: {model_labels}.
Panels g/h: paired MSE differences, pretrained minus each of {comparison_labels};
negative values favor pretrained. Differences are computed inside each shared draw,
not by subtracting marginal CI endpoints. MSE and its differences have squared log2
activity units; MAE has log2 activity units. Source: benchmark_source.csv,
paired_mse_source.csv and gene_metrics_source.csv.
{motif_note}

## Adaptation curves (training_curves.pdf / training_curves.svg / training_curves.png)
Panel a: gene-balanced training Huber loss; b: gene-balanced validation MSE.
Both average the two targets, but are different objectives and not a same-metric
train/validation gap. Training loss is the logged online, within-epoch objective,
not an end-of-epoch re-evaluation. Open circles mark validation-selected checkpoints.
All recorded epochs are shown without smoothing, interpolation or padding shorter runs.
These are single-run trajectories (training seed {run.results['seed']}), not seed-averaged
curves or confidence bands. Source: training_source.csv.

## Held-out predictions (heldout_predictions.pdf / heldout_predictions.svg / heldout_predictions.png)
Panels are grouped by 35S and pTRP1, with every exported model shown in the
same fixed model order as the benchmark. Each panel names its target and model.
Each point is one variant, not a gene mean or independent replicate. All variants are
shown without jitter or trimming; point density is not gene-balanced. Dashed lines
indicate identity, not fitted regressions. All models share axis limits within
each target, and both axes use log2 activity differences (edited minus reference).
Source: predictions_source.csv. Scatter marks are rasterized at 300 dpi in vector
exports; axis text remains editable. These plots alone do not establish superiority.
"""
    (output / "legends.md").write_text(legend, encoding="utf-8")
    contract = {
        "schema_version": 1, "status": "complete", "backend": "Python matplotlib",
        "claim": "Compare observed reporter-edit prediction errors and adaptation trajectories without prespecifying a winner.",
        "archetype": "quantitative grid", "scope": CAVEAT,
        "n_variants": len(run.variants), "n_source_genes": len(genes), "models": list(run.models),
        "family_held_out": False, "independent_external_test": False,
        "unlabeled_pretraining_may_include_test_genes": True, "training_seed": run.results["seed"],
        "experimental_replicate_uncertainty": False, "training_seed_uncertainty": False,
        "bootstrap": {"unit": "source_gene", "replicates": BOOTSTRAPS, "seed": SEED,
                      "rng": "numpy.default_rng", "interval": "percentile", "confidence_level": .95,
                      "quantile_method": "linear", "paired_across_models_and_targets": True,
                      "weighting": "mean_within_gene_then_equal_mean_across_sampled_genes_with_multiplicity",
                      "multiplicity_adjustment": "none_pointwise_intervals", "p_values": "not_computed"},
        "direction_accuracy": "mean_by_gene(sign(prediction) == sign(truth)); zero is a third sign",
        "paired_mse": "pretrained_minus_comparator; negative favors pretrained",
        "paired_comparators": list(comparison_models(run)), "model_styles": model_styles(run),
        "gatc_motif_baseline_present": GATC in run.models,
        "validation": {"same_variant_sets": True, "same_variant_gene_assignment": True,
                       "same_variant_truth": True, "summary_metrics_recomputed": True,
                       "complete_histories": True, "raw_train_test_split_reaudited": False},
        "inputs_relative_to_run": run.input_hashes,
        "analysis_script": "research/phytoadapt/reporter_analysis.py",
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "matplotlib": plt.matplotlib.__version__},
        "figures": {name: {"dimensions_inches": list(size), "exports": [f"{name}.{ext}" for ext in ("pdf", "svg", "png")]}
                    for name, size in figure_sizes(run).items()},
        "exports": {"png_dpi": 300, "svg_editable_text": True, "pdf_fonttype": 42},
        "source_csv": ["benchmark_source.csv", "paired_mse_source.csv", "gene_metrics_source.csv", "predictions_source.csv", "training_source.csv"],
        "legend": "legends.md",
    }
    (output / "figure_contract.json").write_text(json.dumps(contract, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return contract


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed reporter-transfer run")
    parser.add_argument("--output", required=True, type=Path, help="New analysis directory; refuse overwrite")
    args = parser.parse_args(argv)
    try:
        contract = analyze(args.run, args.output)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("Unable to write the analysis bundle; check destination access and available space")
    print(json.dumps({"status": contract["status"], "n_variants": contract["n_variants"],
                      "n_source_genes": contract["n_source_genes"], "contract": "figure_contract.json"}))


if __name__ == "__main__":
    main()
