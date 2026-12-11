import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from research.phytoadapt import reporter_analysis as analysis


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def completed_run(tmp_path):
    """Synthetic only: unequal gene sizes and nonidentical model histories."""
    root = tmp_path / "synthetic_run"
    root.mkdir()
    genes = ("geneA", "geneA", "geneA", "geneB", "geneC")
    truth = np.array([[1., -1.], [2., -2.], [0., 0.], [3., -3.], [-2., 2.]])
    errors = {
        analysis.PRETRAINED: np.array([[.1, .2], [.2, -.2], [0., 0.], [-1., 1.], [1., -1.]]),
        analysis.SCRATCH: np.array([[1., -.5], [-1., 1.], [.2, -.1], [-2., 2.], [3., -3.]]),
        analysis.RIDGE: np.array([[.2, -.1], [.2, .3], [0., 0.], [1.5, -1.5], [2., -2.]]),
        analysis.GATC: np.array([[.4, -.2], [.2, .1], [0., 0.], [1., -2.], [3., -1.]]),
        "Training mean": np.array([.3, -.3]) - truth,
        "Zero change": -truth,
    }
    result = {
        "audit": {"passed": True}, "scope": analysis.SCOPE, "seed": 42,
        "units": "published_log2_reporter_activity_difference",
        "selection": "source_gene_balanced_validation_MSE_only",
        "metric_weighting": "equal_source_gene_total_weight_except_explicitly_pooled_spearman",
        "replicate_uncertainty_available": False,
        "split_sizes": {"train": 12, "val": 6, "test": len(genes)}, "models": {},
        "private_input_path": str(tmp_path / "private_material"),
    }
    rows = []
    for model in analysis.MODEL_ORDER:
        prediction = truth + errors[model]
        if model == "Training mean":
            prediction = np.tile([.3, -.3], (len(genes), 1))
        test = {}
        for j, target in enumerate(analysis.TARGETS):
            grouped = []
            for gene in sorted(set(genes)):
                mask = np.array(genes) == gene
                residual = prediction[mask, j] - truth[mask, j]
                grouped.append([np.mean(residual ** 2), np.mean(np.abs(residual)),
                                np.mean(np.sign(prediction[mask, j]) == np.sign(truth[mask, j]))])
            test[target] = {"n_variants": len(genes), **dict(zip(analysis.METRICS, np.mean(grouped, axis=0).tolist()))}
        result["models"][model] = {"test": test}
        for i, gene in enumerate(genes):
            rows.append({"variant_id": str(i + 1), "source_gene": gene, "model": model,
                         **dict(zip(analysis.TARGETS, truth[i].tolist())),
                         **dict(zip(analysis.PREDICTION_COLUMNS, prediction[i].tolist()))})
    for model, n_epochs in ((analysis.PRETRAINED, 3), (analysis.SCRATCH, 2)):
        history = [{"epoch": i, "train_gene_balanced_huber": 1 / i,
                    "val_gene_balanced_mse": 2 / i,
                    "val_metrics": {target: {"mse": 2 / i} for target in analysis.TARGETS}}
                   for i in range(1, n_epochs + 1)]
        (root / model).mkdir()
        _write_json(root / model / "history.json", history)
        result["models"][model].update(best_epoch=n_epochs, completed_epochs=n_epochs, validation_mse=2 / n_epochs)
    _write_json(root / "results.json", result)
    _write_predictions(root / "test_predictions.csv", rows)
    return root


def test_source_gene_balancing_and_zero_direction():
    genes = ["many", "many", "many", "one"]
    truth = np.zeros((4, 2))
    prediction = np.array([[1., 0.], [1., 0.], [1., 0.], [3., 1.]])
    names, values, counts = analysis.gene_statistics(genes, truth, prediction)
    assert names.tolist() == ["many", "one"]
    assert counts.tolist() == [3, 1]
    np.testing.assert_allclose(values.mean(0), [[5., 2., 0.], [.5, .5, .5]])
    assert values[:, 0, 0].mean() != np.mean(prediction[:, 0] ** 2)


def test_alignment_does_not_depend_on_csv_order(completed_run):
    original = analysis.load_run(completed_run)
    path = completed_run / "test_predictions.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    np.random.default_rng(17).shuffle(rows)
    _write_predictions(path, rows)
    shuffled = analysis.load_run(completed_run)
    assert original.variants == shuffled.variants
    assert original.genes == shuffled.genes
    for model in original.models:
        np.testing.assert_array_equal(original.predictions[model], shuffled.predictions[model])


@pytest.mark.parametrize("mutation, message", [
    ("duplicate", "Duplicate"), ("missing", "variant sets"), ("variant", "variant sets"),
    ("gene", "source genes differ"), ("truth", "truths differ"),
    ("nan", "Nonfinite"), ("infinite", "Nonfinite"), ("empty", "numeric value"),
    ("model", "absent from completed"), ("truncated", "numeric value"),
])
def test_invalid_prediction_exports_rejected(completed_run, mutation, message):
    path = completed_run / "test_predictions.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    row = next(r for r in rows if r["model"] == analysis.SCRATCH)
    if mutation == "duplicate":
        rows.append(dict(row))
    elif mutation == "missing":
        rows.remove(row)
    else:
        key, value = {
            "variant": ("variant_id", "999"), "gene": ("source_gene", "wrong_gene"),
            "truth": ("delta_35S", "99"), "nan": ("predicted_35S", "nan"),
            "infinite": ("predicted_pTRP1", "inf"), "empty": ("predicted_35S", ""),
            "model": ("model", "unreported model"), "truncated": ("predicted_pTRP1", None),
        }[mutation]
        row[key] = value
    _write_predictions(path, rows)
    with pytest.raises(ValueError, match=message):
        analysis.load_run(completed_run)


@pytest.mark.parametrize("mutation, message", [
    ("partial", "results.json"), ("size", "test size"), ("metric", "Summary mismatch"),
    ("history_missing", "history.json"), ("history_length", "Incomplete training"),
    ("history_nonfinite", "Nonfinite"), ("history_epoch", "contiguous"),
    ("history_selected", "selected validation"), ("scope", "scope"),
])
def test_incomplete_or_inconsistent_runs_rejected(completed_run, mutation, message):
    path = completed_run / "results.json"
    result = json.loads(path.read_text())
    history_path = completed_run / analysis.PRETRAINED / "history.json"
    history = json.loads(history_path.read_text())
    if mutation == "partial":
        path.rename(completed_run / "partial_results.json")
    elif mutation == "history_missing":
        history_path.unlink()
    elif mutation.startswith("history_"):
        if mutation == "history_length":
            history.pop()
        elif mutation == "history_nonfinite":
            history[0]["train_gene_balanced_huber"] = float("nan")
        elif mutation == "history_epoch":
            history[0]["epoch"] = 2
        elif mutation == "history_selected":
            result["models"][analysis.PRETRAINED]["validation_mse"] = 100
            _write_json(path, result)
        _write_json(history_path, history)
    else:
        if mutation == "size":
            result["split_sizes"]["test"] += 1
        elif mutation == "metric":
            result["models"][analysis.RIDGE]["test"]["delta_35S"]["mse"] += 1
        elif mutation == "scope":
            result["scope"] = "external_stress_validation"
        _write_json(path, result)
    with pytest.raises(ValueError, match=message):
        analysis.load_run(completed_run)


def test_bootstrap_matches_explicit_cluster_resampling(completed_run):
    run = analysis.load_run(completed_run)
    stats = analysis.bootstrap_statistics(run)
    assert stats == analysis.bootstrap_statistics(run)
    genes = sorted(set(run.genes))
    mse = {}
    for model in run.models:
        mse[model] = np.array([np.mean((run.predictions[model][np.array(run.genes) == gene, 0]
                                      - run.truth[np.array(run.genes) == gene, 0]) ** 2) for gene in genes])
    rng = np.random.default_rng(42)
    indices = rng.integers(len(genes), size=(2000, len(genes)))
    for model in run.models:
        for j, target in enumerate(analysis.TARGETS):
            per_gene = []
            for gene in genes:
                selected = np.array(run.genes) == gene
                truth = run.truth[selected, j]
                prediction = run.predictions[model][selected, j]
                per_gene.append([np.mean((prediction - truth) ** 2), np.mean(np.abs(prediction - truth)),
                                 np.mean(np.sign(prediction) == np.sign(truth))])
            per_gene = np.asarray(per_gene)
            for k, metric in enumerate(analysis.METRICS):
                row = next(r for r in stats["metrics"] if (r["model"], r["target"], r["metric"]) == (model, target, metric))
                expected = np.quantile(per_gene[:, k][indices].mean(1), [.025, .975])
                np.testing.assert_allclose([row["ci_low"], row["ci_high"]], expected)
                assert row["estimate"] == pytest.approx(per_gene[:, k].mean())
    for comparator in (analysis.RIDGE, analysis.GATC, analysis.SCRATCH):
        row = next(r for r in stats["comparisons"] if r["target"] == "delta_35S" and r["comparator"] == comparator)
        difference = mse[analysis.PRETRAINED] - mse[comparator]
        expected = np.quantile(difference[indices].mean(1), [.025, .975])
        np.testing.assert_allclose([row["ci_low"], row["ci_high"]], expected)
        assert row["estimate"] == pytest.approx(difference.mean())
        assert row["estimate"] < 0
        assert (row["n_genes"], row["n_variants"], row["bootstrap_replicates"], row["seed"]) == (3, 5, 2000, 42)


def test_identical_models_have_exactly_zero_paired_interval(completed_run):
    run = analysis.load_run(completed_run)
    run.predictions[analysis.RIDGE] = run.predictions[analysis.PRETRAINED].copy()
    stats = analysis.bootstrap_statistics(run)
    for row in stats["comparisons"]:
        if row["comparator"] == analysis.RIDGE:
            assert row["estimate"] == row["ci_low"] == row["ci_high"] == 0


def test_single_gene_ci_rejected(completed_run):
    run = analysis.load_run(completed_run)
    run.genes = ("only_gene",) * len(run.genes)
    with pytest.raises(ValueError, match="at least two"):
        analysis.bootstrap_statistics(run)


def test_generate_synthetic_bundle_and_public_paths(completed_run, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    output = tmp_path / "synthetic_figures"
    analysis.main(["--run", str(completed_run), "--output", str(output)])
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "complete"
    contract = json.loads((output / "figure_contract.json").read_text())
    assert contract["bootstrap"]["replicates"] == 2000
    assert contract["bootstrap"]["paired_across_models_and_targets"]
    assert contract["family_held_out"] is False
    assert contract["n_source_genes"] == 3
    assert contract["n_variants"] == 5
    assert set(contract["inputs_relative_to_run"]) == {
        "results.json", "test_predictions.csv", f"{analysis.PRETRAINED}/history.json", f"{analysis.SCRATCH}/history.json"}
    assert all(not Path(name).is_absolute() for name in contract["inputs_relative_to_run"])
    expected = {"figure_contract.json", "legends.md", *contract["source_csv"]}
    from matplotlib import image
    for name in contract["figures"]:
        for extension in ("pdf", "svg", "png"):
            path = output / f"{name}.{extension}"
            expected.add(path.name)
            assert path.stat().st_size > 1000
        assert (output / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        tree = ET.parse(output / f"{name}.svg")
        assert tree.findall(".//{http://www.w3.org/2000/svg}text")
        pixels = image.imread(output / f"{name}.png")
        assert pixels[:, :, :3].std() > .03
    assert {path.name for path in output.iterdir()} == expected
    for path in output.iterdir():
        if path.suffix in {".csv", ".json", ".md", ".svg"}:
            assert str(tmp_path) not in path.read_text()
    legend = (output / "legends.md").read_text()
    assert "not family/homology-held-out" in legend
    assert "not a same-metric" in legend
    assert "Variants are not independent" in legend
    assert "overlapping YVGATCBR" in legend
    assert analysis.GATC in contract["paired_comparators"]
    assert contract["gatc_motif_baseline_present"] is True
    svg = (output / "heldout_predictions.svg").read_text()
    for model in analysis.MODEL_ORDER:
        assert analysis.LABELS[model] in svg
    with (output / "training_source.csv").open() as handle:
        curves = list(csv.DictReader(handle))
    assert len(curves) == 5
    assert sum(row["selected_epoch"] == "True" for row in curves) == 2
    with (output / "predictions_source.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    chosen = [r for r in rows if r["model"] == analysis.PRETRAINED and r["target"] == "delta_35S"]
    for gene in set(r["source_gene"] for r in chosen):
        assert sum(float(r["gene_balanced_weight"]) for r in chosen if r["source_gene"] == gene) == pytest.approx(1 / 3)


def test_no_output_written_for_incomplete_run(completed_run, tmp_path):
    (completed_run / "test_predictions.csv").unlink()
    output = tmp_path / "no_partial_output"
    with pytest.raises(ValueError, match="test_predictions.csv"):
        analysis.analyze(completed_run, output)
    assert not output.exists()


def test_scratch_only_evaluation_is_not_a_complete_comparison(completed_run):
    path = completed_run / "results.json"
    result = json.loads(path.read_text())
    del result["models"][analysis.PRETRAINED]
    _write_json(path, result)
    with pytest.raises(ValueError, match="include pretrained"):
        analysis.load_run(completed_run)


def test_existing_destination_is_never_overwritten(completed_run, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "preserve.txt"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError, match="Refusing existing"):
        analysis.analyze(completed_run, output)
    assert sentinel.read_text() == "preserve"


def test_additional_models_are_accepted_and_styled(completed_run):
    result_path = completed_run / "results.json"
    result = json.loads(result_path.read_text())
    additional = "Additional sequence baseline"
    result["models"][additional] = result["models"][analysis.RIDGE]
    _write_json(result_path, result)
    prediction_path = completed_run / "test_predictions.csv"
    with prediction_path.open() as handle:
        rows = list(csv.DictReader(handle))
    rows += [{**row, "model": additional} for row in rows if row["model"] == analysis.RIDGE]
    _write_predictions(prediction_path, rows)
    run = analysis.load_run(completed_run)
    assert run.models[-1] == additional
    assert additional in analysis.model_styles(run)
    stats = analysis.bootstrap_statistics(run, replicates=20)
    assert sum(row["model"] == additional for row in stats["metrics"]) == 6


def test_constant_nonzero_predictions_do_not_require_spearman(completed_run):
    result_path = completed_run / "results.json"
    result = json.loads(result_path.read_text())
    for target in analysis.TARGETS:
        result["models"]["Training mean"]["test"][target]["pooled_spearman"] = None
    _write_json(result_path, result)
    run = analysis.load_run(completed_run)
    assert np.all(np.ptp(run.predictions["Training mean"], axis=0) == 0)
    stats = analysis.bootstrap_statistics(run, replicates=20)
    assert all(np.isfinite(row["estimate"]) for row in stats["metrics"])
