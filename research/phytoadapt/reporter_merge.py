"""Merge two completed reporter evaluations without fitting or selecting models.

Requires the exact prepared JSONL records and one initialization per input run.
Shared baseline predictions and summaries must be exactly numerically equal.
Histories retain their recorded selected epochs. No checkpoint is read or copied.
Public provenance uses basenames; distinct input worker/checkpoint hashes remain
separate. Architecture compatibility cannot be verified from these exports alone.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

SCRATCH = "PhytoAdaptFM_from_scratch"
PRETRAINED = "PhytoAdaptFM_pretrained"
BASELINES = ("Zero change", "Training mean", "Exact 4-mer Ridge", "GATC motif Ridge")
COLUMNS = ("variant_id", "source_gene", "model", "delta_35S", "delta_pTRP1",
           "predicted_35S", "predicted_pTRP1")
SHARED = ("records_sha256", "training", "audit", "split_sizes", "seed", "scope",
          "units", "selection", "metric_weighting", "replicate_uncertainty_available",
          "dropout_during_adaptation")
POLICY = {
    "scope": "development_regulatory_sequence_intervention_not_stress_gene_benchmark",
    "units": "published_log2_reporter_activity_difference",
    "selection": "source_gene_balanced_validation_MSE_only",
    "metric_weighting": "equal_source_gene_total_weight_except_explicitly_pooled_spearman",
    "replicate_uncertainty_available": False,
    "dropout_during_adaptation": False,
    "seed": 42,
}


def digest(content):
    return hashlib.sha256(content).hexdigest()


def finite(value):
    if isinstance(value, bool):
        raise ValueError("Boolean outcome")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite outcome")
    return number


def parse_json(content):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject(value):
        raise ValueError("Nonfinite JSON number")

    value = json.loads(content, object_pairs_hook=pairs, parse_constant=reject)
    # Also reject overflow such as 1e999, not just literal NaN/Infinity.
    json.dumps(value, allow_nan=False)
    return value


def public_value(value, key=""):
    """Strip filesystem locations without changing DOI or HTTP(S) identifiers."""
    if isinstance(value, dict):
        return {public_value(name): public_value(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [public_value(item, key) for item in value]
    if isinstance(value, str):
        path_key = key.endswith(("_path", "_directory", "_filename")) or key in {
            "path", "directory", "filename", "checkpoint", "records", "output", "run"}
        if path_key and "://" not in value and ("/" in value or "\\" in value):
            return value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        pattern = r"(?<![\w:/])(?:~?/|\.{1,2}/|[A-Za-z]:[\\/])[^\s\"<>]+"
        return re.sub(pattern, lambda match: match[0].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1], value)
    return value


def json_bytes(value):
    return (json.dumps(public_value(value), indent=2, allow_nan=False) + "\n").encode()


def read_run(directory, initialization):
    """Read only the completed export, manifest, predictions and named history."""
    directory = Path(directory)
    paths = {"results": directory / "results.json",
             "manifest": directory / "training_manifest.json",
             "predictions": directory / "test_predictions.csv",
             "history": directory / initialization / "history.json"}
    raw = {key: path.read_bytes() for key, path in paths.items()}
    result, manifest = (parse_json(raw[key]) for key in ("results", "manifest"))
    for key in (*SHARED, "worker_sha256", "pretraining_checkpoint_sha256"):
        if key not in result or key not in manifest or result[key] != manifest[key]:
            raise ValueError(f"Manifest/result mismatch: {key}")
    for key, value in POLICY.items():
        if type(result[key]) is not type(value) or result[key] != value:
            raise ValueError(f"Unsupported evaluation policy: {key}")
    if result["audit"].get("passed") is not True:
        raise ValueError("Split audit did not pass")
    for key in ("records_sha256", "worker_sha256", "pretraining_checkpoint_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", result[key]):
            raise ValueError(f"Invalid hash: {key}")
    training = result["training"]
    for key in ("epochs", "patience", "batch_size", "seed"):
        if type(training.get(key)) is not int or training[key] < 1:
            raise ValueError(f"Invalid training parameter: {key}")
    if training["seed"] != result["seed"] or finite(training["learning_rate"]) <= 0:
        raise ValueError("Invalid training seed or learning rate")
    models = result["models"]
    if set(models) != {*BASELINES, initialization}:
        raise ValueError("Expected four shared baselines and exactly one named initialization")
    for split in ("train", "val", "test"):
        size = result["split_sizes"].get(split)
        if type(size) is not int or size < 1:
            raise ValueError("Invalid split size")

    predictions = {model: {} for model in models}
    reader = csv.DictReader(io.StringIO(raw["predictions"].decode("utf-8")))
    if reader.fieldnames is None or len(reader.fieldnames) != len(COLUMNS) or set(reader.fieldnames) != set(COLUMNS):
        raise ValueError("Unexpected prediction columns")
    for row in reader:
        if None in row or any(row.get(key) in (None, "") for key in COLUMNS):
            raise ValueError("Incomplete prediction row")
        model, variant = row["model"], row["variant_id"]
        if model not in predictions or not variant.isdecimal() or str(int(variant)) != variant:
            raise ValueError("Invalid prediction model or variant")
        if variant in predictions[model]:
            raise ValueError("Duplicate model/variant prediction")
        if not re.fullmatch(r"AT[1-5CM]G[0-9]{5}", row["source_gene"]):
            raise ValueError("Invalid source gene")
        predictions[model][variant] = (row["source_gene"], *(finite(row[key]) for key in COLUMNS[3:]))
    reference = {variant: values[:3] for variant, values in predictions[initialization].items()}
    if len(reference) != result["split_sizes"]["test"]:
        raise ValueError("Test prediction count mismatch")
    for model, indexed in predictions.items():
        if {variant: values[:3] for variant, values in indexed.items()} != reference:
            raise ValueError("Cross-model test identities, genes or labels differ")
        for target in COLUMNS[3:5]:
            if models[model]["test"][target]["n_variants"] != len(reference):
                raise ValueError("Summary prediction count mismatch")

    history = parse_json(raw["history"])
    fit = models[initialization]
    if not isinstance(history, list) or not history or fit["completed_epochs"] != len(history):
        raise ValueError("Incomplete history")
    if len(history) > training["epochs"]:
        raise ValueError("History exceeds declared training budget")
    for epoch, row in enumerate(history, 1):
        if type(row.get("epoch")) is not int or row["epoch"] != epoch:
            raise ValueError("History epochs must be contiguous")
        for key in ("train_gene_balanced_huber", "val_gene_balanced_mse"):
            if finite(row[key]) < 0:
                raise ValueError("Negative history loss")
    selected = fit["best_epoch"]
    if type(selected) is not int or not 1 <= selected <= len(history):
        raise ValueError("Recorded selected epoch absent from history")
    if finite(fit["validation_mse"]) != finite(history[selected - 1]["val_gene_balanced_mse"]):
        raise ValueError("Recorded selected validation score differs from history")
    if "source_manifest" in fit:
        for key in ("records_sha256", "training"):
            if fit["source_manifest"].get(key) != result[key]:
                raise ValueError(f"Reused fit provenance mismatch: {key}")
    if initialization == SCRATCH and fit.get("pretraining_epoch") is not None:
        raise ValueError("Scratch fit claims a pretraining epoch")
    if initialization == PRETRAINED and (type(fit.get("pretraining_epoch")) is not int or fit["pretraining_epoch"] < 1):
        raise ValueError("Missing pretrained epoch")
    return {"directory": directory, "paths": paths, "raw": raw, "results": result,
            "predictions": predictions, "history": history, "initialization": initialization}


def audit_prepared(content, result):
    if digest(content) != result["records_sha256"]:
        raise ValueError("Prepared records hash mismatch")
    counts, seen, genes, groups, test = Counter(), set(), set(), {}, {}
    for line in content.splitlines():
        row = parse_json(line)
        variant, split = str(row["variant_id"]), row["split"]
        if variant in seen or split not in {"train", "val", "test"}:
            raise ValueError("Invalid prepared variant or split")
        seen.add(variant)
        counts[split] += 1
        genes.add(row["source_gene"])
        for key, value in (("gene", row["source_gene"]), ("parent", row["parent_id"]),
                           ("sequence", row["ref_sequence"]), ("sequence", row["alt_sequence"])):
            if groups.setdefault((key, value), split) != split:
                raise ValueError("Prepared gene, parent or sequence crosses splits")
        if split == "test":
            test[variant] = (row["source_gene"], *(finite(row[key]) for key in COLUMNS[3:5]))
    if dict(counts) != result["split_sizes"] or len(seen) != result["audit"]["rows"] or len(genes) != result["audit"]["source_genes"]:
        raise ValueError("Prepared split audit differs from run")
    return test


def merge_runs(scratch, pretrained, records, output):
    output, records = Path(output), Path(records)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refusing existing merge destination")
    runs = [read_run(scratch, SCRATCH), read_run(pretrained, PRETRAINED)]
    left, right = (run["results"] for run in runs)
    for key in SHARED:
        if left[key] != right[key]:
            raise ValueError(f"Cross-run mismatch: {key}")
    record_bytes = records.read_bytes()
    expected = audit_prepared(record_bytes, left)
    for run in runs:
        observed = {key: value[:3] for key, value in run["predictions"][run["initialization"]].items()}
        if observed != expected:
            raise ValueError("Exported test identities, genes or labels differ from prepared records")
    for model in BASELINES:
        if runs[0]["predictions"][model] != runs[1]["predictions"][model]:
            raise ValueError(f"Shared baseline predictions differ: {model}")
        if left["models"][model] != right["models"][model]:
            raise ValueError(f"Shared baseline summaries differ: {model}")

    models = {name: left["models"][name] for name in (*BASELINES, SCRATCH)}
    models[PRETRAINED] = right["models"][PRETRAINED]
    result = {key: left[key] for key in SHARED}
    result.update({"models": models, "analysis_only": True, "merge_model_selection": False,
                   "merge_provenance": "merge_provenance.json"})
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(COLUMNS)
    for model in models:
        run = runs[1] if model == PRETRAINED else runs[0]
        for variant in sorted(expected, key=int):
            gene, *values = run["predictions"][model][variant]
            writer.writerow([variant, gene, model, *values])
    exports = {Path("results.json"): json_bytes(result),
               Path("test_predictions.csv"): buffer.getvalue().encode()}
    for run in runs:
        exports[Path(run["initialization"]) / "history.json"] = json_bytes(run["history"])
    provenance = {
        "schema_version": 1, "analysis_only": True, "model_selection_performed": False,
        "weights_read_or_copied": False, "architecture_verified": False,
        "baseline_equality": "exact numeric predictions and exact parsed summaries",
        "prepared_records": {"name": records.name, "sha256": digest(record_bytes)},
        "worker": {"name": Path(__file__).name, "sha256": digest(Path(__file__).read_bytes())},
        "inputs": [{"run": run["directory"].name, "initialization": run["initialization"],
                    "files": {key: {"name": path.name, "sha256": digest(run["raw"][key])}
                              for key, path in run["paths"].items()},
                    "worker_sha256": run["results"]["worker_sha256"],
                    "pretraining_checkpoint_sha256": run["results"]["pretraining_checkpoint_sha256"]}
                   for run in runs],
        "checks": {"records_hashes": True, "training_parameters": True,
                   "raw_split_audit": True, "test_labels": True, "shared_baselines": True,
                   "recorded_epochs_preserved": True},
        "outputs": [{"name": path.name, "model": path.parent.name if path.parent != Path(".") else None,
                     "sha256": digest(content)} for path, content in exports.items()],
        "history_copy": "JSON values preserved except basename-only filesystem path redaction",
    }
    # Detect active writers before publishing a bundle; never consume partial_results.
    for run in runs:
        for key, path in run["paths"].items():
            if path.read_bytes() != run["raw"][key]:
                raise ValueError("Input run changed during merge")
    if records.read_bytes() != record_bytes:
        raise ValueError("Prepared records changed during merge")
    output.mkdir(parents=True, exist_ok=False)
    for path, content in exports.items():
        if path.name == "results.json":
            continue
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        with (output / path).open("xb") as handle:
            handle.write(content)
    with (output / "merge_provenance.json").open("xb") as handle:
        handle.write(json_bytes(provenance))
    with (output / "results.json").open("xb") as handle:
        handle.write(exports[Path("results.json")])
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        provenance = merge_runs(args.scratch, args.pretrained, args.records, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(public_value(str(exc)))
    print(json.dumps({"analysis_only": True, "output": args.output.name,
                      "records_sha256": provenance["prepared_records"]["sha256"]}))


if __name__ == "__main__":
    main()
