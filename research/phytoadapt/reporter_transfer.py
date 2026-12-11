from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.nn import functional as F

from research.phytoadapt.data import collate_raw
from research.phytoadapt.encode import load_representation
from research.phytoadapt.model import PhytoAdaptConfig, PhytoAdaptFM
from research.phytoadapt.pretrain import atomic_checkpoint, atomic_json

TARGETS = ("delta_35S", "delta_pTRP1")


def gene_weights(rows):
    counts = Counter(row["source_gene"] for row in rows)
    weights = np.asarray([1. / counts[row["source_gene"]] for row in rows])
    return weights / weights.mean()


def metrics(y, prediction, weights=None):
    result = {}
    for index, name in enumerate(TARGETS):
        truth, score = y[:, index], prediction[:, index]
        variable = np.ptp(truth) > 0 and np.ptp(score) > 0
        result[name] = {"n_variants": len(truth), "mse": float(mean_squared_error(truth, score, sample_weight=weights)), "mae": float(mean_absolute_error(truth, score, sample_weight=weights)), "r2": float(r2_score(truth, score, sample_weight=weights)) if np.ptp(truth) > 0 else None, "pooled_spearman": float(spearmanr(truth, score).statistic) if variable else None, "direction_accuracy": float(np.average(np.sign(truth) == np.sign(score), weights=weights))}
    return result


def sequence_features(rows, k=4):
    words = {"".join(word): i for i, word in enumerate(itertools.product("ACGT", repeat=k))}
    result = np.zeros((len(rows), len(words) * 2), dtype=np.float64)
    for i, row in enumerate(rows):
        pair = []
        for key in ("ref_sequence", "alt_sequence"):
            sequence = row[key]
            vector = np.zeros(len(words))
            for start in range(len(sequence) - k + 1):
                vector[words[sequence[start:start + k]]] += 1
            pair.append(vector / max(1, len(sequence) - k + 1))
        result[i] = np.concatenate([pair[0], pair[1] - pair[0]])
    return result


def motif_features(rows):
    motif = re.compile(r"(?=([CT][ACG]GATC[CGT][AG]))")
    return np.asarray([[len(list(motif.finditer(row["ref_sequence"]))), len(list(motif.finditer(row["alt_sequence"]))) - len(list(motif.finditer(row["ref_sequence"]))), len(row["alt_sequence"]) - len(row["ref_sequence"])] for row in rows], dtype=float)


def audit_records(rows):
    groups = {key: {} for key in ("source_gene", "parent_id", "ref_sequence", "alt_sequence")}
    seen = set()
    sequences = {}
    for row in rows:
        if row["variant_id"] in seen or row["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid variant identity or split")
        seen.add(row["variant_id"])
        if any(not row.get(key) or set(row[key]) - set("ACGT") for key in ("ref_sequence", "alt_sequence")):
            raise ValueError("Invalid reporter sequence")
        if any(not math.isfinite(row[key]) for key in TARGETS):
            raise ValueError("Reporter outcomes must be complete finite matched deltas")
        for key, index in groups.items():
            index.setdefault(row[key], set()).add(row["split"])
        for key in ("ref_sequence", "alt_sequence"):
            sequences.setdefault(row[key], set()).add(row["split"])
    if any(len(splits) > 1 for index in groups.values() for splits in index.values()):
        raise ValueError("Reporter gene, parent or sequence crosses partitions")
    if any(len(splits) > 1 for splits in sequences.values()):
        raise ValueError("Reference/alternative sequence crosses partitions")
    return {"passed": True, "rows": len(rows), "source_genes": len(groups["source_gene"]), "interpretation": "same_study_reporter_label_gene_holdout_not_unseen_pretraining_genes_or_external_species"}


def predict_pair(model, rows, device):
    expanded = [{"record_id": str(row["variant_id"]) + suffix, "sequence": row[key], "protein_sequence": ""} for key, suffix in (("ref_sequence", "_ref"), ("alt_sequence", "_alt")) for row in rows]
    batch = collate_raw(expanded, 2048, 4, model.config.dna_patch, model.config.protein_patch)
    programs, _, _, _, memory, missing = model.encode(batch["dna"].to(device), batch["protein"].to(device))
    values = []
    for backbone in range(2):
        context = torch.zeros(len(expanded), model.config.context_dim, device=device)
        context[:, backbone] = 1.
        context[:, 2] = 1.
        state, query, _ = model.conditions.state(programs, context, memory, missing)
        potential = model.conditions.readout(torch.cat([state, query], -1))[:, 0]
        values.append(potential[len(rows):] - potential[:len(rows)])
    return torch.stack(values, -1)


def predict(model, rows, device, batch_size):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([predict_pair(model, rows[i:i + batch_size], device).float().cpu().numpy() for i in range(0, len(rows), batch_size)])


def fit_model(model, train, val, args, name, device):
    for module in (model.function_head, model.stress_head, model.base_head, model.residue_head, model.dna_decode, model.protein_decode, model.conditions.action, model.conditions.phenotype, model.protein_stem):
        module.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=.05)
    target = np.asarray([[r[key] for key in TARGETS] for r in train], dtype=np.float32)
    val_target = np.asarray([[r[key] for key in TARGETS] for r in val], dtype=np.float32)
    train_weights, val_weights = gene_weights(train), gene_weights(val)
    rng = np.random.default_rng(42)
    best, patience, history = float("inf"), 0, []
    destination = args.output / name
    destination.mkdir()
    for epoch in range(args.epochs):
        model.eval()
        order = rng.permutation(len(train))
        losses = []
        for offset in range(0, len(order), args.batch_size):
            index = order[offset:offset + args.batch_size]
            batch = [train[i] for i in index]
            prediction = predict_pair(model, batch, device)
            per_record = F.smooth_l1_loss(prediction, torch.tensor(target[index], device=device), reduction="none").mean(-1)
            loss = (per_record * torch.tensor(train_weights[index], device=device, dtype=per_record.dtype)).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite reporter loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()) * len(index))
        validation = predict(model, val, device, args.batch_size)
        score = float(mean_squared_error(val_target, validation, sample_weight=val_weights))
        row = {"epoch": epoch + 1, "train_gene_balanced_huber": sum(losses) / len(train), "val_gene_balanced_mse": score, "val_metrics": metrics(val_target, validation, val_weights)}
        history.append(row)
        atomic_json(destination / "history.json", history)
        if score < best - 1e-6:
            best, patience = score, 0
            atomic_checkpoint(destination / "best.pt", {"state_dict": model.state_dict(), "epoch": epoch + 1, "config": vars(model.config), "reporter_context_schema": ["35S_backbone", "pTRP1_backbone", "downstream_intron_reporter"], "task": "matched_reporter_log2_activity_delta", "no_stress_functional_claim": True})
        else:
            patience += 1
        print(json.dumps({"model": name, **row}), flush=True)
        if patience >= args.patience:
            break
    checkpoint = torch.load(destination / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model, {"best_epoch": checkpoint["epoch"], "validation_mse": best, "completed_epochs": len(history)}


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(device)
        if free < (args.memory_gib + 6) * 2**30:
            raise RuntimeError("Insufficient memory reserve")
        torch.cuda.set_per_process_memory_fraction(args.memory_gib * 2**30 / total, device)
    rows = [json.loads(line) for line in args.records.read_text().splitlines()]
    audit = audit_records(rows)
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "val", "test")}
    if any(not values for values in split.values()):
        raise ValueError("Reporter partitions must be nonempty")
    target = {name: np.asarray([[r[key] for key in TARGETS] for r in values]) for name, values in split.items()}
    weights = {name: gene_weights(values) for name, values in split.items()}
    features = {name: sequence_features(values) for name, values in split.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"audit": audit, "seed": 42, "scope": "development_regulatory_sequence_intervention_not_stress_gene_benchmark", "units": "published_log2_reporter_activity_difference", "replicate_uncertainty_available": False, "dropout_during_adaptation": False, "selection": "source_gene_balanced_validation_MSE_only", "metric_weighting": "equal_source_gene_total_weight_except_explicitly_pooled_spearman", "models": {}}
    result.update({"records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(), "pretraining_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "split_sizes": {key: len(value) for key, value in split.items()}, "training": {"epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size, "learning_rate": args.learning_rate, "seed": 42}})
    atomic_json(args.output / "training_manifest.json", {key: value for key, value in result.items() if key != "models"})
    predictions = {}
    for name, value in (("Zero change", np.zeros(2)), ("Training mean", np.average(target["train"], axis=0, weights=weights["train"]))):
        prediction = np.tile(value, (len(split["test"]), 1))
        predictions[name] = prediction
        result["models"][name] = {"test": metrics(target["test"], prediction, weights["test"])}
    best, ridge = float("inf"), None
    for alpha in (.01, .1, 1., 10., 100.):
        candidate = Ridge(alpha=alpha).fit(features["train"], target["train"], sample_weight=weights["train"])
        score = mean_squared_error(target["val"], candidate.predict(features["val"]), sample_weight=weights["val"])
        if score < best:
            best, ridge = score, candidate
    prediction = ridge.predict(features["test"])
    predictions["Exact 4-mer Ridge"] = prediction
    result["models"]["Exact 4-mer Ridge"] = {"alpha": ridge.alpha, "validation_mse": float(best), "test": metrics(target["test"], prediction, weights["test"])}
    motif = {name: motif_features(values) for name, values in split.items()}
    best, ridge = float("inf"), None
    for alpha in (.01, .1, 1., 10., 100.):
        candidate = Ridge(alpha=alpha).fit(motif["train"], target["train"], sample_weight=weights["train"])
        score = mean_squared_error(target["val"], candidate.predict(motif["val"]), sample_weight=weights["val"])
        if score < best:
            best, ridge = score, candidate
    prediction = ridge.predict(motif["test"])
    predictions["GATC motif Ridge"] = prediction
    result["models"]["GATC motif Ridge"] = {"alpha": ridge.alpha, "features": ["reference_motif_count", "motif_count_delta", "length_delta"], "motif_source": "10.1038/s41588-024-01907-3", "validation_mse": float(best), "test": metrics(target["test"], prediction, weights["test"])}
    started = time.monotonic()
    for initialization in args.initializations:
        name = "PhytoAdaptFM_" + initialization
        torch.manual_seed(42)
        model, manifest, epoch = load_representation(args.checkpoint, device)
        if name.endswith("from_scratch"):
            del model
            torch.manual_seed(42)
            model = PhytoAdaptFM(PhytoAdaptConfig(**manifest["config"])).to(device)
        if args.reuse_fits:
            original = json.loads((args.reuse_fits / "training_manifest.json").read_text())
            for key in ("records_sha256", "training"):
                if original[key] != result[key]:
                    raise ValueError(f"Saved fit provenance mismatch: {key}")
            if initialization == "pretrained" and original["pretraining_checkpoint_sha256"] != result["pretraining_checkpoint_sha256"]:
                raise ValueError("Saved pretrained fit used a different representation")
            source = args.reuse_fits / name
            saved = torch.load(source / "best.pt", map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"], strict=True)
            history = json.loads((source / "history.json").read_text())
            selected = min(history, key=lambda row: row["val_gene_balanced_mse"])
            if saved["epoch"] != selected["epoch"]:
                raise ValueError("Saved checkpoint does not match validation-selected epoch")
            shutil.copytree(source, args.output / name)
            fit = {"best_epoch": saved["epoch"], "validation_mse": selected["val_gene_balanced_mse"], "completed_epochs": len(history), "reused_fit": True, "fit_checkpoint_sha256": hashlib.sha256((source / "best.pt").read_bytes()).hexdigest(), "source_manifest": original}
        else:
            model, fit = fit_model(model, split["train"], split["val"], args, name, device)
        prediction = predict(model, split["test"], device, args.batch_size)
        predictions[name] = prediction
        result["models"][name] = {**fit, "pretraining_epoch": epoch if name.endswith("pretrained") else None, "test": metrics(target["test"], prediction, weights["test"])}
        atomic_json(args.output / "partial_results.json", result)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result["elapsed_seconds"] = time.monotonic() - started
    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
    atomic_json(args.output / "results.json", result)
    with (args.output / "test_predictions.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant_id", "source_gene", "model", *TARGETS, "predicted_35S", "predicted_pTRP1"])
        for name, predicted in predictions.items():
            for row, truth, score in zip(split["test"], target["test"], predicted):
                writer.writerow([row["variant_id"], row["source_gene"], name, *truth, *score])
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--memory-gib", type=float, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--initializations", nargs="+", choices=("pretrained", "from_scratch"), default=["pretrained", "from_scratch"])
    parser.add_argument("--reuse-fits", type=Path)
    run(parser.parse_args())
