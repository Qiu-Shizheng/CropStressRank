from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def load(root, relative, hashes):
    content = (root / relative).read_bytes()
    hashes[relative] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("research"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hashes, summaries = {}, {}
    fields = ("status", "config", "records_sha256", "parameters", "optimized_parameters",
              "trained_tasks", "untrained_tasks", "samples", "training", "completed_epochs",
              "best_epoch", "best_macro_validation_reconstruction", "elapsed_seconds",
              "peak_allocated_gib", "peak_reserved_gib", "development_only")
    for key, relative in (("diagnostic", "runs/phytoadapt_sequence_v1/completed.json"),
                          ("coverage", "runs/phytoadapt_sequence_coverage_v2/completed.json")):
        record = load(args.root, relative, hashes)
        if record["status"] != "representation_pretraining_complete":
            raise ValueError("Sequence run incomplete")
        summaries[key] = {field: record[field] for field in fields if field in record}
    if summaries["diagnostic"]["config"] != summaries["coverage"]["config"]:
        raise ValueError("Architecture differs between completed sequence runs")
    reporter = load(args.root, "runs/phytoadapt_reporter_comparison_v1/results.json", hashes)
    if reporter["audit"]["passed"] is not True:
        raise ValueError("Reporter audit failed")
    reporter_fields = ("audit", "seed", "scope", "units", "selection", "metric_weighting",
                       "split_sizes", "training", "records_sha256")
    reporter_summary = {field: reporter[field] for field in reporter_fields}
    model_fields = ("test", "alpha", "features", "motif_source", "best_epoch", "completed_epochs",
                    "validation_mse", "pretraining_epoch")
    reporter_summary["models"] = {name: {key: value[key] for key in model_fields if key in value}
                                   for name, value in reporter["models"].items()}
    inference = load(args.root, "runs/phytoadapt_encode_coverage.json", hashes)
    result = {"model": "PhytoAdaptFM", "status": "development_experiments_completed_not_functionally_validated",
              "public_encoder_weights_used": False, "sequence_runs": summaries,
              "reporter_transfer": reporter_summary, "encoding_integration": inference,
              "external_functional_performance": None, "stress_type_performance": None,
              "new_similarity_partition_trained": False,
              "interpretation": "Masked-sequence pretraining has not improved this reporter task over the same randomly initialized architecture. All comparisons are retained; these are not stress-gene classification results.",
              "input_artifact_sha256": hashes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"model": result["model"], "status": result["status"]}))


if __name__ == "__main__":
    main()
