from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("research"))
    args = p.parse_args()
    root = args.root
    manifests = ["downloads.json", "pasrga_retry.json", "atlas_downloads.json", "atlas_downloads_proxy.json", "model_downloads.json", "metadata_downloads.json", "dryad_direct_retry.json", "dryad_public_retry.json", "baseline_downloads.json", "author_code_downloads.json"]
    attempts = defaultdict(list)
    for name in manifests:
        path = root / "reports" / name
        if path.exists():
            for row in json.loads(path.read_text()):
                attempts[(row["resource"], row["file"])].append({**row, "manifest": name})
    records = []
    for (resource, filename), logs in sorted(attempts.items()):
        paths = [root / "data" / kind / resource / filename for kind in ("public", "models")]
        existing = [path for path in paths if path.is_file()]
        item = {"resource": resource, "file": filename, "admitted_to_production_training": False}
        if len(existing) == 1:
            path = existing[0]
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            matches = [row for row in logs if row.get("sha256") == sha and row["status"] == "downloaded_validated"]
            item.update(status="acquired_hash_verified" if matches else "hash_or_manifest_mismatch", bytes=path.stat().st_size, sha256=sha, kind=path.parent.parent.name)
        elif not existing:
            item.update(status="not_acquired", errors=sorted({row.get("error", "unknown") for row in logs if row["status"] == "failed"}))
        else:
            item["status"] = "ambiguous_duplicate_paths"
        records.append(item)
    summary = {
        "acquired_data_metadata_files": sum(r["status"] == "acquired_hash_verified" and r["kind"] == "public" for r in records),
        "acquired_model_files": sum(r["status"] == "acquired_hash_verified" and r["kind"] == "models" for r in records),
        "not_acquired_files": sum(r["status"] == "not_acquired" for r in records),
        "artifacts": records,
    }
    for dirname, scope in [("engineering_pilot_20261211_nocache", "scratch_engineering"), ("frozen_backbone_integration_20261211", "backbone_integration_engineering")]:
        path = root / "runs" / dirname
        if (path / "completed.json").exists():
            metadata = json.loads((path / "completed.json").read_text())
            with (path / "history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            summary[scope] = {"manifest": metadata, "history": history, "not_comparable_with_other_engineering_run": True}
    path = root / "data/embeddings/plantcad2_verified5.json"
    if path.exists():
        summary["backbone_embedding_verification"] = json.loads(path.read_text())
    path = root / "private/tests.xml"
    if path.exists():
        suites = ET.parse(path).getroot()
        suite = suites if suites.tag == "testsuite" else suites.find("testsuite")
        summary["tests"] = {key: suite.attrib[key] for key in ("tests", "failures", "errors", "skipped", "time")}
    summary.update(new_functional_external_performance=None, current_phase="development_and_dataset_audit", complete_foundation_model_training=False)
    (root / "reports/current_status.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"artifacts", "scratch_engineering", "backbone_integration_engineering", "backbone_embedding_verification"}}))


if __name__ == "__main__":
    main()
