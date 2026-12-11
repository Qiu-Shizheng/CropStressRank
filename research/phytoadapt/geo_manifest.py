from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from urllib.parse import urlparse


def parse_soft(path):
    samples = []
    current = None
    with gzip.open(path, "rt") as handle:
        for line in handle:
            key, sep, value = line.rstrip("\n").partition(" = ")
            if not sep:
                continue
            if key == "^SAMPLE":
                current = {"accession": value, "title": "", "characteristics": [], "processing": [], "files": []}
                samples.append(current)
            elif current is not None:
                if key == "!Sample_title":
                    current["title"] = value
                elif key == "!Sample_characteristics_ch1":
                    current["characteristics"].append(value)
                elif key == "!Sample_data_processing":
                    current["processing"].append(value)
                elif key.startswith("!Sample_supplementary_file") and value != "NONE":
                    current["files"].append(value.replace("ftp://", "https://", 1))
    if len({s["accession"] for s in samples}) != len(samples):
        raise ValueError("Duplicate GEO sample")
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = parse_soft(args.soft)
    files = [{"name": Path(urlparse(url).path).name, "url": url} for sample in samples for url in sample["files"] if url.endswith((".tsv.gz", ".mtx.gz"))]
    if len({f["name"] for f in files}) != len(files):
        raise ValueError("Colliding filenames")
    result = {"resources": [{"id": "rice2026_drought_salinity_leaf", "doi": "10.1111/nph.71378", "role": "replicate_resolved_raw_gene_counts_not_functional_labels", "license": "public GEO; redistribution terms require verification", "files": files}], "samples": samples, "admitted": False, "admission_requirements": ["integer_matrix_dimensions", "gene_reference_alignment", "replicate_and_batch_matching", "cell_type_annotation_for_cell_intrinsic_claims", "train_only_normalization_and_source_split"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"samples": len(samples), "files": len(files), "titles": [s["title"] for s in samples]}))


if __name__ == "__main__":
    main()
