"""Link author annotations to GEO columns and emit aggregate-only reports."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rice_recovery_v2"
REPORTS = ROOT / "reports"


def rows(path):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Duplicate fields")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Malformed CSV")
            yield row


def index_raw(records, expected):
    raw, libraries = {}, {}
    counts, totals = Counter(), Counter()
    for row in records:
        sample, library, barcode = row["gsm"], row["library"], row["barcode"]
        if sample not in expected or not re.fullmatch("[ACGT]{16}", barcode):
            raise ValueError("Unexpected accession or barcode")
        if libraries.setdefault(sample, library) != library or (sample, barcode) in raw:
            raise ValueError("Nonunique library or sample-barcode key")
        counts[sample] += 1
        totals[sample] += int(row["umi"])
        if counts[sample] != int(row["column"]):
            raise ValueError("Missing or repeated matrix column")
        raw[sample, barcode] = row
    if len(set(libraries.values())) != len(expected) or any(
        counts[s] != v["cells"] or totals[s] != v["total_counts"] for s, v in expected.items()
    ):
        raise ValueError("Incomplete raw population")
    return raw, libraries


def join(raw, libraries, metadata):
    # Translate only the terminal replicate field in the GEO library name.
    lookup = {re.sub(r"\.Rep([123])$", r".R\1", v): k for k, v in libraries.items()}
    if len(lookup) != len(libraries):
        raise ValueError("Ambiguous replicate")
    hits, prefixes, names = {}, {}, set()
    for row in metadata:
        name, identity = row["author_cell_name"], row["Identity"]
        match = re.fullmatch(r"([1-9][0-9]*)_([ACGT]{16})", name)
        if not match or name in names or identity not in lookup:
            raise ValueError("Unrecognized or duplicate author cell")
        names.add(name)
        prefix, barcode = match.groups()
        gsm = lookup[identity]
        if row["Condition"] != identity.rsplit(".", 1)[0] or prefixes.setdefault(gsm, prefix) != prefix:
            raise ValueError("Inconsistent author sample")
        key = gsm, barcode
        if key in hits or key not in raw:
            raise ValueError("Duplicate or unmatched sample-barcode")
        column = raw[key]
        if (row["nCount_RNA"] != column["umi"] or row["nFeature_RNA"] != column["features"]
                or not abs(float(row["percent.pt"]) - 100 * int(column["pt"]) / int(column["umi"])) < 1e-7):
            raise ValueError("Raw column fingerprint mismatch")
        labels = row["TissueSystem"], row["CellAnnotation"]
        if any(not re.fullmatch(r"[A-Za-z]+(?:\.[A-Za-z]+)*", v) or v in ("NA", "NaN") for v in labels):
            raise ValueError("Missing or unreviewed author label")
        hits[key] = (name, *labels)
    if set(prefixes) != set(libraries) or len(set(prefixes.values())) != len(libraries):
        raise ValueError("Expected one unique prefix per library")
    return hits, prefixes


def summarize(raw, libraries, hits, prefixes):
    multiplicity = Counter(b for s, b in raw)
    samples = {}
    populations = defaultdict(Counter)
    retained_depth = defaultdict(list)
    for gsm, library in sorted(libraries.items()):
        samples[gsm] = dict(library=library, author_prefix=prefixes[gsm], raw=0, retained=0,
                            raw_only=0, retained_pt_gt10=0, raw_only_pt_gt10=0)
    for key, row in raw.items():
        gsm, barcode = key
        entry = samples[gsm]
        entry["raw"] += 1
        status = "retained" if key in hits else "raw_only"
        entry[status] += 1
        entry[status + "_pt_gt10"] += 10 * int(row["pt"]) > int(row["umi"])
        if key in hits:
            _, tissue, label = hits[key]
            populations["TissueSystem", tissue][gsm] += 1
            populations["CellAnnotation", label][gsm] += 1
            retained_depth[gsm].append(int(row["umi"]))
    for gsm, entry in samples.items():
        entry["retained_median_umi"] = median(retained_depth[gsm])
        entry["retained_fraction"] = round(entry["retained"] / entry["raw"], 6)
    summary = dict(raw=len(raw), distinct_barcodes=len(multiplicity),
                   barcodes_shared_across_libraries=sum(n > 1 for n in multiplicity.values()),
                   retained_shared_barcode_rows=sum(multiplicity[b] > 1 for s, b in hits),
                   exact_matches=len(hits), raw_only=len(raw) - len(hits),
                   unmatched_author=0, duplicate_composite_keys=0, missing_annotations=0,
                   matching_umi_feature_and_pt=len(hits), samples=samples)
    for field in ("TissueSystem", "CellAnnotation"):
        totals = {label: sum(c.values()) for (kind, label), c in populations.items() if kind == field}
        if sum(totals.values()) != len(hits):
            raise ValueError("Population mismatch")
        summary[field] = dict(sorted(totals.items(), key=lambda item: -item[1]))
    for field in ("retained_pt_gt10", "raw_only_pt_gt10"):
        summary[field] = sum(v[field] for v in samples.values())
    return summary, populations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("extraction_job", type=int)
    parser.add_argument("column_job", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    run = DATA / ("run_" + str(args.extraction_job))
    qc = DATA / ("columns_" + str(args.column_job)) / "raw.csv.gz"
    author = run / "metadata/author_cell_metadata.csv.gz"
    inventory = json.loads((run / "metadata/metadata_inventory.json").read_text())
    integrity = json.loads((run / "integrity.json").read_text())
    if (integrity["bytes"] != integrity["expected_bytes"] or not integrity["gzip_eof_crc_isize_verified"]
            or integrity["sha256"] != "753a6569e46d4a6d52a0dc0fa9356c234b0325f1f0a19184e97b73456152d724"
            or (run / "GSE313726_OsLeafStressIntegrated.rds").stat().st_size != integrity["bytes"]):
        raise ValueError("Unverified object")
    audit = json.loads((REPORTS / "phytoadapt_rice_counts.json").read_text())
    expected = {s["sample"]: s for s in audit["samples"]}
    raw, libraries = index_raw(rows(qc), expected)
    if len(libraries) != 11 or len(raw) != 142567:
        raise ValueError("Unexpected cohort")
    for gsm, label in libraries.items():
        if not re.fullmatch(r"(Well\.Watered|(?:Mild|Moderate)\.(?:Salinity|Drought))\.Rep[123]", label):
            raise ValueError("Unexpected library label")
        path = ROOT / "data/public/rice2026_drought_salinity_leaf" / (gsm + "_" + label + ".barcodes.tsv.gz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[gsm]["file_sha256"]["barcodes.tsv.gz"]:
            raise ValueError("Unexpected GEO library")
    hits, prefixes = join(raw, libraries, rows(author))
    if len(hits) != inventory["metadata_rows"]:
        raise ValueError("Incomplete metadata")
    result, populations = summarize(raw, libraries, hits, prefixes)
    for field in ("TissueSystem", "CellAnnotation"):
        if result[field] != inventory["columns"][field]["values"]:
            raise ValueError("Label totals disagree with R")
    ranges = integrity.pop("ranges")
    result.update(series="GSE313726", integrity=integrity, range_count=len(ranges),
                  metadata_rows=inventory["metadata_rows"], versions=inventory["versions"],
                  rna_layers=inventory["assays"]["RNA"]["layers"],
                  metadata_sha256=hashlib.sha256(author.read_bytes()).hexdigest(),
                  raw_column_table_sha256=hashlib.sha256(qc.read_bytes()).hexdigest(),
                  author_count_layer_values_verified=False, formal_training_admitted=False)
    with gzip.open(run / "column_membership.csv.gz", "xt") as f:
        writer = csv.writer(f)
        writer.writerow(["gsm", "column_1based", "barcode", "retained", "author_cell_name",
                         "TissueSystem", "CellAnnotation"])
        for key, row in raw.items():
            writer.writerow([key[0], row["column"], key[1], int(key in hits), *hits.get(key, ("", "", ""))])
    with (REPORTS / "rice_recovery_v2_populations.tsv").open("x", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        samples = sorted(libraries)
        writer.writerow(["level", "author_label", "total", *samples])
        for field in ("TissueSystem", "CellAnnotation"):
            for label, n in result[field].items():
                writer.writerow([field, label, n, *[populations[field, label][s] for s in samples]])
    with (REPORTS / "rice_recovery_v2.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Verified exact annotated rows:", len(hits))


if __name__ == "__main__":
    main()
