"""Offline EPICON RNA diagnostic: predict Year3 within each genotype's gene space."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from research.phytoadapt.audit_field_sample_mapping import (
    ARCHIVE_SHA256, CONDITIONS, METADATA_FIELDS, METADATA_FILE, QC_FIELDS,
    file_sha256, read_header, read_table, unique_index,
)

RESEARCH = Path(__file__).resolve().parents[1]
COUNTS = RESEARCH / "data/phytoadapt_field_counts_v1"
MAPPING = RESEARCH / "data/phytoadapt_field_sample_mapping_v1/sample_mapping.jsonl"
AUDIT = RESEARCH / "reports/phytoadapt_field_sample_mapping.json"
MATRICES = {"counts_raw_btx642.csv": "BTx642", "counts_raw_rtx430.csv": "RTx430"}
YEARS = ("Year1", "Year2", "Year3")
METHODS = ("year1", "year2", "mean_prior", "zero")
SEED = 70657
DRAWS = 2000


def align_columns(filename, headers, records, metadata):
    """No barcode parsing or row-order fallback: verify all three identifiers."""
    ordered = sorted(records, key=lambda r: r["csv_column_1based"])
    rows = []
    if len(ordered) != len(headers):
        raise ValueError("Incomplete column mapping")
    for column, (header, entry) in enumerate(zip(headers, ordered), 2):
        ordinal, row = metadata[header]
        if not (entry["count_file"] == filename and entry["csv_column_1based"] == column
                and header == entry["raw_header"] == entry["Library"] == row["Library"]
                and entry["Barcode"] == row["Barcode"] and entry["metadata"] == row
                and entry["metadata_record_1based"] == ordinal
                and row["Genotype"] == MATRICES[filename]
                and entry["author_condition_scope_member"] == (row["Condition"] in CONDITIONS)):
            raise ValueError("Count column / author crosswalk disagreement")
        rows.append(row)
    return rows


def verified_inputs():
    audit = json.loads(AUDIT.read_bytes())
    if (audit["status"] != "field_sample_mapping_audited_not_admitted"
            or audit["archive_evidence"]["archive_sha256"] != ARCHIVE_SHA256
            or not audit["sample_audit"]["mapping_is_bijective_and_roundtrips"]):
        raise ValueError("Expected the verified EPICON mapping audit")
    hashes = {r["file"]: r["sha256"] for r in audit["inputs"]["files"]}
    hashes[MAPPING.name] = audit["mapping_output"]["sha256"]
    for path in (MAPPING, COUNTS / METADATA_FILE, *(COUNTS / f for f in MATRICES)):
        if file_sha256(path) != hashes[path.name]:
            raise ValueError("Audited SHA-256 mismatch: " + path.name)
    table = read_table((COUNTS / METADATA_FILE).read_bytes(), ",", METADATA_FIELDS)
    by_library = unique_index(table, "Library")
    with MAPPING.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if (len(records) != audit["mapping_output"]["rows"]
            or set(unique_index(records, "Library")) != set(by_library)
            or set(unique_index(records, "Barcode")) != set(unique_index(table, "Barcode"))
            or {r["count_file"] for r in records} != set(MATRICES)):
        raise ValueError("Mapping is not bijective")
    rows = {}
    for filename in MATRICES:
        headers, _ = read_header(COUNTS / filename)
        entries = [r for r in records if r["count_file"] == filename]
        rows[filename] = align_columns(filename, headers, entries, by_library)
    flags = {f: sum(r["author_qc_flags"][f] == "TRUE" for r in records) for f in QC_FIELDS}
    return rows, {"sha256_verified": hashes, "mapping_audit_sha256": file_sha256(AUDIT),
                  "libraries": len(records), "author_flags_true": flags}


def log_cpm(counts):
    """Rows are libraries. A held-out column cannot affect any training denominator."""
    if (not np.isfinite(counts).all() or np.any(counts < 0)
            or np.any(counts != np.floor(counts))):
        raise ValueError("Invalid raw counts")
    depth = counts.sum(axis=1, dtype=np.float64)
    if np.any(depth <= 0):
        raise ValueError("Empty library")
    return np.log2(1.0 + counts * (1e6 / depth[:, None])), depth


def read_matrix(path, rows):
    genes, values = [], []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != ["GeneID", *(r["Library"] for r in rows)]:
            raise ValueError("Count header changed")
        for gene, *counts in reader:
            if not gene or len(counts) != len(rows):
                raise ValueError("Invalid count row")
            genes.append(gene)
            values.append(np.asarray(counts, dtype=np.float64))
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("Empty or duplicate gene axis")
    x, depth = log_cpm(np.asarray(values).T)
    return np.asarray(genes), np.ascontiguousarray(x), depth


def design(rows):
    """Enumerate the union of observed treatment keys, then require six exact arms."""
    cells = defaultdict(list)
    owners = {}
    keys = set()
    for i, row in enumerate(rows):
        year, plot, condition = row["Year"], row["Plot"], row["Condition"]
        if (year not in YEARS or not plot.isdigit() or not row["Time.Point"].isdigit()
                or row["Tissue"] not in ("Leaf", "Root")
                or condition not in (*CONDITIONS, "Postrewater")):
            raise ValueError("Unknown field design")
        owner = (row["Genotype"], condition)
        if owners.setdefault((year, plot), owner) != owner:
            raise ValueError("Plot assigned to multiple arms within year")
        context = (row["Genotype"], row["Tissue"], row["Time.Point"])
        cell = cells[context, year, condition]
        if any(rows[j]["Plot"] == plot for j in cell):
            raise ValueError("Duplicate plot within sampling cell")
        cell.append(i)
        if condition in CONDITIONS and condition != "Control":
            keys.add((context, condition))
    for context, condition in sorted(keys, key=lambda k: (*k[0][:2], int(k[0][2]), k[1])):
        arms = [(cells[context, year, condition], cells[context, year, "Control"])
                for year in YEARS]
        status = {rows[i]["Drought_Status"] for treatment, _ in arms for i in treatment}
        if len(status) != 1:
            raise ValueError("Ambiguous treatment status")
        missing = [year + ":" + label for year, pair in zip(YEARS, arms)
                   for label, indices in zip(("treatment", "control"), pair) if not indices]
        info = dict(genotype=context[0], tissue=context[1], time_point=context[2],
                    condition=condition, status=status.pop(),
                    plots_treatment_control={y: [len(t), len(c)] for y, (t, c) in zip(YEARS, arms)},
                    missing=missing)
        yield info, arms


def contrast(x, treatment, control):
    a, b = x[treatment], x[control]
    delta = a.mean(axis=0) - b.mean(axis=0)
    if min(len(a), len(b)) < 2:
        return delta, np.full_like(delta, np.nan)
    return delta, np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))


def predictors(year1, year2):
    return {"year1": year1, "year2": year2, "mean_prior": (year1 + year2) / 2,
            "zero": np.zeros_like(year1)}


def score(target, prediction):
    variable = np.ptp(target) > 0 and np.ptp(prediction) > 0
    error = target - prediction
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "pearson": float(np.corrcoef(target, prediction)[0, 1]) if variable else None,
        "spearman": float(np.corrcoef(rankdata(target), rankdata(prediction))[0, 1])
        if variable else None,
        "sign_agreement": float(np.mean(np.sign(target) == np.sign(prediction))),
    }


def plot_weights(rows, rng, draws):
    # One exponential weight per plot trajectory, shared across tissues and dates.
    keys = [(r["Year"], r["Plot"]) for r in rows]
    weights = {k: rng.exponential(size=draws) for k in sorted(set(keys))}
    return np.column_stack([weights[k] for k in keys])


def rmse_draws(x, arms, weights):
    """Exact all-gene RMSE for each paired plot draw, via a small plot Gram matrix."""
    indices = [i for pair in arms for group in pair for i in group]
    # Each contrast sums to zero in plot space, so centering preserves residuals.
    values = x[indices]
    values -= values.mean(axis=0)
    gram = values @ values.T / x.shape[1]
    coefficients = []
    offset = 0
    for pair in arms:
        coeff = np.zeros((len(weights), len(indices)))
        for sign, group in zip((1, -1), pair):
            w = weights[:, group]
            coeff[:, offset:offset + len(group)] = sign * w / w.sum(axis=1, keepdims=True)
            offset += len(group)
        coefficients.append(coeff)
    y1, y2, y3 = coefficients
    results = {}
    for method, pred in predictors(y1, y2).items():
        residual = y3 - pred
        mse = np.sum((residual @ gram) * residual, axis=1)
        results[method] = np.sqrt(np.maximum(mse, 0))
    return results


def summarize(contexts):
    result = {"contexts": len(contexts), "gene_contexts": sum(c["genes"] for c in contexts)}
    for method in METHODS:
        scores = [c["scores"][method] for c in contexts]
        summary = {}
        for metric in scores[0]:
            values = [s[metric] for s in scores if s[metric] is not None]
            summary[metric] = float(np.mean(values)) if values else None
            if metric in ("pearson", "spearman"):
                summary[metric + "_defined"] = len(values)
        summary["lower_rmse_than_zero"] = sum(
            c["scores"][method]["rmse"] < c["scores"]["zero"]["rmse"] for c in contexts)
        result[method] = summary
    return result


def phase(context):
    return context["condition"] + ":" + context["status"]


def uncertainty(contexts, draws):
    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    paired_by_phase = defaultdict(list)
    for context, draw in zip(contexts, draws, strict=True):
        paired_by_phase[phase(context)].append(draw["mean_prior"] - draw["zero"])
    macro = {k: np.mean([d[k] for d in draws], axis=0) for k in METHODS}
    by_time = sorted({c["time_point"] for c in contexts}, key=int)
    omitted = {}
    for point in by_time:
        others = [c for c in contexts if c["time_point"] != point]
        if others:
            summary = summarize(others)
            omitted[point] = {
                "mean_prior_spearman": summary["mean_prior"]["spearman"],
                "mean_prior_minus_zero_rmse": summary["mean_prior"]["rmse"] - summary["zero"]["rmse"],
            }
    return {
        "scheme": "Bayesian bootstrap: independent Exp(1) weights per year-plot, normalized "
                  "within each observed arm; shared over times, tissues, methods and reused controls",
        "draws": len(macro["zero"]), "seed": SEED, "quantiles": [0.025, 0.975],
        "scope": "Plot sensitivity conditional on observed seasons and support; singleton arms "
                 "fixed. Not confidence intervals across new years, sites or genes.",
        "macro_rmse": {k: interval(v) for k, v in macro.items()},
        "paired_macro_rmse_minus_zero": {k: interval(v - macro["zero"])
                                         for k, v in macro.items() if k != "zero"},
        "mean_prior_minus_zero_rmse_by_phase": {
            k: interval(np.mean(v, axis=0)) for k, v in paired_by_phase.items()
        },
        "leave_one_time_point_out": omitted,
    }


def evaluate_matrix(filename, rows, rng, output):
    genes, x, depth = read_matrix(COUNTS / filename, rows)
    weights = plot_weights(rows, rng, DRAWS)
    matched, excluded, draws = [], [], []
    uses = Counter()
    genotype = MATRICES[filename]
    for info, arms in design(rows):
        if info["missing"]:
            excluded.append(info)
            continue
        uses.update(i for pair in arms for group in pair for i in group)
        response, se = map(np.stack, zip(*(contrast(x, *pair) for pair in arms)))
        y1, y2, target = response
        scores = {k: score(target, p) for k, p in predictors(y1, y2).items()}
        draw = rmse_draws(x, arms, weights)
        draws.append(draw)
        artifact = f"{genotype}_{info['tissue']}_{info['condition']}_{info['time_point']}.npz"
        np.savez(output / artifact, gene_id=genes, years=YEARS, response=response, se=se)
        matched.append({
            **info, "artifact": artifact, "genes": len(genes), "scores": scores,
            "year3_zero_responses": int(np.count_nonzero(target == 0)),
            "median_gene_se": {year: float(np.median(s)) if np.isfinite(s).all() else None
                               for year, s in zip(YEARS, se)},
        })
    if not matched:
        raise ValueError("No complete three-year contexts")
    reasons = Counter()
    with (output / f"{genotype}_libraries.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*METADATA_FIELDS, "uses", "disposition"])
        for i, row in enumerate(rows):
            if uses[i]:
                reason = "used"
            elif row["Condition"] not in CONDITIONS:
                reason = "outside_author_conditions"
            elif row["Condition"] == "Control":
                reason = "control_without_complete_context"
            else:
                reason = "treatment_without_complete_context"
            reasons[reason] += 1
            writer.writerow([*(row[k] for k in METADATA_FIELDS), uses[i], reason])
    audit = {
        "libraries": len(rows), "library_disposition": dict(reasons),
        "used_by_year": dict(Counter(rows[i]["Year"] for i in uses)),
        "year_plots_used": len({(rows[i]["Year"], rows[i]["Plot"]) for i in uses}),
        "controls_used_twice": sum(n == 2 for n in uses.values()),
        "genes": len(genes), "genes_removed": 0,
        "count_values": int(x.size), "library_depth_range": [int(depth.min()), int(depth.max())],
    }
    return audit, matched, excluded, draws


def benchmark(output):
    rows_by_file, inputs = verified_inputs()
    all_rows = [row for rows in rows_by_file.values() for row in rows]
    # Verify plot ownership globally before processing genotype-specific gene axes.
    list(design(all_rows))
    rng = np.random.default_rng(SEED)
    matched, excluded, draws = [], [], []
    inputs["matrices"] = {}
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in rows_by_file.items():
        audit, kept, skipped, samples = evaluate_matrix(filename, rows, rng, output)
        inputs["matrices"][filename] = audit
        matched.extend(kept)
        excluded.extend(skipped)
        draws.extend(samples)
    strata = {}
    for key in ("genotype", "tissue", "condition", "status", "time_point"):
        strata[key] = {v: summarize([c for c in matched if c[key] == v])
                       for v in sorted({c[key] for c in matched})}
    by_phase = defaultdict(list)
    for c in matched:
        by_phase[phase(c)].append(c)
    strata["condition_status"] = {k: summarize(group) for k, group in by_phase.items()}
    return {
        "schema_version": 1, "status": "independent_field_rna_diagnostic",
        "source": {"paper": "10.1111/tpj.70657", "archive": "10.5281/zenodo.17438045",
                   "archive_sha256_from_audit": ARCHIVE_SHA256,
                   "mapping": "raw header == tableS4_metadata.csv Library == author libraryName; "
                              "archive _targets.R:16-31,75-97,555-576; final paper metadata is S5",
                   "paper_scope_samples": 1476, "exact_paper_membership_verified": False},
        "inputs": inputs,
        "validation": {
            "unique_library_barcode_and_exact_column_ordinals": True,
            "unique_gene_ids_per_matrix": True,
            "finite_nonnegative_integer_counts_positive_depth": True,
            "unique_genotype_and_condition_per_year_plot": True,
            "one_library_per_year_plot_tissue_time": True,
            "all_six_arms_present_in_scored_contexts": True,
        },
        "protocol": {
            "predictor_years": list(YEARS[:2]), "held_out": YEARS[2],
            "unit": "One pooled plot-row sample per year, plot, tissue and time. "
                    "Plot (author Block) is the replicate proxy, not plants, genes or time points.",
            "match": "Genotype and unmodified matrix GeneID, Tissue, Time.Point and Condition; "
                     "Control required within each year. No plot pairing across arms or years.",
            "contrast": "Mean plot log2(1 + 1e6 * count / library sum) in treatment minus Control",
            "gene_se": "sqrt(s_t^2/n_t + s_c^2/n_c), sample variance across plots; "
                       "unavailable with either n < 2 (NaN in local arrays, null median here)",
            "methods": "Year1 alone, Year2 alone, their unweighted mean_prior, or zero response",
            "aggregation": "All genes within each context, then equal context means including RMSE. "
                           "Spearman uses average ranks; constant correlations null, defined counts shown. "
                           "Sign agreement counts zero as its own class.",
            "filtering": "No expression, effect, significance, replicate-count or performance filter. "
                         "Only exact arm availability and author conditions determine support.",
            "training_admitted": False, "model_used": False,
        },
        "coverage": {
            "libraries_by_condition": dict(Counter(r["Condition"] for r in all_rows)),
            "in_author_conditions": sum(r["Condition"] in CONDITIONS for r in all_rows),
            "candidate_treatment_keys": len(matched) + len(excluded),
            "complete": len(matched), "excluded": len(excluded),
            "year3_with_control": sum(all(c["plots_treatment_control"]["Year3"])
                                      for c in matched + excluded),
            "with_singleton_arm": sum(None in c["median_gene_se"].values() for c in matched),
            "missing_arms_nonexclusive": dict(Counter(m for c in excluded for m in c["missing"])),
        },
        "macro": summarize(matched), "by": strata, "uncertainty": uncertainty(matched, draws),
        "matched": matched, "excluded": excluded,
        "limitations": [
            "Only one held-out season at one station, previously observed genotypes and genes.",
            "A shared nominal time does not guarantee identical developmental or stress exposure.",
            "Library composition, batches, field heterogeneity and lack of plots can affect transfer.",
            "No cross-genotype gene mapping, differential expression testing or functional inference.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESEARCH / "data/field_transfer")
    parser.add_argument("--report", type=Path, default=RESEARCH / "reports/field_transfer.json")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report already exists; choose a fresh destination")
    result = benchmark(args.output)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    with args.report.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(json.dumps(result["macro"], sort_keys=True))


if __name__ == "__main__":
    main()
