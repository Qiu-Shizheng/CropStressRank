"""Exact-ID, batch-matched whole-sample rice pseudobulk response targets.

This is within-study developmental data, not DEG, functional, cell-intrinsic,
family-transfer, or external-performance evidence. No gene ID is normalized.
The quality corpus supplies frozen gene splits; this module never resplits.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


CONDITIONS = ("mild_drought", "moderate_drought", "mild_salt", "moderate_salt")
TREATMENTS = {
    "Well-watered; 3 g water / g soil": "water",
    "Mild drought; 1.5 g water / g soil": "mild_drought",
    "Moderate drought; 1 g water / g soil": "moderate_drought",
    "Mild salinity; 3 g 100 mM NaCl / g soil": "mild_salt",
    "Moderate salinity; 3 g 200 mM NaCl / g soil": "moderate_salt",
}
OUTPUT_FILES = ("contrasts.npz", "genes.jsonl", "gene_mapping.jsonl")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}: expected JSON object")
                yield row


def rice_gene(row: dict) -> str | None:
    if row.get("species") != "rice":
        return None
    gene = row.get("gene_id")
    if not isinstance(gene, str) or not gene or gene != gene.strip():
        raise ValueError("Missing or whitespace-altered rice gene_id")
    if row.get("gene_key") != "rice|" + gene:
        raise ValueError("Rice gene_key/gene_id mismatch; no remapping")
    return gene


def excluded_partition(row: dict) -> bool:
    provenance = str(row.get("original_split", "")).lower()
    return row.get("split") not in {"train", "val"} or any(
        marker in provenance for marker in ("holdout", "heldout", "external", "unseen", "quarantine")
    )


def load_counts(path: Path, audit: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        required = {"gene_ids", "samples", "counts", "gene_observed"}
        if not required <= set(archive.files):
            raise ValueError("Count archive lacks required arrays")
        arrays = {key: archive[key] for key in required}
    genes, samples = arrays["gene_ids"], arrays["samples"]
    for name, values in (("gene_ids", genes), ("samples", samples)):
        if values.ndim != 1 or values.dtype.kind != "U" or not len(values):
            raise ValueError(f"{name} must be a nonempty Unicode vector")
        if len(set(values.tolist())) != len(values) or any(not v or v != v.strip() for v in values):
            raise ValueError(f"Duplicate, empty, or whitespace-altered {name}")
    counts, observed = arrays["counts"], arrays["gene_observed"]
    shape = (len(genes), len(samples))
    if counts.shape != shape or observed.shape != shape:
        raise ValueError("Count/observed shape mismatch")
    if counts.dtype.kind not in "iu" or np.any(counts < 0) or np.any(counts > 2**53):
        raise ValueError("Counts must be nonnegative exact integers")
    if observed.dtype.kind != "b":
        raise ValueError("gene_observed must be boolean")
    if np.any(counts[~observed] != 0) or not observed.any(axis=1).all():
        raise ValueError("Missing-feature mask contradicts counts or gene union")
    totals = counts.sum(axis=0, dtype=np.float64)
    if np.any(totals <= 0) or np.any(totals > 2**53):
        raise ValueError("Empty or inexact sample library total")
    if audit.get("status") != "raw_counts_verified_not_yet_admitted":
        raise ValueError("Expected completed raw-count audit")
    if audit.get("absence_is_missing_feature") is not True or audit.get("functional_labels_created") != 0:
        raise ValueError("Count audit has an incompatible missingness/label policy")
    if audit.get("aggregation") != "whole_sample_pseudobulk_without_cell_type_claim":
        raise ValueError("Expected whole-sample pseudobulk counts")
    if audit.get("matrix_shape") != list(shape) or audit.get("union_genes") != len(genes):
        raise ValueError("Count audit dimensions do not match archive")
    metadata = audit.get("samples", [])
    by_sample = {row["sample"]: row for row in metadata}
    if len(by_sample) != len(metadata) or set(by_sample) != set(samples.tolist()):
        raise ValueError("Count audit sample identities differ from archive")
    if audit.get("replicates") != len(samples) or audit.get("cells") != sum(r["cells"] for r in metadata):
        raise ValueError("Count audit sample/nuclei totals are inconsistent")
    for index, sample in enumerate(samples):
        row = by_sample[sample]
        if row["cells"] <= 0 or row["total_counts"] != int(totals[index]) or row["genes"] != int(observed[:, index].sum()):
            raise ValueError(f"Count audit mismatch for {sample}")
    arrays["library_totals"] = totals
    return arrays


def sample_fields(sample: dict) -> dict:
    result = {}
    for value in sample["characteristics"]:
        key, separator, content = value.partition(":")
        if not separator or key.strip() in result or not content.strip():
            raise ValueError("Missing or ambiguous sample characteristic")
        result[key.strip()] = content.strip()
    if not {"tissue", "cultivar", "treatment", "batch"} <= result.keys():
        raise ValueError("Samples require tissue, cultivar, treatment, and batch")
    if result["treatment"] not in TREATMENTS:
        raise ValueError("Unrecognized treatment/dose; refusing inferred contrast")
    prefix, separator, replicate = sample["title"].rpartition(", rep ")
    if not separator or replicate not in {"1", "2", "3"}:
        raise ValueError("Missing explicit biological-replicate designation")
    if prefix != "Rice leaf, " + result["treatment"].partition(";")[0].lower():
        raise ValueError("Sample title contradicts treatment metadata")
    result.update(sample=sample["sample"], replicate=int(replicate),
                  condition=TREATMENTS[result["treatment"]], nuclei=sample["cells"])
    return result


def build_pairs(audit: dict, registry: dict, samples: np.ndarray) -> list[list[dict]]:
    metadata = audit["samples"]
    source = {row["accession"]: row for row in registry["samples"]}
    if len(source) != len(registry["samples"]) or set(source) != set(samples.tolist()):
        raise ValueError("Registry sample identities differ from archive")
    groups = defaultdict(list)
    for row in metadata:
        original = source[row["sample"]]
        if original["title"] != row["title"] or original["characteristics"] != row["characteristics"]:
            raise ValueError("Registry and audited sample metadata disagree")
        assemblies = [p for p in original.get("processing", []) if p.startswith("Assembly:")]
        if assemblies != ["Assembly: IRGSP1.0"]:
            raise ValueError("Counts must explicitly use the IRGSP1.0 reference")
        groups[sample_fields(row)["condition"]].append(sample_fields(row))
    if set(groups) != set(CONDITIONS) | {"water"}:
        raise ValueError("Expected water and four drought/salt conditions")
    fields = [row for rows in groups.values() for row in rows]
    if len({(r["cultivar"], r["tissue"]) for r in fields}) != 1:
        raise ValueError("All contrasts must have the same genotype and tissue")
    controls = {r["batch"]: r for r in groups["water"]}
    if len(controls) != 3 or len(groups["water"]) != 3 or {r["replicate"] for r in controls.values()} != {1, 2, 3}:
        raise ValueError("Expected three distinct batch-specific water controls")
    indices = {sample: index for index, sample in enumerate(samples.tolist())}
    pairs = []
    for condition in CONDITIONS:
        treated = sorted(groups[condition], key=lambda r: r["replicate"])
        if len(treated) != 2 or {r["replicate"] for r in treated} != {1, 2} or len({r["batch"] for r in treated}) != 2:
            raise ValueError("Each condition requires two distinct biological replicates/batches")
        condition_pairs = []
        for row in treated:
            if row["batch"] not in controls:
                raise ValueError("No batch-matched water control")
            control = controls[row["batch"]]
            condition_pairs.append({
                "condition": condition, "replicate": row["replicate"], "batch": row["batch"],
                "treatment_sample": row["sample"], "control_sample": control["sample"],
                "treatment_index": indices[row["sample"]], "control_index": indices[control["sample"]],
                "treatment": row["treatment"], "control_treatment": control["treatment"],
                "genotype": row["cultivar"], "tissue": row["tissue"],
                "treatment_nuclei": row["nuclei"], "control_nuclei": control["nuclei"],
            })
        pairs.append(condition_pairs)
    return pairs


def read_reference(path: Path) -> dict:
    reference = {}
    opener = gzip.open if path.suffix == ".gz" else open

    def add(header, parts):
        fields = []
        for token in header.split()[1:]:
            if token.startswith("description:"):
                break
            fields.append(token)
        genes = [f.partition(":")[2] for f in fields if f.startswith("gene:")]
        assemblies = {f.split(":")[1] for f in fields if f.partition(":")[0] in {
            "chromosome", "supercontig", "scaffold", "contig",
        } and ":" in f}
        if len(genes) != 1 or not genes[0] or assemblies != {"IRGSP-1.0"}:
            raise ValueError("Reference requires one exact gene: field and IRGSP-1.0 assembly")
        sequence = "".join(parts).upper()
        if sequence.endswith("*"):
            sequence = sequence[:-1]
        if not sequence:
            raise ValueError("Empty reference protein")
        gene = reference.setdefault(genes[0], {"protein_hashes": set(), "isoforms": 0})
        gene["protein_hashes"].add(hashlib.sha256(sequence.encode()).hexdigest())
        gene["isoforms"] += 1

    with opener(path, "rt", encoding="utf-8") as handle:
        header, parts = None, []
        for line in handle:
            if not line.strip():
                continue
            if line.startswith(">"):
                if header is not None:
                    add(header, parts)
                header, parts = line[1:].strip(), []
            elif header is None:
                raise ValueError("Reference sequence precedes FASTA header")
            else:
                parts.append("".join(line.split()))
        if header is not None:
            add(header, parts)
    if not reference:
        raise ValueError("Empty reference FASTA")
    return reference


def read_quality_corpus(path: Path, quality_audit: dict):
    if quality_audit.get("status") != "development_sequence_quality_filter" or quality_audit.get("partition_reassignment") is not False:
        raise ValueError("Expected quality corpus with unchanged frozen partitions")
    genes, blocked = {}, set()
    assignments = {}
    digest = hashlib.sha256()
    record_ids = set()
    total = rice_rows = 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            gene = rice_gene(row)
            if gene is None:
                continue
            rice_rows += 1
            if excluded_partition(row):
                blocked.add(gene)
                continue
            record_id = row.get("record_id")
            if not isinstance(record_id, str) or not record_id or record_id in record_ids:
                raise ValueError("Missing or duplicate corpus record_id")
            record_ids.add(record_id)
            if row.get("functional_mask"):
                raise ValueError("Quality corpus must not activate functional labels")
            dna, protein = row.get("sequence", ""), row.get("protein_sequence", "")
            if not isinstance(dna, str) or not isinstance(protein, str) or not (dna or protein):
                raise ValueError("Corpus record lacks raw sequence modality")
            if set(dna) - set("ACGTN") or set(protein) - set("ACDEFGHIKLMNPQRSTVWYX"):
                raise ValueError("Invalid corpus sequence alphabet")
            families = set(row.get("family_ids", []))
            if row.get("family_id"):
                families.add(row["family_id"])
            if any(not isinstance(f, str) or not f for f in families):
                raise ValueError("Invalid existing family ID")
            info = genes.setdefault(gene, {
                "split": row["split"], "record_ids": [], "families": set(),
                "sources": set(), "dna_hashes": set(), "protein_hashes": set(),
            })
            info["record_ids"].append(record_id)
            info["families"].update(families)
            info["sources"].add(row["source"])
            keys = [("gene", gene)] + [("family", family) for family in families]
            if dna:
                reverse = dna.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
                value = hashlib.sha256(min(dna, reverse).encode()).hexdigest()
                info["dna_hashes"].add(value)
                keys.append(("dna_rc", value))
            if protein:
                value = hashlib.sha256(protein.encode()).hexdigest()
                info["protein_hashes"].add(value)
                keys.append(("protein", value))
            for key in keys:
                if assignments.setdefault(key, row["split"]) != row["split"]:
                    raise ValueError(f"Frozen corpus cross-split overlap: {key[0]}")
    if digest.hexdigest() != quality_audit.get("output_sha256") or total != quality_audit.get("retained_rows"):
        raise ValueError("Quality corpus hash/count does not match quality audit")
    return genes, blocked, {
        "sha256": digest.hexdigest(), "records": total, "rice_records": rice_rows,
        "rice_genes": len(genes), "cross_split_overlap_counts": {
            "gene_key": 0, "dna_rc_sha256": 0, "protein_sha256": 0, "existing_family": 0,
        }, "partition_reassignment": False,
    }


def map_genes(gene_ids, corpus, reference, blocked):
    mappings, accepted = [], []
    folded_blocked = {gene.casefold() for gene in blocked}
    for index, gene in enumerate(gene_ids.tolist()):
        in_corpus, in_reference = gene in corpus, gene in reference
        reason = None
        if gene in blocked:
            reason = "excluded_legacy_or_corpus_partition"
        elif gene.casefold() in folded_blocked:
            reason = "excluded_case_only_collision_not_remapped"
        elif not in_reference:
            reason = "no_exact_reference_gene"
        elif not in_corpus:
            reason = "no_exact_quality_corpus_gene"
        elif not corpus[gene]["protein_hashes"] <= reference[gene]["protein_hashes"]:
            reason = "corpus_protein_reference_mismatch"
        mappings.append({
            "count_feature_index": index, "gene_id": gene,
            "exact_quality_corpus_match": in_corpus, "exact_reference_match": in_reference,
            "status": reason or "admitted", "split": corpus[gene]["split"] if not reason else None,
        })
        if reason:
            continue
        info = corpus[gene]
        accepted.append({
            "output_gene_index": len(accepted), "count_feature_index": index,
            "gene_id": gene, "gene_key": "rice|" + gene, "species": "rice", "split": info["split"],
            "corpus_record_ids": sorted(info["record_ids"]), "corpus_sources": sorted(info["sources"]),
            "family_ids": sorted(info["families"]), "family_complete": bool(info["families"]),
            "dna_rc_sha256s": sorted(info["dna_hashes"]), "protein_sha256s": sorted(info["protein_hashes"]),
            "reference_assembly": "IRGSP-1.0", "reference_gene_id": gene,
            "reference_isoforms": reference[gene]["isoforms"], "functional_mask": False,
        })
    return mappings, accepted


def compute_targets(arrays: dict, indices: list[int], pairs: list[list[dict]]) -> dict:
    counts = arrays["counts"][indices].astype(np.float64)
    observed = arrays["gene_observed"][indices]
    # Library sizes include ALL provided features, never just mapped genes.
    log_cpm = np.log2(counts * (1e6 / arrays["library_totals"])[None, :] + 1.0)
    delta = np.full((len(indices), len(CONDITIONS), 2), np.nan, dtype=np.float64)
    pair_observed = np.zeros(delta.shape, dtype=bool)
    for condition_index, group in enumerate(pairs):
        for replicate_index, pair in enumerate(group):
            treated, control = pair["treatment_index"], pair["control_index"]
            mask = observed[:, treated] & observed[:, control]
            pair_observed[:, condition_index, replicate_index] = mask
            delta[mask, condition_index, replicate_index] = log_cpm[mask, treated] - log_cpm[mask, control]
    complete = pair_observed.all(axis=2)
    mean = np.full(complete.shape, np.nan, dtype=np.float64)
    variance = np.full(complete.shape, np.nan, dtype=np.float64)
    values = delta[complete]
    mean[complete] = values.mean(axis=1)
    variance[complete] = values.var(axis=1, ddof=1)
    return {
        "replicate_delta": delta, "replicate_observed": pair_observed,
        "mean_delta": mean, "replicate_variance": variance, "summary_observed": complete,
        "observed_replicates": pair_observed.sum(axis=2).astype(np.int8),
        "functional_mask": np.zeros(complete.shape, dtype=bool),
    }


def prepare(counts: Path, counts_report: Path, corpus: Path, quality_report: Path,
            legacy_records: Path, reference_fasta: Path, sample_registry: Path,
            output: Path, report: Path) -> dict:
    inputs = {key: Path(value) for key, value in {
        "counts": counts, "counts_report": counts_report, "corpus": corpus,
        "quality_report": quality_report, "legacy_records": legacy_records,
        "reference_fasta": reference_fasta, "sample_registry": sample_registry,
    }.items()}
    output, report = Path(output), Path(report)
    for path in (output, report):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing existing destination: {path.name}")
    if report.resolve() == output.resolve() or report.resolve() in output.resolve().parents:
        raise ValueError("Report must be distinct from output directory")
    for name in OUTPUT_FILES:
        target = (output / name).resolve()
        if report.resolve() == target or target in report.resolve().parents:
            raise ValueError("Report collides with a data output")
    count_audit = json.loads(inputs["counts_report"].read_text())
    quality_audit = json.loads(inputs["quality_report"].read_text())
    registry = json.loads(inputs["sample_registry"].read_text())
    arrays = load_counts(inputs["counts"], count_audit)
    pairs = build_pairs(count_audit, registry, arrays["samples"])
    reference = read_reference(inputs["reference_fasta"])
    gene_index, blocked, corpus_audit = read_quality_corpus(inputs["corpus"], quality_audit)
    for row in read_jsonl(inputs["legacy_records"]):
        gene = rice_gene(row)
        if gene is not None and excluded_partition(row):
            blocked.add(gene)
    mappings, admitted = map_genes(arrays["gene_ids"], gene_index, reference, blocked)
    statuses = Counter(row["status"] for row in mappings)
    targets = compute_targets(arrays, [r["count_feature_index"] for r in admitted], pairs)
    summary = {
        "schema_version": 1,
        "status": "development_batch_matched_pseudobulk_targets_prepared" if admitted else "blocked_no_eligible_exact_gene_matches",
        "samples": len(arrays["samples"]), "nuclei": count_audit["cells"],
        "source": [dict((k, r[k]) for k in ("id", "doi") if k in r) for r in registry.get("resources", [])],
        "inputs": {key: {"file": path.name, "sha256": corpus_audit["sha256"] if key == "corpus" else file_sha256(path)} for key, path in inputs.items()},
        "mapping": {
            "policy": "unchanged case-sensitive gene_id == FASTA gene: field == quality corpus rice gene_id",
            "gene_id_normalization": False, "casefold_used_only_for_exclusion": True,
            "count_genes": len(mappings), "reference_genes": len(reference),
            "exact_reference_matches": sum(r["exact_reference_match"] for r in mappings),
            "exact_quality_corpus_matches": sum(r["exact_quality_corpus_match"] for r in mappings),
            "exact_both_before_exclusion": sum(r["exact_reference_match"] and r["exact_quality_corpus_match"] for r in mappings),
            "status_counts": dict(sorted(statuses.items())), "admitted_genes": len(admitted),
            "excluded_genes": len(mappings) - len(admitted),
            "legacy_or_corpus_excluded_genes_in_counts": sum(g in blocked for g in arrays["gene_ids"]),
            "exclusion_examples": {reason: [r["gene_id"] for r in mappings if r["status"] == reason][:10] for reason in sorted(statuses) if reason != "admitted"},
            "full_ledger": "gene_mapping.jsonl", "reference_role": "IRGSP-1.0 protein FASTA gene catalog, not promoter-coordinate validation",
        },
        "split": {**corpus_audit, "gene_counts": dict(sorted(Counter(r["split"] for r in admitted).items())),
                  "unit": "frozen gene within this same study and the same samples; not held-out samples or external validation"},
        "pairs": pairs, "biological_replicates_per_condition": 2,
        "replicate_unit": "distinct GEO samples designated rep 1/2; batch matching is not within-plant longitudinal pairing",
        "normalization": {
            "formula": "log2(1 + 1000000 * treatment_gene_counts / treatment_library_total) - log2(1 + 1000000 * control_gene_counts / control_library_total)",
            "library_total_scope": "all provided features in each sample, before gene mapping/exclusion; no cross-sample fit",
            "library_totals": {sample: int(total) for sample, total in zip(arrays["samples"].tolist(), arrays["library_totals"])},
            "feature_observation": "pair observed only if feature provided in BOTH samples; a provided zero is observed",
            "summary_mask": "mean and variance require BOTH observed biological-replicate deltas; otherwise NaN",
            "mean": "equal-weight arithmetic mean of two batch-matched replicate deltas",
            "variance": "sample variance (ddof=1) of two replicate deltas per gene/condition, in squared log2(CPM+1) units; NOT SE and NOT variance across independent genes",
            "replicate_variance_n": 2, "controls_reused_across_conditions": True,
            "independence": "genes are not biological replicates; shared controls also correlate conditions",
        },
        "targets": {condition: {
            "pair_observed_genes": targets["replicate_observed"][:, index].sum(axis=0).tolist(),
            "two_replicate_summary_genes": int(targets["summary_observed"][:, index].sum()),
            "one_replicate_only_genes": int((targets["observed_replicates"][:, index] == 1).sum()),
            "no_observed_pair_genes": int((targets["observed_replicates"][:, index] == 0).sum()),
        } for index, condition in enumerate(CONDITIONS)},
        "scope": {
            "development_only": True, "genotype": pairs[0][0]["genotype"], "tissue": pairs[0][0]["tissue"],
            "developmental_and_composition_confounded": True,
            "interpretation": "Whole-sample developing-leaf responses combine cell-composition shifts, developmental effects, and within-cell expression changes; these are not separated",
            "cell_type_annotations_available": False, "cell_intrinsic_claim": False,
            "family_completeness_established": False,
            "genes_without_existing_family": sum(not r["family_ids"] for r in admitted),
            "strict_family_transfer_claim": False, "external_performance_claim": False,
            "deg_labels_created": 0, "functional_labels_created": 0,
            "remaining_gates": ["cell_type_annotation_for_cell_intrinsic_responses", "complete_family_assignments_for_family_transfer", "independent_study_and_sample_validation"],
        },
        "outputs": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("gene_mapping.jsonl", mappings), ("genes.jsonl", admitted)):
        with (output / name).open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        summary["outputs"][name] = {"records": len(rows), "sha256": file_sha256(output / name)}
    if admitted:
        with (output / "contrasts.npz").open("xb") as handle:
            np.savez_compressed(
                handle, gene_ids=np.asarray([r["gene_id"] for r in admitted]),
                gene_keys=np.asarray([r["gene_key"] for r in admitted]),
                splits=np.asarray([r["split"] for r in admitted]), conditions=np.asarray(CONDITIONS),
                count_feature_indices=np.asarray([r["count_feature_index"] for r in admitted], dtype=np.int64),
                treatment_samples=np.asarray([[r["treatment_sample"] for r in group] for group in pairs]),
                control_samples=np.asarray([[r["control_sample"] for r in group] for group in pairs]),
                batches=np.asarray([[r["batch"] for r in group] for group in pairs]), **targets,
            )
        summary["outputs"]["contrasts.npz"] = {
            "sha256": file_sha256(output / "contrasts.npz"), "replicate_shape": list(targets["replicate_delta"].shape),
            "summary_shape": list(targets["mean_delta"].shape),
            "axes": ["genes in genes.jsonl order", "conditions", "biological replicates 1,2"],
        }
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("counts", "counts-report", "corpus", "quality-report", "legacy-records",
                 "reference-fasta", "sample-registry", "output", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    result = prepare(**vars(args))
    print(json.dumps({"status": result["status"], "samples": result["samples"],
                      "nuclei": result["nuclei"], "mapping": result["mapping"]["status_counts"],
                      "splits": result["split"]["gene_counts"], "targets": result["targets"]}, sort_keys=True))


if __name__ == "__main__":
    main()
