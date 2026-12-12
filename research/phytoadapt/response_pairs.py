"""Build a paired, study-audited GO retrieval benchmark without consuming legacy labels."""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from research.contracts import sequence_hash
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.prepare_corpus import iter_fasta

TERMS = {"GO:0009414": "water_deprivation", "GO:0009651": "salt", "GO:0009408": "heat",
         "GO:0009409": "cold", "GO:0006970": "osmotic", "GO:0006979": "oxidative"}
TASKS = ["response", *TERMS.values()]
GAF = {"arabidopsis": ("ARATH", "3702", r"AT[1-5]G\d{5}"),
       "rice": ("ORYSJ", "39947", r"OS\d{2}G\d{7}")}
CORPUS = "f7b4d29cd0a3f9c35a20f21680547d8bd9dc147e7643662350451e5cf47aa101"


def annotation(path, species):
    _, tax, pattern = GAF[species]
    evidence, counts = defaultdict(lambda: defaultdict(set)), Counter()
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 17:
                raise ValueError("Expected GAF 2.2")
            _, obj, symbol, qualifier, go, ref, code, _, aspect, _, aliases, _, taxon = fields[:13]
            if code != "IMP" or aspect != "P" or taxon.split("|")[0].split(":")[-1] != tax:
                continue
            if "NOT" in qualifier.split("|"):
                counts["negated_skipped"] += 1
                continue
            genes = {s.upper() for s in [obj, symbol, *aliases.split("|")] if re.fullmatch(pattern, s.upper())}
            papers = {s for s in ref.split("|") if re.fullmatch(r"PMID:\d+", s)}
            if len(genes) != 1 or not papers:
                counts["ambiguous_or_missing_id_or_pmid"] += 1
                continue
            gene = genes.pop()
            evidence[gene][TERMS.get(go, "other")].update(papers)
            counts["target_rows" if go in TERMS else "other_imp_rows"] += 1
    counts["unique_target_genes_before_join"] = sum(bool(set(x) - {"other"}) for x in evidence.values())
    return evidence, dict(counts)


def promoter_sequences(path):
    result = {}
    for header, seq in iter_fasta(path):
        m = re.fullmatch(r"[^|]+\|([^:]+)::[^:]+:(\d+)-(\d+)\([+-]\)", header)
        if not m or int(m[3]) - int(m[2]) != len(seq):
            raise ValueError(f"Invalid intergenic coordinates: {header}")
        gene = m[1].upper()
        if gene in result:
            raise ValueError(f"Duplicate upstream ID: {gene}")
        seq = seq.upper()[-2048:]
        if len(seq) >= 128 and not set(seq) - set("ACGTN") and seq.count("N") <= len(seq) * .01:
            result[gene] = seq
    return result


def separate(rows):
    out, audit = [], {}
    seen = defaultdict(set)
    for group in ("train", "val", "rice"):
        stage = defaultdict(set)
        removed = Counter()
        for r in rows:
            if r["split"] != group:
                continue
            keys = {"dna": {sequence_hash(r["dna"])}, "protein": {hashlib.sha256(r["aa"].encode()).hexdigest()},
                    "component": {r["component"]}, "cluster": {r["cluster"]},
                    "papers": set(r["pmids"])}
            overlap = {k for k, v in keys.items() if v & seen[k]}
            if overlap & {"dna", "protein", "papers"}:
                removed["+".join(sorted(overlap))] += 1
                continue
            if overlap and group != "rice":
                raise ValueError("Arabidopsis similarity partitions crossed")
            out.append(dict(r, distant=not overlap))
            for k, v in keys.items():
                stage[k].update(v)
        for k, v in stage.items():
            seen[k].update(v)
        audit[group] = dict(removed)
    return out, audit


def prepare(args):
    if sha256(args.corpus) != CORPUS:
        raise ValueError("Use the audited similarity partition")
    inputs, annotations, data = {}, {}, {}
    report = {"terms": TERMS, "corpus_sha256": CORPUS, "source": {}, "task_order": TASKS}
    for sp, (key, _, _) in GAF.items():
        upstream = getattr(args, sp)
        gaf = args.go / (key + ".gaf.gz")
        annotations[sp], stats = annotation(gaf, sp)
        data[sp] = promoter_sequences(upstream)
        report["source"][sp] = dict(stats, gaf_sha256=sha256(gaf), upstream_sha256=sha256(upstream),
                                    eligible_promoters=len(data[sp]))
    for line in args.corpus.open():
        r = json.loads(line)
        sp, gene = r["species"], r["gene_id"].upper()
        if sp not in data or gene not in data[sp] or not r.get("protein_sequence"):
            continue
        if not r["protein_similarity_cluster"] or not r["partition_component"] or r.get("functional_mask"):
            raise ValueError("Missing homology evidence or activated legacy supervision")
        ann = annotations[sp].get(gene, {})
        positive = set(ann) - {"other"}
        row = {"gene": r["gene_id"], "dna": data[sp][gene], "aa": r["protein_sequence"],
               "split": "rice" if sp == "rice" else r["split"], "component": r["partition_component"],
               "cluster": r["protein_similarity_cluster"], "imp": bool(ann),
               "pmids": sorted(set().union(*ann.values())), "references": {k: sorted(v) for k,v in ann.items()},
               "target": [int(bool(positive)), *[int(t in positive) for t in TASKS[1:]]]}
        if (sp, gene) in inputs:
            if inputs[sp, gene] != row:
                raise ValueError(f"Conflicting duplicate gene {gene}")
            stats = report["source"][sp]
            stats["duplicate_identical_pairs"] = stats.get("duplicate_identical_pairs", 0) + 1
            continue
        inputs[sp, gene] = row
    rows, report["excluded_cross_split"] = separate(list(inputs.values()))
    for split in ("train","val","rice","rice_distant"):
        selected = [r for r in rows if r["split"] == split or
                    (split == "rice_distant" and r["split"] == "rice" and r["distant"])]
        report[split] = {"n": len(selected), "any_process_imp": sum(r["imp"] for r in selected),
                         "clusters": len({r["cluster"] for r in selected}),
                         "target_counts": [sum(r["target"][i] for r in selected) for i in range(len(TASKS))]}
    if not all(report[s]["target_counts"][0] for s in ("train","val","rice")):
        raise ValueError(f"Empty outcome {report}")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "rows.jsonl"
    with path.open("w") as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=f)
    report["rows_sha256"] = sha256(path)
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("corpus", "go", "arabidopsis", "rice", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    prepare(p.parse_args())
