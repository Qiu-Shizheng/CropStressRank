"""Build an immutable expression panel and a separately masked, orthogonal DNA view."""
import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from Bio import SeqIO

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.drought_registry import FILES, ROOT, candidates
from research.phytoadapt.response_features import words

PANEL = ROOT/"data/drought_panel"
PROMOTERS = {"rice":"rice_kitaake","maize":"maize_b73_v5","arabidopsis":"arabidopsis"}


def kitaake_map(lines):
    keys, loci = defaultdict(set), defaultdict(set)
    for line in lines:
        if line.startswith("#"):
            continue
        fields = line.rstrip().split("\t")
        if fields[2]!="gene":
            continue
        record = fields[8]
        key, = re.findall(r'gene_id "([^"]+)"',record)
        for locus in re.findall(r'db_xref "Phytozome:(OsKitaake\w+)"',record):
            keys[key].add(locus)
            loci[locus].add(key)
    return {key:next(iter(v)) for key,v in keys.items() if len(v)==1 and len(loci[next(iter(v))])==1}


def dna_features(sequence):
    parts = []
    for sub in (sequence[-256:],sequence[:-256]):
        counts = words(sub, "ACGT", (3,4), 4096).sum(0)
        for arr in np.split(counts,[64]):
            parts.append(np.sqrt(arr/max(1,arr.sum())))
    return np.concatenate(parts).astype(np.float32)


def dna_view(legacy, species, genes):
    path = legacy/"interim/plantstressreg_v5_full/promoter_extraction"/PROMOTERS[species]/"intergenic_full/u0_d0/promoter.fa"
    info = {"upstream_sha256":sha256(path)}
    mapping = {}
    if species=="rice":
        gtf, = (legacy/"external/kitaake_annotation_20260622/ncbi").glob("*gtf.gz")
        with gzip.open(gtf,"rt") as stream:
            mapping = kitaake_map(stream)
        info.update(gtf_sha256=sha256(gtf),unique_crossrefs=len(mapping))
    index = {gene:i for i,gene in enumerate(genes)}
    result = np.zeros((len(genes),640),np.float32)
    matched = set()
    with path.open() as f:
        for record in SeqIO.parse(f,"fasta"):
            match = re.fullmatch(r"[^|]+\|([^:]+)::[^:]+:(\d+)-(\d+)\([+-]\)",record.id)
            if not match or int(match[3])-int(match[2])!=len(record.seq):
                raise ValueError("Upstream coordinate mismatch")
            gene = mapping.get(match[1]) if species=="rice" else match[1]
            if gene not in index:
                continue
            if gene in matched:
                raise ValueError("Nonunique upstream join")
            matched.add(gene)
            seq = str(record.seq).upper()[-2048:]
            if len(seq)<256 or set(seq)-set("ACGTN") or seq.count("N")>.01*len(seq):
                continue
            result[index[gene]] = dna_features(seq)
    info.update(matched=len(matched),valid=int((result.sum(1)>0).sum()))
    return result,info


def extract(legacy,sp):
    base = legacy/"external/vanburen_drought_meta_2026"
    groups,audit = candidates(base,sp)
    filename,expected,*_ = FILES[sp]
    path = base/"dryad"/filename
    if sha256(path)!=expected:
        raise ValueError("Dryad digest mismatch")
    selected = {r for g in groups.values() for r in g}
    genes, values = [],[]
    with path.open() as f:
        reader = csv.reader(f,delimiter="\t")
        key,*columns = next(reader)
        indices = np.asarray([i for i,n in enumerate(columns) if n in selected])
        names = [columns[i] for i in indices]
        totals = np.zeros(len(columns))
        if set(names)!=selected or key!="GeneID":
            raise ValueError("Missing run")
        for row in reader:
            if len(row)!=len(columns)+1 or not row[0]:
                raise ValueError("Invalid TPM row")
            vector = np.array(row[1:],np.float64)
            if not np.isfinite(vector).all() or vector.min()<0:
                raise ValueError("Invalid TPM value")
            totals += vector
            values.append(vector[indices].astype(np.float32))
            genes.append(row[0])
    if len(set(genes))!=len(genes):
        raise ValueError("Duplicate gene")
    x = np.asarray(values).T
    dna,info = dna_view(legacy,sp,genes)
    meta = dict(sha256=expected,annotations=audit,dna=info,genes=len(genes),runs=len(columns),
                source=sha256(Path(__file__)),totals=np.percentile(totals,[0,5,50,95,100]).tolist(),
                invalid_totals=[n for n,t in zip(names,totals[indices]) if not 9.5e5<=t<=1.05e6])
    out = PANEL/sp
    out.mkdir(exist_ok=False,parents=True)
    np.savez(out/"matrix.npz",tpm=x,dna=dna,genes=np.array(genes),runs=np.array(names),totals=totals[indices])
    meta["arrays_sha256"]=sha256(out/"matrix.npz")
    (out/"source.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(sp,info,len(genes),meta["totals"],len(meta["invalid_totals"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("legacy",type=Path)
    p.add_argument("species",choices=list(FILES))
    args=p.parse_args()
    extract(args.legacy,args.species)
