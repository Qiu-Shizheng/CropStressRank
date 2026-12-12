"""Aggregate Ribo-seq signal over representative transcript spans on author intervals."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.response_pairs import CORPUS
from research.phytoadapt.track_snapshot import FOLDER, REV, PLANTS, valid

ROOT = Path(__file__).resolve().parents[1]


def segments(lines):
    result = defaultdict(list)
    for line in lines:
        chrom,a,b,split = line.split()
        a,b = float(a),float(b)
        if split not in {"train","val","test"} or not (a.is_integer() and b.is_integer() and 0<=a<b):
            raise ValueError("Invalid BED")
        if any(a<y and b>x for x,y,_ in result[chrom]):
            raise ValueError("BED overlap")
        result[chrom].append((int(a),int(b),split))
    return result


def aggregate():
    import pyBigWig
    manifest = json.loads((FOLDER/"manifest.json").read_text())
    if len(manifest)!=31 or not all(valid(FOLDER/x["path"],x) for x in manifest):
        raise ValueError("Missing or changed track")
    table = list(csv.DictReader((FOLDER/"benchmark_metadata.tsv").open(),delimiter="\t"))
    report = {"revision":REV,"license":"CC-BY-NC-4.0","source":sha256(Path(__file__)), "tracks":{}}
    path = ROOT/"data/response_pairs_v1/rows.jsonl"
    corpus = ROOT/"data/phytoadapt_similarity_partition/records.jsonl"
    if sha256(corpus)!=CORPUS:
        raise ValueError("Stale proteins")
    pairs = [json.loads(line) for line in path.open()]
    index = {r["gene"]:i for i,r in enumerate(pairs)}
    if len(index)!=len(pairs):
        raise ValueError("Nonunique joint IDs")
    spans = {}
    for line in corpus.open():
        r = json.loads(line)
        gene = r["gene_id"]
        if gene not in index or not r.get("protein_sequence"):
            continue
        chrom = re.fullmatch(r"chromosome:([^:]+):(\d+):(\d+):(\d+):(-?1)",r["protein_assembly_header"])
        if not chrom:
            continue
        if chrom[1]!=PLANTS[r["species"]] or pairs[index[gene]]["aa"]!=r["protein_sequence"]:
            raise ValueError("Unmatched assembly or protein")
        value = (r["species"],chrom[2],int(chrom[3])-1,int(chrom[4]))
        if spans.setdefault(gene,value)!=value:
            raise ValueError("Ambiguous representative span")
    target = np.full((len(pairs),4),np.nan,dtype=np.float32)
    split = np.full(len(pairs),"unmapped",dtype="U10")
    for sp,n in (("arabidopsis",4),("rice",14),("maize",8)):
        entries = [r for r in table if r["species_common_name"]==sp]
        if len(entries)!=n or len({r["file_id"] for r in entries})!=n:
            raise ValueError("Unexpected tracks")
        boundaries = segments((FOLDER/sp/"splits.bed").read_text().splitlines())
        groups = defaultdict(list)
        for gene,(organism,chrom,a,b) in spans.items():
            if sp!=organism:
                continue
            for x,y,k in boundaries[chrom]:
                if x<=a<b<=y:
                    groups[chrom].append((a,b,index[gene]))
                    split[index[gene]]=k
        checks,selected = {}, []
        for entry in entries:
            if entry["assay"]!="ribo-seq" or entry["file_assembly"]!=PLANTS[sp]:
                raise ValueError("Metadata mismatch")
            f = FOLDER/sp/"functional_tracks"/(entry["file_id"]+".bigwig")
            if sp=="arabidopsis" or (sp=="rice" and entry["description"].startswith("root_")):
                col = 3 if sp=="rice" else len(selected)
                selected.append(entry["description"])
            else:
                col = None
            with pyBigWig.open(str(f)) as bw:
                if not bw.isBigWig() or bw.header()["nBasesCovered"]<=0:
                    raise ValueError("No measurement")
                for chrom,regions in boundaries.items():
                    if any(b>bw.chroms().get(chrom,0) for a,b,_ in regions):
                        raise ValueError("BED outside assembly")
                checks[entry["file_id"]] = dict(description=entry["description"],sha256=sha256(f),
                                                  covered=bw.header()["nBasesCovered"],column=col)
                if col is None:
                    continue
                for chrom,records in groups.items():
                    values = bw.values(chrom,0,bw.chroms()[chrom],numpy=True)
                    for a,b,i in records:
                        local = values[a:b]
                        if len(local)==b-a and np.isfinite(local).all() and local.min()>=0:
                            target[i,col] = np.log1p(local.mean(dtype=np.float64))
        if sp=="arabidopsis" and not selected[-1].startswith("root_"):
            raise ValueError("Root must be final output")
        if sp=="rice" and len(selected)!=1:
            raise ValueError("Expected one root measurement")
        report["tracks"][sp]=checks
        print(sp, selected, flush=True)
    report.update(rows_sha256=sha256(path),representatives=len(spans),
                  coverage=dict(Counter(f"{r['split']}:{s}:{int(np.isfinite(t).sum())}"
                                        for r,s,t in zip(pairs,split,target))))
    file = FOLDER/"targets.npz"
    with file.open("xb") as stream:
        np.savez_compressed(stream,targets=target,split=split)
    report["signals_sha256"]=sha256(file)
    (FOLDER/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["coverage"])


if __name__=="__main__":
    aggregate()
