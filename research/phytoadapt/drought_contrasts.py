"""A reviewed, positive-list cross-study drought panel. Never derive arms from expression."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.drought_matrices import PANEL
from research.phytoadapt.drought_registry import FILES, STAGE, candidates

EXCLUDE = {
    "PRJEB15161":"one BioSample per arm",
    "PRJNA315516":"combined treatments",
    "PRJNA394661":"chemical treatments",
    "PRJNA494179":"time zero comparator and mixed library designs",
    "PRJNA511671":"shared cross-species experiment",
    "PRJNA592062":"co-treatment, insufficient distinct samples",
    "PRJNA664437":"one BioSample per wild-type arm",
    "PRJNA818809":"PEG proxy",
    "PRJNA530826":"20% PEG-6000 proxy; DOI 10.1007/s13205-019-1880-8",
    "PRJNA300502":"time zero and genotype mismatch",
    "PRJNA449939":"not admitted at metadata freeze",
    "PRJNA527848":"not admitted at metadata freeze",
    "PRJNA805197":"complex vector backgrounds",
    "PRJNA865102":"one wild-type sample per arm",
    "PRJEB50145":"opaque sample numbers",
    "PRJNA274333":"transgenic time series without matching controls",
}
RELATED = {p:g for g,projects in {
    "rice_WW_DR":["PRJNA272723","PRJNA272732","PRJNA272733"],
    "rice_Swarna":["PRJNA608550","PRJNA608552"],
    "rice_idr":["PRJNA649154","PRJNA670511"],
}.items() for p in projects}
TAXA = {"rice":{"39946","39947","4530"},"maize":{"4577"},"arabidopsis":{"3702"}}


def stratum(project, title, genotype, tissue, arm):
    """Return exchangeable within-project comparison key, or None on any mismatch."""
    name = title.lower().strip()
    gt = re.escape(genotype.lower())
    def pair(a,b):
        return (a,b)[arm]
    def exact(pattern):
        m = re.fullmatch(pattern,name)
        return (m[1] if m.lastindex else "matched") if m else None
    if project in EXCLUDE:
        return None
    if project=="PRJDB9678":
        return exact("wt/"+pair("mock","3h dehydration")+r" treatment rep\.\d+")
    if project=="PRJEB10930":
        return exact(r"(t\d+)"+pair("c","s")+r"\d+-1")
    if project=="PRJNA336152":
        return exact(pair("control","drought")+" conditions, wild-type")
    if project=="PRJNA489081":
        return exact(r"\w_\d+: col-0_wt_"+pair("water","drought")+r"_rep\d+")
    if project=="PRJNA651514":
        return exact("col-0-"+pair("ck","d")+r"-\d+")
    if project=="PRJNA766686":
        return exact("at_"+pair("mock","drought")+r"_\d+")
    if project=="PRJNA861282":
        return exact("col-0_"+pair("ww","ws")+r"_(em|exp)_r\d+")
    if RELATED.get(project)=="rice_WW_DR":
        return exact("wt-"+pair("ww","dr")+r"-\d+(?: \(.* control\))?")
    if project=="PRJNA306542":
        return exact(gt+r"\(([a-e])\) "+pair("well-water","drought stress")+r"_rep\d+")
    if project=="PRJNA314526":
        return exact("(long|short) day "+pair("watered","drought")+r"_s\d+")
    if RELATED.get(project)=="rice_Swarna":
        return exact(gt+r"[._]"+pair("control","drought")+r"(?:_panicle)?[.-]\d+")
    if RELATED.get(project)=="rice_idr":
        return exact(pair("control","drought")+r"\d*[ _]wt[ _]rep\d+")
    if project=="PRJNA734967":
        return exact(("nip" if genotype=="Nipponbare" else "ly 241")+r"_(8h|14h)_"+
                     pair("control","drought stress")+r"_rep\d+")
    if project=="PRJNA866990":
        return exact(gt+pair(" control"," drought")+r" replicate \d+")
    if project=="PRJEB31651":
        return exact(pair("ww","wd")+r"(\d+daa)_r\d+")
    if project=="PRJNA291919":
        return exact("maize "+re.escape(tissue)+r" (v\d+|r1)"+pair(""," drought")+r" rep \d+")
    if project=="PRJNA378714":
        return exact(pair("control","drought")+r"_(3d|6d)_rep\d+")
    if project=="PRJNA379712":
        prefix = {"Lv28":"l","H082183":"h"}.get(genotype,"!")
        return exact(prefix+"([ms])"+pair("c","d")+r"\.\d+")
    if project=="PRJNA389717":
        return exact(pair("control","drought")+r"_(time[12])_rep\d+")
    if project=="PRJNA545969":
        return exact(pair("control","drought")+" "+re.escape(tissue)+r"-\d+")
    if project=="PRJNA573054":
        return exact(pair("control","stress")+" "+gt+r"-\d+")
    if project=="PRJNA637522":
        return exact(gt+pair("_ww","_ws1")+r"(?:_rep)?")
    raise ValueError(f"Unreviewed experiment {project}")


def assignments(base,sp):
    groups,_ = candidates(base,sp)
    audit,entries,identities = {},defaultdict(lambda:defaultdict(list)),{}
    for (project,tissue,gt,stage), labels in groups.items():
        file=STAGE/(project+".tsv")
        report = audit.setdefault(project,{"screened":0,"accepted_runs":0,"excluded":Counter()})
        report["screened"]+=len(labels)
        if project in EXCLUDE:
            report["excluded"][EXCLUDE[project]]+=len(labels)
            continue
        raw=list(csv.DictReader(file.open(),delimiter="\t"))
        tab={r["run_accession"]:r for r in raw}
        if len(tab)!=len(raw):
            raise ValueError("Repeated ENA run")
        report["ena_sha256"]=sha256(file)
        for run,arm in labels.items():
            r=tab.get(run)
            if not r or r["tax_id"] not in TAXA[sp] or r["study_accession"]!=project or r["library_strategy"]!="RNA-Seq":
                report["excluded"]["missing_or_conflicting_ena"]+=1
                continue
            sample=r["sample_accession"]
            if not re.fullmatch(r"SAM[END][A-Z]*\d+",sample):
                report["excluded"]["missing_sample"]+=1
                continue
            title=r["sample_title"]
            if title.startswith(("Plant sample","Oryza sativa")):
                title=r["sample_alias"]
            subclass=stratum(project,title,gt,tissue,arm)
            if not subclass:
                report["excluded"]["unmatched_material_or_condition"]+=1
                continue
            k=(project,tissue,gt,stage,subclass)
            if identities.setdefault(sample,(k,arm))!=(k,arm):
                raise ValueError("Conflicting BioSample assignment")
            entries[k][arm,sample].append(run)
    contrasts=[]
    for k, samples in sorted(entries.items()):
        project,tissue,gt,stage,subclass=k
        arms=[{s:sorted(runs) for (a,s),runs in samples.items() if a==arm} for arm in (0,1)]
        n=sum(map(len,samples.values()))
        if min(map(len,arms))<2:
            audit[project]["excluded"]["fewer_than_two_samples_per_arm"]+=n
            continue
        audit[project]["accepted_runs"]+=n
        contrasts.append(dict(project=project,source=RELATED.get(project,project),tissue=tissue,
                              genotype=gt,stage=stage,subclass=subclass,control=arms[0],drought=arms[1]))
    if any(r["accepted_runs"]+sum(r["excluded"].values())!=r["screened"] for r in audit.values()):
        raise ValueError("Run accounting error")
    return contrasts,audit


def make(base,dest):
    result={"worker":sha256(Path(__file__)),"species":{}}
    dest.mkdir(exist_ok=False,parents=True)
    seen,all_runs,profiles = {},set(),{}
    for sp in FILES:
        contrasts,audit=assignments(base,sp)
        path=PANEL/sp
        meta=json.loads((path/"source.json").read_text())
        if sha256(path/"matrix.npz")!=meta["arrays_sha256"]:
            raise ValueError("Panel changed")
        with np.load(path/"matrix.npz",allow_pickle=False) as panel:
            x=panel["tpm"]
            lookup={name:i for i,name in enumerate(panel["runs"])}
        outcome=[]
        for row in contrasts:
            values=[]
            for arm in ("control","drought"):
                samples=[]
                for sample,runs in row[arm].items():
                    if sample in seen or all_runs.intersection(runs):
                        raise ValueError("Sample/run leakage")
                    seen[sample]=row["source"]
                    all_runs.update(runs)
                    if set(runs)&set(meta["invalid_totals"]):
                        raise ValueError("Bad library total")
                    vect=x[[lookup[r] for r in runs]].mean(0)
                    digest=hashlib.sha256(vect.tobytes()).hexdigest()
                    if digest in profiles:
                        raise ValueError(f"Duplicated expression vector {sample} {profiles[digest]}")
                    profiles[digest]=sample
                    samples.append(np.log2(1+vect))
                values.append(np.stack(samples))
            a,b=values
            delta=b.mean(0)-a.mean(0)
            var=b.var(0,ddof=1)/len(b)+a.var(0,ddof=1)/len(a)
            outcome.append(np.stack([delta,np.sqrt(var),a.mean(0)]))
        out=dest/(sp+".npz")
        with out.open("xb") as f:
            np.savez_compressed(f,values=np.stack(outcome))
        report=dict(source=meta,projects=audit,contrasts=contrasts,sha256=sha256(out),
                    sources=sorted({r["source"] for r in contrasts}),unique_projects=len({r["project"] for r in contrasts}),
                    samples=sum(len(r["control"])+len(r["drought"]) for r in contrasts),
                    runs=sum(r["accepted_runs"] for r in audit.values()))
        print(sp,len(contrasts),report["sources"],report["samples"],report["runs"],Counter(r["tissue"] for r in contrasts))
        result["species"][sp]=report
    groups=[s for r in result["species"].values() for s in r["sources"]]
    if len(groups)!=len(set(groups)):
        raise ValueError("Cross-species source aliases")
    (dest/"cohort.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    make(**vars(p.parse_args()))
