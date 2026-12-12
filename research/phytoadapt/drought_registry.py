"""Recover ENA sample identities for the pinned Dryad expression matrices."""
import argparse
import csv
import io
import json
import hashlib
import socket
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT/"data/drought_registry"
FILES = {
    "arabidopsis": ("Arabidopsis_TPM_8-14-23.tsv","6861e14dcc14dc5f66ec48c0ccba7e64ad1ec21b0843bbc3670eeec2eada3f49",
                    "Arabidopsis_drought_labels.txt","921b144eda9412351aad783075e25016de1565e9",3702),
    "rice": ("rice_TPM.txt.tsv","ad6684e288bf59569e074a09f6206e9cacd715fd86e3a8accd5ad9674b3a1875",
             "Rice_labels.txt","9a09b699bcb9c5561292eff8676f09b0a4641ce8",4530),
    "maize": ("maize_TPM.tsv","5f7fc42c34fa35e549f6c72fd172c48c962971df68b11e6d4baf486d0687382b",
              "Maize_labels.txt","48aa650215fb19a608e1f217a0e290817fddbbc3",4577),
}
MAPPING = "a0818b6d7a386564a04fa0aca7317b5e1ad8f3f0"
FIELDS = ("run_accession","sample_accession","experiment_accession","sample_title",
          "experiment_title","study_accession","tax_id","library_strategy","sample_alias")
URL = "https://www.ebi.ac.uk/ena/portal/api/filereport?"


def git_rows(path, digest, sep):
    content = path.read_bytes()
    if hashlib.sha1(b"blob %d\0"%len(content)+content).hexdigest()!=digest:
        raise ValueError(f"Changed Git blob: {path.name}")
    return list(csv.DictReader(io.StringIO(content.decode()),delimiter=sep))


def candidates(base,sp):
    file,_,labels,blob,_ = FILES[sp]
    with (base/"dryad"/file).open() as f:
        first,*runs = next(f).strip().split("\t")
    if first!="GeneID" or len(set(runs))!=len(runs):
        raise ValueError("Bad matrix header")
    tab = git_rows(base/"github"/labels,blob,"\t" if sp=="rice" else ",")
    mapping = defaultdict(list)
    for row in git_rows(base/"github/read_mapping.txt",MAPPING,"\t"):
        if row["Species"].lower()==sp:
            mapping[row["SRA"]].append(float(row["Percent"]))
    groups,counts = defaultdict(dict),Counter()
    allowed = set(runs)
    if len({r["Run"] for r in tab})!=len(tab):
        raise ValueError("Duplicate run annotation")
    for r in tab:
        run = r["Run"]
        label = r["Treatment"].strip().lower()
        genotype = r.get("Genotype",r.get("Ecotype","")).strip()
        tissue = r["Tissue"].strip().lower()
        stage = r.get("Developmental_stage","").strip()
        project = r["BioProject"].strip()
        if run not in allowed:
            counts["not_in_matrix"]+=1
        elif label not in {"drought_stress","drought","control"}:
            counts["unclassified"]+=1
        elif not genotype or genotype=="not_Col-0" or not tissue or not project:
            counts["unspecified_background"]+=1
        elif len(mapping[run])!=1 or not 50<=mapping[run][0]<=100:
            counts["mapping_below_50_or_unresolved"]+=1
        else:
            groups[project,tissue,genotype,stage][run] = int(label!="control")
    keep = {}
    for k,v in groups.items():
        if min(sum(v.values()),len(v)-sum(v.values()))>=2:
            keep[k]=v
        else:
            counts["insufficient_runs"]+=len(v)
    counts["selected_runs"]=sum(map(len,keep.values()))
    counts["matrix_runs_without_annotation"]=len(allowed-{r["Run"] for r in tab})
    return keep,dict(counts)


def fetch(project):
    path = STAGE/(project+".tsv")
    if path.exists():
        return project,True
    query = urlencode(dict(accession=project,result="read_run",fields=",".join(FIELDS),format="tsv",limit=0),safe=",")
    cmd = ["curl","-q","-fsSL","--max-time","32","--connect-timeout","8","--max-filesize","20000000",URL+query]
    for _ in range(2):
        response = subprocess.run(cmd,capture_output=True)
        if response.returncode:
            continue
        records = list(csv.DictReader(io.StringIO(response.stdout.decode()),delimiter="\t"))
        if records and set(FIELDS)<=records[0].keys() and all(r["study_accession"]==project for r in records):
            with path.open("xb") as f:
                f.write(response.stdout)
            return project,True
    return project,False


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--fetch",action="store_true")
    args=p.parse_args()
    projects=set()
    for sp in FILES:
        groups,counts = candidates(args.base,sp)
        projects.update(k[0] for k in groups)
        print(sp,len(groups),counts,flush=True)
    print("projects",len(projects))
    if args.fetch:
        if socket.gethostname().split(".")[0]!="ln02":
            raise ValueError("Fetch on the login node only")
        STAGE.mkdir(exist_ok=True,parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            failed = [key for key,ok in pool.map(fetch,sorted(projects)) if not ok]
        print("failed",failed)
        if failed:
            raise SystemExit(1)
