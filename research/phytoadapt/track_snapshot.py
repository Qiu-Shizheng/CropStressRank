"""Pin a noncommercial subset of the revised NTv3 benchmark (measurements only)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess

REV = "a2ecf1ecd03cc5029a6b5558bbdd3b7a92addcc4"
REPO = "InstaDeepAI/NTv3_benchmark_dataset_revised"
FOLDER = Path(__file__).resolve().parents[1]/"data/track_snapshot"
PLANTS = {"rice":"IRGSP-1.0","maize":"Zm-B73-REFERENCE-NAM-5.0","arabidopsis":"TAIR10"}


def valid(path, item):
    if not path.exists() or path.stat().st_size!=item["size"]:
        return False
    if item.get("lfs"):
        with path.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()==item["lfs"]["oid"]
    return hashlib.sha1(b"blob %d\0"%item["size"]+path.read_bytes()).hexdigest()==item["oid"]


def fetch(item):
    name = item["path"]
    file = FOLDER/name
    file.parent.mkdir(exist_ok=True,parents=True)
    if valid(file,item):
        return name,True
    temporary = file.with_suffix(file.suffix+".part")
    for suffix in ("","?download=true"):
        cmd = ["curl","-q","-fsSL","--max-time","65","--connect-timeout","10","--max-filesize",
               str(item["size"]),"-o",str(temporary),
               f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}{suffix}"]
        result = subprocess.run(cmd,capture_output=True)
        if result.returncode==0 and valid(temporary,item):
            temporary.replace(file)
            return name,True
    return name,False


if __name__ == "__main__":
    if socket.gethostname().split(".")[0]!="ln02":
        raise SystemExit("Network on login node only")
    tree = json.loads(subprocess.check_output(["curl","-q","-fsSL","--max-time","24",
                     f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}?recursive=true&limit=500"]))
    subset = [x for x in tree if re.fullmatch(r"(arabidopsis|rice|maize)/(splits\.bed|functional_tracks/SRR\d+\.bigwig)|benchmark_metadata\.tsv|README\.md",x["path"])]
    if len(subset)!=31:
        raise ValueError("Unexpected tree")
    FOLDER.mkdir(exist_ok=True,parents=True)
    (FOLDER/"manifest.json").write_text(json.dumps(subset,indent=2)+"\n")
    with ThreadPoolExecutor(5) as executor:
        for name,ok in executor.map(fetch,subset):
            print(name,ok,flush=True)
    if not all(valid(FOLDER/x["path"],x) for x in subset):
        raise SystemExit("Incomplete or checksum mismatch")
