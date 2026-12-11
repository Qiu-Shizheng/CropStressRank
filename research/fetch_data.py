from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import time
import urllib.request
from urllib.parse import urlsplit, urlunsplit
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def validate(path: Path):
    with path.open("rb") as handle:
        prefix = handle.read(512).lstrip().lower()
    if prefix.startswith((b"<!doctype html", b"<html")):
        raise ValueError("Server returned HTML instead of data")
    if path.suffix in {".zip", ".xlsx"}:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Corrupt archive")
            if path.suffix == ".xlsx" and "xl/workbook.xml" not in archive.namelist():
                raise ValueError("File is not an XLSX workbook")
    elif path.suffix == ".json":
        json.loads(path.read_text())
    elif path.suffix == ".gz" or prefix.startswith(b"\x1f\x8b"):
        with gzip.open(path, "rb") as handle:
            while handle.read(1024 * 1024):
                pass


def verify_expected(path, entry):
    if entry.get("bytes") is not None and path.stat().st_size != entry["bytes"]:
        raise ValueError("Artifact does not match reviewed byte count")
    for algorithm in ("sha256", "md5"):
        if entry.get(algorithm):
            digest = hashlib.new(algorithm)
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != entry[algorithm]:
                raise ValueError(f"Artifact does not match publisher {algorithm}")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(resource, entry, output, max_mb, environment_proxy=False):
    destination = output / resource["id"] / entry["name"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    info = {"resource": resource["id"], "file": entry["name"], "url": entry["url"], "doi": resource["doi"], "role": resource["role"], "license": resource["license"], "admission": "quarantine", "retrieved_at": datetime.now(timezone.utc).isoformat()}
    partial = destination.with_name(destination.stem + ".partial" + destination.suffix)
    try:
        if not destination.exists():
            opener = urllib.request.build_opener(urllib.request.ProxyHandler() if environment_proxy else urllib.request.ProxyHandler({}))
            request = urllib.request.Request(entry["url"], headers={"User-Agent": "CropStressRank-Research/2.0 (public academic data acquisition)"})
            for attempt in range(3):
                try:
                    with opener.open(request, timeout=45) as response, partial.open("wb") as handle:
                        if response.status != 200:
                            raise ValueError("Full download requires HTTP 200, not a partial response")
                        expected_length = response.headers.get("Content-Length")
                        redirected = urlsplit(response.url)
                        info["final_url"] = urlunsplit(redirected._replace(query="", fragment=""))
                        size = 0
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            size += len(chunk)
                            if size > max_mb * 1024**2:
                                raise ValueError("Artifact exceeds configured size limit")
                            handle.write(chunk)
                        if expected_length is not None and size != int(expected_length):
                            raise ValueError("Download ended before the declared content length")
                    validate(partial)
                    verify_expected(partial, entry)
                    partial.replace(destination)
                    break
                except Exception:
                    if partial.exists():
                        partial.unlink()
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        validate(destination)
        verify_expected(destination, entry)
        info.update(status="downloaded_validated", bytes=destination.stat().st_size, sha256=file_sha256(destination))
    except Exception as error:
        info.update(status="failed", error=f"{type(error).__name__}: {error}")
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=Path("research/datasets.json"))
    p.add_argument("--output", type=Path, default=Path("research/data/public"))
    p.add_argument("--report", type=Path, default=Path("research/reports/downloads.json"))
    p.add_argument("--resources", nargs="*")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--max-mb", type=int, default=100)
    p.add_argument("--environment-proxy", action="store_true")
    args = p.parse_args()
    resources = json.loads(args.registry.read_text())["resources"]
    if args.resources:
        resources = [r for r in resources if r["id"] in args.resources]
    results = []
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, r, entry, args.output, args.max_mb, args.environment_proxy) for r in resources for entry in r["files"]]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            args.report.write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps({k: result[k] for k in ("resource", "file", "status")}), flush=True)
    print(json.dumps({"downloaded": sum(r["status"] == "downloaded_validated" for r in results), "failed": sum(r["status"] == "failed" for r in results)}))


if __name__ == "__main__":
    main()
