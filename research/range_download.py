from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from research.fetch_data import validate


def validate_range(status, headers, start, end, size, identity):
    if status != 206 or headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
        raise ValueError("Server did not return the requested exact byte range")
    if headers.get("Content-Length") is not None and int(headers["Content-Length"]) != end - start + 1:
        raise ValueError("Range content length mismatch")
    for key, value in identity.items():
        if headers.get(key) != value:
            raise ValueError("Remote object identity changed")


def download(url, destination, report, size, workers=8, chunk_bytes=16 * 1024**2):
    if not url.startswith("https://") or size < 1 or not 1 <= workers <= 8 or chunk_bytes < 1:
        raise ValueError("Invalid range download settings")
    if destination.exists() or report.exists():
        raise FileExistsError("Use a new download destination and report")
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=45) as response:
        if int(response.headers["Content-Length"]) != size:
            raise ValueError("Remote size differs from reviewed resource")
        identity = {key: response.headers[key] for key in ("ETag", "Last-Modified") if response.headers.get(key)}
    if not identity:
        raise ValueError("Remote object has no stable response identity")
    parts = destination.with_name(destination.name + ".parts")
    parts.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def fetch(start):
        end = min(size - 1, start + chunk_bytes - 1)
        path = parts / f"{start:012d}"
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
                with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as handle:
                    validate_range(response.status, response.headers, start, end, size, identity)
                    count, digest = 0, hashlib.sha256()
                    while block := response.read(1024 * 1024):
                        count += len(block)
                        if count > end - start + 1:
                            raise ValueError("Range exceeds expected length")
                        digest.update(block)
                        handle.write(block)
                if count != end - start + 1:
                    raise ValueError("Truncated range")
                return {"start": start, "end": end, "bytes": count, "sha256": digest.hexdigest()}
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    completed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, start) for start in range(0, size, chunk_bytes)]
        for future in as_completed(futures):
            completed.append(future.result())
            print(json.dumps({"completed_parts": len(completed), "total_parts": len(futures),
                              "validated_bytes": sum(r["bytes"] for r in completed)}), flush=True)
    whole, count = hashlib.sha256(), 0
    partial = destination.with_name(destination.stem + ".assembling" + destination.suffix)
    with partial.open("xb") as handle:
        for row in sorted(completed, key=lambda r: r["start"]):
            if row["start"] != count:
                raise ValueError("Noncontiguous ranges")
            digest = hashlib.sha256()
            with (parts / f"{row['start']:012d}").open("rb") as source:
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    whole.update(block)
                    count += len(block)
                    handle.write(block)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError("A downloaded range changed before assembly")
    if count != size:
        raise ValueError("Final byte count mismatch")
    validate(partial)
    partial.replace(destination)
    result = {"url": url, "file": destination.name, "bytes": size, "sha256": whole.hexdigest(),
              "remote_identity": identity, "parts": sorted(completed, key=lambda r: r["start"]),
              "elapsed_seconds": time.monotonic() - started,
              "status": "exact_ranges_assembled_compression_validated", "training_admitted": False}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bytes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = download(args.url, args.output, args.report, args.bytes, args.workers)
    print(json.dumps({key: result[key] for key in ("file", "bytes", "sha256", "status")}))


if __name__ == "__main__":
    main()
