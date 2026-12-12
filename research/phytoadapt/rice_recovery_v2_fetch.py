"""Bounded ln02-only recovery of the GSE313726 author object."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research/data/rice_recovery_v2"
PARTS = DATA / "parts"
SPEC = json.loads(Path(__file__).with_name("rice_annotation_registry.json").read_text())["resources"][0]["files"][0]
NAME, SIZE = SPEC["name"], SPEC["bytes"]
LEGACY = ROOT / "research/data/public/rice2026_leaf_stress_annotations" / (NAME + ".parts")
BLOCK = 4 * 1024 ** 2
PREFIX = 8 * 16 * 1024 ** 2


def exact_range(headers, start, stop, length):
    # curl also emits proxy CONNECT headers. Only accept the final response.
    lines = headers.strip().split(b"\r\n\r\n")[-1].lower().splitlines()
    if not lines or not re.match(rb"^http/\S+ 206(?: |$)", lines[0]):
        return False
    expected = {"content-range": "bytes {}-{}/{}".format(start, stop - 1, SIZE),
                "content-length": str(stop - start)}
    for key, value in expected.items():
        values = [line.split(b":", 1)[1].strip() for line in lines if line.startswith(key.encode() + b":")]
        if values != [value.encode()]:
            return False
    return length == stop - start


def piece(start, stop):
    return PARTS / "{:012d}-{:012d}".format(start, stop - 1)


def present(path, length):
    record = path.with_suffix(".sha256")
    return (path.is_file() and path.stat().st_size == length and record.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == record.read_text().strip())


def fetch(start, stop, route, seconds):
    path = piece(start, stop)
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    if route == "proxy":
        proxy = os.getenv("https_proxy") or os.getenv("HTTPS_PROXY", "")
        parsed = urlsplit(proxy)
        if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
                or parsed.username is not None or parsed.password is not None or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment):
            return "no_local_proxy"
        env["https_proxy"] = proxy
    cmd = ["curl", "-q", "-s", "--connect-timeout", "9", "--max-time", str(seconds),
           "--max-filesize", str(stop - start), "-H", "Accept-Encoding: identity",
           "-r", "{}-{}".format(start, stop - 1), "-D", "-", "-o", "/dev/stderr", SPEC["url"]]
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        return "curl_{}".format(result.returncode)
    if not exact_range(result.stdout, start, stop, len(result.stderr)):
        return "invalid_range"
    path.write_bytes(result.stderr)
    path.with_suffix(".sha256").write_text(hashlib.sha256(result.stderr).hexdigest() + "\n")
    return "accepted"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=420)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--route", choices=["direct", "proxy"], default="proxy")
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != "ln02":
        raise SystemExit("Network allowed only on ln02")
    os.umask(0o077)
    PARTS.mkdir(exist_ok=True, parents=True)
    deadline = time.monotonic() + args.seconds
    pending = [(s, min(s + BLOCK, SIZE)) for s in range(PREFIX, SIZE, BLOCK)]
    pending = [(s, t) for s, t in pending if not present(piece(s, t), t - s)]
    print("missing", len(pending), flush=True)

    def attempt(bounds):
        remaining = int(deadline - time.monotonic())
        if remaining < 5:
            return "deadline"
        return fetch(*bounds, args.route, min(remaining, 58))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for trial in range(3):
            futures = {pool.submit(attempt, bounds): bounds for bounds in pending}
            pending = []
            for future in concurrent.futures.as_completed(futures):
                status = future.result()
                start, stop = futures[future]
                print(args.route, trial, start, stop, status, flush=True)
                if status != "accepted":
                    pending.append((start, stop))
            if not pending or time.monotonic() >= deadline - 5:
                break
    if pending:
        raise SystemExit("Incomplete: {} missing ranges".format(len(pending)))


if __name__ == "__main__":
    main()
