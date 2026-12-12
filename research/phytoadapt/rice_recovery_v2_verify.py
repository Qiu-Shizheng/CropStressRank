"""Offline, single-pass assembly. A partial stream is never exposed as an RDS."""

import hashlib
import json
import os
from pathlib import Path
import struct
import zlib

from rice_recovery_v2_fetch import BLOCK, DATA, LEGACY, NAME, PREFIX, SIZE, SPEC, piece


def blocks():
    width = 16 * 1024 ** 2
    for start in range(0, PREFIX, width):
        yield start, width, LEGACY / "{:012d}".format(start), None
    for start in range(PREFIX, SIZE, BLOCK):
        stop = min(start + BLOCK, SIZE)
        path = piece(start, stop)
        yield start, stop - start, path, path.with_suffix(".sha256").read_text().strip()


def assemble(parts, target, size):
    # zlib with a gzip wrapper checks both the trailer CRC32 and ISIZE.
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    digest = hashlib.sha256()
    expanded = 0
    trailer = b""
    manifest = []
    for start, length, path, expected in parts:
        if target.tell() != start or path.stat().st_size != length:
            raise ValueError("Missing, overlapping or short range at {}".format(start))
        content = path.read_bytes()
        fingerprint = hashlib.sha256(content).hexdigest()
        if len(content) != length or (expected is not None and expected != fingerprint):
            raise ValueError("Changed range at {}".format(start))
        manifest.append(dict(start=start, bytes=length, sha256=fingerprint))
        digest.update(content)
        target.write(content)
        trailer = (trailer + content[-8:])[-8:]
        for offset in range(0, length, 131072):
            expanded += len(decoder.decompress(content[offset:offset + 131072]))
    if target.tell() != size or not decoder.eof or decoder.unused_data:
        raise ValueError("Wrong size, truncated gzip or trailing data")
    crc, isize = struct.unpack("<II", trailer)
    if expanded % (2 ** 32) != isize:
        raise ValueError("Invalid uncompressed size")
    return dict(bytes=size, sha256=digest.hexdigest(), gzip_crc32="{:08x}".format(crc),
                gzip_eof_crc_isize_verified=True, uncompressed_bytes=expanded, ranges=manifest)


def main():
    if os.environ.get("SLURM_JOB_PARTITION") not in ("q04", "q05"):
        raise SystemExit("Requires q04 or q05")
    output = DATA / ("run_" + os.environ["SLURM_JOB_ID"])
    output.mkdir(mode=0o700)
    partial = output / (NAME + ".partial")
    with partial.open("xb") as stream:
        report = assemble(blocks(), stream, SIZE)
    partial.rename(output / NAME)
    report.update(source=SPEC["url"], expected_bytes=SIZE, legacy_bytes=PREFIX,
                  partition=os.environ["SLURM_JOB_PARTITION"],
                  extractor_sha256=hashlib.sha256(
                      Path(__file__).with_name("extract_rice_metadata.R").read_bytes()).hexdigest())
    (output / "integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified", report["bytes"], report["sha256"], report["gzip_crc32"], flush=True)


if __name__ == "__main__":
    main()
