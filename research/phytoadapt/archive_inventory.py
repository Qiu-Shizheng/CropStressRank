from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path, PurePosixPath


def inspect_archive(path):
    members, seen, unsafe = [], set(), []
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            bad = name.is_absolute() or ".." in name.parts or member.name in seen or member.issym() or member.islnk()
            seen.add(member.name)
            row = {"name": member.name, "bytes": member.size, "regular_file": member.isfile(), "unsafe_for_unreviewed_extraction": bad}
            if bad:
                unsafe.append(member.name)
            suffix = name.suffix.lower()
            if member.isfile() and not bad and suffix in {".csv", ".tsv", ".txt", ".md"}:
                handle = archive.extractfile(member)
                text = handle.read(16384).decode("utf-8", errors="replace")
                if suffix in {".csv", ".tsv"} and "\n" in text:
                    header = next(csv.reader(io.StringIO(text), delimiter="," if suffix == ".csv" else "\t"))
                    row["header_fields"] = header[:24]
                    row["header_columns"] = len(header)
                    row["header_preview_limited"] = len(header) > 24
                else:
                    row["text_preview"] = text[:1600]
            members.append(row)
    return {"archive": path.name, "compressed_bytes": path.stat().st_size, "members": members, "member_count": len(members), "regular_files": sum(r["regular_file"] for r in members), "declared_uncompressed_bytes": sum(r["bytes"] for r in members), "unsafe_members": unsafe, "archive_extracted": False, "author_code_executed": False, "training_admitted": False, "scope": "read_only_inventory_not_sample_or_label_quality_admission"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new inventory path")
    result = inspect_archive(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "members"}))


if __name__ == "__main__":
    main()
