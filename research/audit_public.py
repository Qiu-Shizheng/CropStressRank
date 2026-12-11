from __future__ import annotations

import argparse
import csv
import gzip
import json
import zipfile
from collections import Counter
from pathlib import Path


def workbook(path):
    import openpyxl
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = []
    for sheet in book:
        numeric = 0
        nonempty = 0
        preview = []
        for row in sheet.iter_rows(values_only=True):
            populated = [value for value in row if value is not None]
            numeric += sum(isinstance(value, (int, float)) for value in populated)
            nonempty += len(populated)
            if populated and len(preview) < 8:
                preview.append([str(value)[:160] for value in populated[:12]])
        sheets.append({"sheet": sheet.title, "max_row": sheet.max_row, "max_column": sheet.max_column, "nonempty_cells": nonempty, "numeric_cells": numeric, "preview": preview})
    book.close()
    return {"sheets": sheets, "admission": "phenotype_values_present_requires_gene_condition_endpoint_mapping"}


def text_matrix(path):
    opening = gzip.open if path.suffix == ".gz" else open
    rows = 0
    widths = Counter()
    sample = []
    with opening(path, "rt", errors="strict") as handle:
        for line in handle:
            if not line.strip() or line.startswith("!"):
                continue
            delimiter = "\t" if "\t" in line else "," if "," in line else None
            values = next(csv.reader([line], delimiter=delimiter)) if delimiter else line.split()
            rows += 1
            widths[len(values)] += 1
            if len(sample) < 3:
                sample.append([value[:120] for value in values[:12]])
    return {"nonempty_data_lines_including_header": rows, "column_count_distribution": dict(widths), "preview": sample, "admission": "requires_assembly_feature_and_biological_replicate_mapping"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("research/data/public"))
    parser.add_argument("--output", type=Path, default=Path("research/reports/public_file_audit.json"))
    args = parser.parse_args()
    result = []
    for path in sorted(args.root.glob("*/*")):
        if not path.is_file() or ".partial" in path.name:
            continue
        info = {"resource": path.parent.name, "file": path.name, "bytes": path.stat().st_size}
        try:
            if path.suffix == ".xlsx":
                info.update(workbook(path))
            elif path.suffix == ".zip":
                with zipfile.ZipFile(path) as archive:
                    info.update({"archive_members": [{"name": entry.filename, "bytes": entry.file_size} for entry in archive.infolist()], "admission": "requires_member_level_review"})
            elif path.suffix in {".csv", ".txt", ".gz"}:
                info.update(text_matrix(path))
            elif path.suffix == ".json":
                info["keys"] = list(json.loads(path.read_text()))
            elif path.suffix in {".md", ".R", ".py"}:
                info["text_lines"] = len(path.read_text(encoding="utf-8").splitlines())
                info["parse_scope"] = "text_encoding_only_not_code_execution"
            else:
                raise ValueError("No format validator registered")
            info["parse_status"] = "passed"
        except Exception as error:
            info.update(parse_status="failed", error=f"{type(error).__name__}: {error}")
        result.append(info)
        print(json.dumps({"resource": info["resource"], "file": path.name, "status": info["parse_status"]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    main()
