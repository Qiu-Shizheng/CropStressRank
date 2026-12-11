from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import openpyxl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("research/data/public/maize2025_drought_pangenome/source_data.xlsx"))
    p.add_argument("--output", type=Path, default=Path("research/data/curated/maize_phenotype_observations.csv"))
    p.add_argument("--report", type=Path, default=Path("research/reports/maize_phenotype_curation.json"))
    args = p.parse_args()
    book = openpyxl.load_workbook(args.input, read_only=True, data_only=True)
    definitions = [
        ("Fig.3d", "ZmUGE2", "overexpression", "B", "A", "ZmUGE2-OE", "unresolved"),
        ("Fig.3d", "ZmUGE2", "knockout", "D", "C", "zmuge2-KO1", "unresolved"),
        ("Fig.3d", "ZmUGE2", "knockout", "E", "C", "zmuge2-KO2", "unresolved"),
        ("Fig.4e", "ZmSIL2", "overexpression", "B", "A", "ZmSIL2-OE1", "Zm00001eb157080"),
        ("Fig.4e", "ZmSIL2", "overexpression", "C", "A", "ZmSIL2-OE2", "Zm00001eb157080"),
        ("Fig.4e", "ZmSIL2", "knockout", "E", "D", "zmsil2-KO1", "Zm00001eb157080"),
        ("Fig.4e", "ZmSIL2", "knockout", "F", "D", "zmsil2-KO2", "Zm00001eb157080"),
    ]
    observations, contrasts = [], []
    for sheet_name, gene, intervention, col, control, genotype, annotation in definitions:
        sheet = book[sheet_name]
        if sheet[f"{col}2"].value != genotype or sheet[f"{control}2"].value != "WT":
            raise ValueError("Workbook layout changed; manual re-curation required")
        values, references = [], []
        for column, group, target in [(col, genotype, values), (control, "WT", references)]:
            for index in range(3, sheet.max_row + 1):
                cell = sheet[f"{column}{index}"]
                if isinstance(cell.value, (int, float)):
                    value = float(cell.value)
                    if not 0 <= value <= 100:
                        raise ValueError("Survival percentage out of bounds")
                    target.append(value)
                    observations.append({"doi": "10.1038/s41588-025-02378-w", "species": "maize", "gene_symbol": gene, "gene_id": annotation, "stress": "drought", "intervention": intervention, "line": genotype, "group": group, "sheet": sheet_name, "cell": cell.coordinate, "endpoint": "survival_percent", "value": value, "replicate_independence": "requires_primary_methods_review", "role": "development_recuration_previously_seen_publication"})
        contrasts.append({"gene_symbol": gene, "gene_id": annotation, "intervention": intervention, "line": genotype, "sheet": sheet_name, "n_reported_treatment_values": len(values), "n_reported_control_values": len(references), "treatment_mean": mean(values), "control_mean": mean(references), "difference_percentage_points": mean(values) - mean(references), "descriptive_direction": "higher_survival" if mean(values) > mean(references) else "lower_survival", "admitted_to_training": False})
    book.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    report = {"source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(), "independent_gene_symbols": 2, "contrasts": contrasts, "data_row_warning": "Controls recur across contrasts; neither lines nor values are independent genes. No inferential p-values or formal negative labels were generated.", "source_typo_warning": "Fig.4e significance-comparison headings mention zmuge2 despite zmsil2 genotype columns; use explicit genotype cells and review original figures.", "novelty_warning": "This publication was already present in the historical evidence catalogue; it is not a new post-freeze source.", "mapping_warning": "ZmUGE2 remains unresolved. ZmSIL2 identifier is inherited from the historical supplementary-table mapping and requires sequence confirmation."}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"genes": 2, "contrasts": len(contrasts), "observations_with_reused_controls": len(observations), "admitted_to_training": 0}))


if __name__ == "__main__":
    main()
