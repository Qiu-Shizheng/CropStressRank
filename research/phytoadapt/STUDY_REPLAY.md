# Replaying masked-study transfer

These CPU models predict transcriptional response, not drought tolerance. The raw-sequence encoder and release package are separate. Run from the repository root on the research branch. The [bundle](study_bundle/) contains 18 data-only NumPy parameter files (three training seeds per held species for each task), hashes, and two input formats. The example files contain a deterministic, evenly spaced subset of 50 maize genes. No ranking or threshold determined membership.

## Quick start

Install on an internet-connected machine. Stage packages, the repository and the data before running offline.

```bash
python -m pip install -e '.[research]'
export MKL_THREADING_LAYER=sequential
D=research/phytoadapt/study_bundle
python -m research.phytoadapt.study_predict "$D/history.csv" output.csv --held maize --target PRJEB31651
python -m research.phytoadapt.study_predict "$D/extended.csv" expanded.csv --held maize --target PRJEB31651
```

Compare to [basic output](study_bundle/example.csv) and [extended output](study_bundle/extended_example.csv) within floating-point tolerance. New filenames are required. The program uses two CPU threads and needs no GPU. Never enter the target's observations. Omit any related study in the same source group. The identifier check cannot discover undisclosed aliases. Select the fold that withheld the species: maize, rice or arabidopsis. For other species the basic format supports an average over the nine StudySet checkpoints. Only the sorghum analysis tested that option. The expanded format requires six historical sources and one of the three evaluated folds.

## Reconstruct a real panel

Download [the VanBuren public TPM file](https://datadryad.org/dataset/doi%3A10.5061/dryad.7sqv9s50g) named `maize_TPM.tsv`. Preserve its bytes. The sample list, source groups, file hashes and exclusions are in [cohort.json](../reports/study/cohort.json). A stream parser reads the table but extracts values only from historical columns. It does not require promoters, private weights or ENA access.

```bash
python -m research.phytoadapt.public_history --species maize --target PRJEB31651 --tissue leaf maize_TPM.tsv inputs.csv
python -m research.phytoadapt.study_predict inputs.csv ranked.csv --held maize --target PRJEB31651
```

The full example yields 39,092 rows. Other input files are `rice_TPM.txt.tsv` and `Arabidopsis_TPM_8-14-23.tsv`. Choose an exact source and tissue in the cohort, not an individual accession inside a merged source. The runner checks the original matrix hash. Use the schema below to bring a new dataset.

## Input contract

CSV, header and column order as in [history.csv](study_bundle/history.csv). Each gene must have exactly one row per historical source, with the same source set across genes. Start with a single gene annotation release. Count technical runs once by taking mean TPM per BioSample before applying log2(1 + TPM). For each comparison, subtract the control mean from the drought mean. Require at least two distinct samples per arm. Calculate the squared standard error as the sum of the two unbiased within-arm variances divided by their respective sample sizes. Use only comparisons matching the query tissue in each historical source when available; otherwise use that source's full set.

| Field | Meaning |
|---|---|
| gene, source | Grouping keys only, never neural inputs |
| delta | Mean signed change across retained comparisons for this gene and source |
| se | Mean of the individual comparison standard errors |
| spread | Population standard deviation of the changes, zero for one comparison |
| intensity | Root mean square of delta over **all** genes in that source after tissue selection; compute before subsetting genes |
| same_tissue | 1 for a matching historical tissue, 0 for fallback |
| control | Extended only: mean control log expression across comparisons |
| product | Extended only: delta squared minus variance |
| variance | Extended only: sum of squared comparison standard errors divided by the square of the number of comparisons |

The last three columns must be supplied together, in the order shown in [extended.csv](study_bundle/extended.csv). The basic schema accepts two to seven histories; the main tests used six, and the sorghum test used two. Values must be finite. Different genes should share a stable genome-wide universe across studies. Missing measurements are not zeros.

The basic output is sorted by the root second moment of predicted changes (response_priority). The signed conditional mean is delta. Error_scale estimates predictive dispersion and can include measurement noise. The extended output sorts by repeat_score, an exploratory ranking of expected agreement under disjoint sample splits. Neither output estimates a tolerance probability or an intervention effect.

## Full research reconstruction

The complete run includes a promoter ablation. It requires the original strand-oriented upstream FASTA snapshots and the one-to-one Kitaake cross-reference annotation; a fresh clone alone cannot reproduce those snapshots. For the inference example above no such files are necessary. An independent reconstruction should compare input hashes, grouped contrasts and quantitative outputs, not assume identical binary archives across library versions.

1. Use a separate working tree. Stage `$DATA/external/vanburen_drought_meta_2026/dryad/` with the three original tables and its sibling `github/` with the three labels and read_mapping.txt from [the pinned repository](https://github.com/bobvanburen/Drought_meta_analysis_VanBuren_etal_2024/tree/6ddeb18af196eb4063d658099c5f00b2680673dc). File names and Git blob digests are in [drought_registry.py](drought_registry.py). Stage ENA read-run TSVs using its specified fields under `research/data/drought_registry/` on a network-enabled login node. The original site-specific fetch command may report missing files; explicitly excluded projects do not enter the parser. [Positive-list rules](drought_contrasts.py) reject unknown projects.
2. Stage the files expected by [drought_matrices.py](drought_matrices.py). The assembly-specific manifests in the cohort give the upstream and annotation digests. Compare these before rerunning. For the optional field stage, reproduce [the field contrasts](FIELD_TRANSFER_ZH.md) first.
3. Use a fresh output area. The checked-in report directory must be moved aside in that working tree before regenerating reports. Use a single visible authorized GPU or add `--device cpu` to both trainers. The scripts refuse to overwrite run directories. Always specify the second run directory explicitly. No pretrained weights are loaded.

```bash
BASE="$DATA/external/vanburen_drought_meta_2026"
python -m research.phytoadapt.drought_matrices "$DATA" arabidopsis
python -m research.phytoadapt.drought_matrices "$DATA" rice
python -m research.phytoadapt.drought_matrices "$DATA" maize
python -m research.phytoadapt.drought_contrasts "$BASE" research/data/contrast_v2
python -m research.phytoadapt.study_train
python -m research.phytoadapt.study_repeat --dest research/runs/repeat_v2
python -m research.phytoadapt.study_eval --with-field
python -m research.phytoadapt.repeat_eval --run research/runs/repeat_v2
python -m research.phytoadapt.full_tree_audit
python -m research.phytoadapt.study_figure
```

Omit `--with-field` if the sorghum matrices are unavailable. The [published results](../reports/study/) include the training logs, per-seed signed-model metrics, per-source scores, and complete field results. Export scripts require an empty bundle destination; the distributed weights already support inference. To regenerate in a separate working tree after relocating the distributed bundle:

```bash
python -m research.phytoadapt.study_export
python -m research.phytoadapt.repeat_export --run research/runs/repeat_v2 "$BASE/dryad/maize_TPM.tsv"
```
