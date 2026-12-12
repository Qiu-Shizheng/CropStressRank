# Transfer experiments

Use the repository root as the working directory. The release package, the original 25.3M-parameter encoder, the paired feature model and the temporal kernel have separate weights. This protocol documents the research experiments. A clean clone lacks local data and historical model checkpoints. Download only from a network-enabled login node. Run all numerical stages offline on a compute node with their inputs staged. All destinations below are new-run names. Do not overwrite a completed run.

## Inputs

- The GO process experiment uses the exact [GAF sources](../datasets.json) in `research/data/public/go2026`, the [similarity-partitioned corpus](../reports/phytoadapt_similarity_partition.json) and two strand-oriented intergenic FASTA files. See the [pinned hashes](../reports/transfer/pair_data.json). Use the Arabidopsis TAIR10 and rice IRGSP-1.0 references. Each FASTA header has form `record|gene::chrom:start-end(+)` with zero-based half-open genomic coordinates and the sequence in transcriptional orientation. These upstream intervals are proxies. The historical upstream and similarity files are local prerequisites. Recreating them with different annotations defines a new experiment.
- Download RAP-DB using `python -m research.phytoadapt.phenotype_sources --fetch`. This validates the official snapshots and does not automatically issue functional labels.
- For the optional measurement experiment, fetch `python -m research.phytoadapt.track_snapshot` on the login node. The [revised track dataset](https://huggingface.co/datasets/InstaDeepAI/NTv3_benchmark_dataset_revised) is CC BY-NC 4.0. Only aggregate scores are published. The download includes 26 Ribo-seq tracks, three BED files, a README and the metadata. Install `pyBigWig==0.3.24` in the analysis environment before moving offline.
- For the original reporter cohorts and checkpoints, use the [phase I instructions](README.md). The frozen evaluation verifies both SHA-256 digests before inference. The local filenames are defined in [saturation_eval.py](saturation_eval.py).
- See [field data](FIELD_TRANSFER_ZH.md) for the archived counts and author sample mapping. Preserve gene order separately per genotype.

## Offline commands

Use one authorized device for the GPU commands. The training scripts require a single visible CUDA device, at least 20 GiB free and an allocator limit of 14 GiB. The frozen reporter evaluation uses a 12 GiB limit. Scripts do not pick another GPU on failure. Use a separate checkout or run namespace for each rerun.

```bash
export MKL_THREADING_LAYER=sequential
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
PAIRS=research/data/response_pairs_v1
RUN=research/runs/response_pairs_v1
python -m research.phytoadapt.response_pairs \
  --corpus research/data/phytoadapt_similarity_partition/records.jsonl \
  --go research/data/public/go2026 \
  --arabidopsis "$TAIR10_UPSTREAM" --rice "$IRGSP_UPSTREAM" --output "$PAIRS"
python -m research.phytoadapt.response_features "$PAIRS"
python -m research.phytoadapt.pair_train "$PAIRS" "$RUN"
python -m research.phytoadapt.pair_eval "$PAIRS" "$RUN"
python -m research.phytoadapt.pair_specificity
python -m research.phytoadapt.track_pairs
python -m research.phytoadapt.track_transfer
python -m research.phytoadapt.track_comparison
python -m research.phytoadapt.saturation_eval
python -m research.phytoadapt.field_transfer --report research/runs/field_recheck.json
python -m research.phytoadapt.field_gate
python -m research.phytoadapt.field_context
python -m research.phytoadapt.field_missing
```

The original field audit refuses an existing report. Compare the recheck with the tracked field report before fitting the temporal models. Start with a fresh array directory.

## Rice

The [recovery record](../reports/rice_recovery_v2.md) documents the 33 GEO files, author object, sample-barcode validation and exact fingerprint. The resumable recovery helper is specific to a staging area with eight earlier 16 MiB chunks. For a new download, start from the linked complete author RDS and verify its fingerprint. Extract with `Rscript --vanilla research/phytoadapt/extract_rice_metadata.R "$RDS" "$METADATA"` using R 4.3.3 and SeuratObject 5.2.0. The cluster-specific extraction job is optional. The column fingerprint tool reads the previously audited matrix files under the scheduler. Use the corresponding metadata and fingerprint pair from the same recovery.

```bash
python -m research.phytoadapt.rice_recovery_v2_columns
python -m research.phytoadapt.rice_populations "$RAW_COLUMNS_GZ" "$METADATA/author_cell_metadata.csv.gz" research/data/rice_population_diagnostic_v1
python -m research.phytoadapt.rice_depth
```

The published recovery checks include compressed-table hashes. Regenerated gzip timestamps may change a digest. Re-audit the exact new inputs with [the join tool](rice_recovery_v2_audit.py) in an isolated namespace before use. The code rejects mismatched digests.

## Outputs

- The primary paired run stores the full panel, gene-level predictions, per-seed weights, histories, and `rankings.csv` locally. Every ranking is scoped to a named candidate set. The public reports contain aggregate metrics only.
- `measurement_transfer_v1` stores separate weights from the measurement follow-up. Its fresh downstream heads differ from the first experiment. Compare methods inside a run, never by swapping checkpoints across runs.
- The temporal modules store per-context arrays, parameters and aggregate reports. Test-season outcomes enter scoring only. Some contexts share plots or controls.
- Render from the public reports with `python -m research.phytoadapt.transfer_figure`. Only the maintainer export uses `--publish` to copy newly generated aggregate reports from staged inputs. The plotted points are also in [source.csv](figures/transfer/source.csv). The figure uses no network or private inputs.
- Run the tests with `PYTHONPATH=.:src python -m pytest -q`. The research dependencies are separate from the release inference package. Floating-point ordering and model parameters may vary across accelerators.
