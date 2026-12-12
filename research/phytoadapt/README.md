# PhytoAdaptFM

**Latest evidence** · [Drought study](STUDY_TRANSFER_ZH.md) · [Run the two CPU models](STUDY_REPLAY.md) · [Results](../reports/study/) · [Figure](figures/study/study.pdf) · [Previous experiments](TRANSFER_ZH.md).

The paired sequence and temporal models are separate experimental systems. A catalogue rank estimates retrieval of an annotation. The field model needs historical expression data. Neither is a validated predictor of crop tolerance.

A from-scratch research model for plant stress adaptation, regulatory responses and genetic intervention prioritization.

**Development status:** two six-epoch sequence runs and a paired reporter-transfer experiment have completed. The masked-sequence pretraining has not improved the reporter benchmark over the same architecture trained from scratch. Functional, stress-type and plant stress-response heads still require audited supervision. These checkpoints are not validated stress-gene predictors.

- [Detailed research design in Chinese](README_ZH.md)
- [Verified architecture and training references](PRIOR_ART_ZH.md)
- [Measured status](STATUS_ZH.md)
- [New dataset registry](new_data_registry.json)
- [Replicate-resolved rice registry](rice2026_registry.json)

## Architecture

PhytoAdaptFM jointly processes raw regulatory DNA and amino-acid sequences with independently initialized multiscale encoders. Learned latent slots read both modalities through missingness-aware gates and interaction blocks. Functional tasks use the condition-independent representation. Condition-dependent tasks re-read local sequence memory and predict differences between shared state functions.

No public model checkpoint or frozen embedding is loaded. Published models remain external comparators. Latent attention, convolution and masking are established techniques; conditional readback and the evidence-separated task design are hypotheses under evaluation.

## Prepare Raw Sequences

The migration interfaces require the legacy research corpus and reference FASTA files. Released inference weights alone are insufficient to reproduce research training.

```bash
python -m research.phytoadapt.prepare_corpus \
  --legacy-records research/data/legacy/legacy_records.jsonl \
  --pretraining-records research/data/legacy/pretraining_records.jsonl \
  --protein-dir /path/to/reference-proteins \
  --output research/data/phytoadapt_raw \
  --report research/reports/phytoadapt_corpus.json

python -m research.phytoadapt.quality_corpus \
  --input research/data/phytoadapt_raw/raw_sequences.jsonl \
  --output research/data/phytoadapt_quality/records.jsonl \
  --report research/reports/phytoadapt_quality.json
```

FASTA joins use exact gene identifiers and deterministic longest-valid-isoform selection. Genes, reverse-complement DNA identity, protein identity and all known family memberships are grouped before development partitioning. Incomplete family assignments prevent production-mode training. Quality gates remove undersized or mostly unknown modalities, retaining the other modality where available.

## Train the Representation

Install the core package and research dependencies from the repository root. This implementation uses PyTorch without Mamba or Hugging Face remote code.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m research.phytoadapt.pretrain \
  --records research/data/phytoadapt_quality/records.jsonl \
  --output research/runs/phytoadapt_sequence_coverage_v2 \
  --development --device cuda:0 --memory-gib 32 \
  --width 384 --heads 8 --layers 6 --slots 32 \
  --max-bp 2048 --max-aa 6144 --batch-size 256 --val-batch-size 128 \
  --epochs 6 --patience 4 --bf16 --sampling coverage
```

Select the permitted physical GPU before launching. The allocation cap does not reserve memory against other processes. A 6 GiB additional headroom check is performed. Network access is unnecessary during training.

These limits retain all sequences in the current quality-filtered corpus. Its inherited DNA fragments are at most 2,000 bp: this run does not establish long-context learning. Different limits trigger an audit of cropped views to detect newly identical inputs across partitions.

Logs include masked-symbol cross-entropy and accuracy, training-only unigram baselines, source-macro/worst-group losses, unique sampled records, gradients and memory. Functional and conditional heads are frozen and recorded as untrained. Training uses AdamW, warmup, cosine decay, clipping, fixed validation masks and validation-only selection.

Coverage sampling visits every training record once, then adds 25% draws from a capped uniform/source-balanced mixture. The first diagnostic run over-repeated small groups. Its results are retained, but the two runs have different exposure budgets and are not a controlled sampler ablation.

The completed protein-similarity audit found 8,680 clusters crossing this development split. A new connected partition is prepared with 159,012 training and 25,031 validation records. Existing checkpoints cannot be evaluated as unseen models on that new validation set. The new partition requires retraining and still does not establish complete biological-family coverage for DNA-only records. See [the partition report](../reports/phytoadapt_similarity_partition.json).

Checkpoints include optimizer, scheduler and PyTorch/sampling/masking RNG states. `--resume` restores an unfinished run at a complete epoch boundary and requires matching data, configuration and worker hashes. Preserve the original workers. Completed runs cannot silently be extended. A failure during the history/checkpoint transaction can fail the resume consistency check; retain all artifacts for recovery.

## Encode Input

Each JSONL record contains `record_id`, `sequence` and `protein_sequence`. At least one sequence must be present. DNA uses A/C/G/T/N; proteins use the 20 canonical residues or X. Identifiers align output rows and are not model features.

```bash
python -m research.phytoadapt.encode \
  --checkpoint research/runs/phytoadapt_sequence_coverage_v2/best.pt \
  --input research/phytoadapt/examples/genes.jsonl \
  --output research/runs/example_embeddings.npz --device cpu
```

This interface returns representations and provenance, not scores from untrained heads. Loading uses `torch.load(weights_only=True)` and numeric NumPy archives without object arrays.

## Acquire and Audit Data

Run downloads on the network-enabled login host. Compute jobs use staged files offline.

```bash
python -m research.fetch_data --registry research/phytoadapt/new_data_registry.json \
  --report research/reports/phytoadapt_new_downloads.json
python -m research.fetch_data --registry research/phytoadapt/rice2026_registry.json \
  --report research/reports/phytoadapt_rice_downloads.json --max-mb 150
python -m research.phytoadapt.audit_counts \
  --registry research/phytoadapt/rice2026_registry.json \
  --root research/data/public/rice2026_drought_salinity_leaf \
  --output research/data/phytoadapt_rice/sample_counts.npz \
  --report research/reports/phytoadapt_rice_counts.json
```

The count audit checks dimensions, unique identifiers, finite nonnegative integer counts and sparse-entry totals. Whole-sample pseudobulk does not establish cell-intrinsic responses or functional labels. Reference mapping, batch matching, units, cell-type annotation and independent partitions remain separate requirements.

## Measured Sequence-Edit Task

The first regulatory transfer experiment uses the GATC-design cohort from [Voichek et al.](https://doi.org/10.1038/s41588-024-01907-3). It predicts matched edited-minus-reference log2 reporter activity in two reporter backbones. This is a same-study, source-gene-held-out assay task, not a stress-function or unseen-species benchmark. Published activities are targets only.

```bash
python -m research.phytoadapt.prepare_reporter \
  --workbook research/data/public/plant2024_sequence_interventions/supplementary_tables.xlsx \
  --output research/data/phytoadapt_reporter_gatc_v1 \
  --report research/reports/phytoadapt_reporter_gatc_v1.json

python -m research.phytoadapt.reporter_transfer \
  --records research/data/phytoadapt_reporter_gatc_v1/records.jsonl \
  --checkpoint research/runs/phytoadapt_sequence_coverage_v2/best.pt \
  --output research/runs/reporter_transfer --device cuda:0 \
  --memory-gib 8 --batch-size 64 --epochs 15
```

Gene/parent/sequence-connected groups are fixed before fitting. Validation-only selection and gene-balanced losses prevent highly edited genes from dominating. Comparators include zero change, training mean, exact 4-mer Ridge, literature-motif Ridge and the same architecture without pretraining. Undefined correlations for constant predictions remain `null`. Recovery of a completed fit uses `--reuse-fits` with data/training provenance checks and never selects weights using test outcomes.

| Model | 35S test R2 | pTRP1 test R2 |
|---|---:|---:|
| PhytoAdaptFM, sequence pretrained | 0.7714 | 0.7894 |
| PhytoAdaptFM, from scratch | 0.7789 | 0.8017 |
| Exact 4-mer Ridge | 0.7874 | 0.8167 |
| Literature GATC-motif Ridge | 0.8114 | 0.8394 |

These are matched assay-activity regression results. The test contains 716 edits from 143 source genes. [Figures and source data](figures/reporter_transfer/legends.md) include gene-cluster bootstrap intervals, paired comparisons and training curves. [Frozen saturation evaluation](../reports/transfer/saturation.json) covers 11,632 additional edits. Only one source gene belongs to the original held-out test stratum.

## Tests

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

Tests cover difference identities, readback gradients, missing modalities, exact FASTA joins, sequence/family overlap, quality filtering, evidence gates and count integrity.
