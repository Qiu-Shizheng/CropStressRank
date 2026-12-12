# PhytoAdaptFM research rebuild

Start with [masked-study transfer](phytoadapt/STUDY_TRANSFER_ZH.md), the [CPU reproduction guide](phytoadapt/STUDY_REPLAY.md) and [prior task register](phytoadapt/TRANSFER_ZH.md). All new models are research experiments. The released package is unchanged.

The active main model is [PhytoAdaptFM](phytoadapt/README.md), implemented and pretrained from scratch. Its [Chinese design](phytoadapt/README_ZH.md) supersedes the public-backbone candidate described in the initial audit. The released inference model remains available through `cropstressrank`; research checkpoints have separate provenance and are not replacements for release weights.

**Status:** two six-epoch sequence runs, paired reporter-transfer fits, data audits and actual source-data figures are complete. Masked pretraining has not improved reporter transfer. New external functional performance has not been established.

- [Active Chinese design](phytoadapt/README_ZH.md)
- [Active measured status](phytoadapt/STATUS_ZH.md)
- [Active architecture literature](phytoadapt/PRIOR_ART_ZH.md)
- [Completed results, machine readable](reports/phytoadapt_completed_results.json)
- [Scientific continuation record](phytoadapt/CONTINUATION.md)

## Initial Audit And Comparator Files

The following links and commands retain the initial audit and public-backbone comparator work. They are not the current main-model training recipe; use `phytoadapt/README.md` for that recipe.

- [Detailed Chinese research design](RESEARCH_DESIGN_ZH.md)
- [Current measured status and next actions](STATUS_ZH.md)
- [Research questions and constraints](BRIEF_ZH.md)
- [Verified primary references](REFERENCES.md)
- [Data registry](datasets.json)
- [Pinned model registry](models.json)
- [Legacy data audit](reports/legacy_audit.json)
- [Download outcomes](reports/downloads.json)
- [Consolidated artifact and run status](reports/current_status.json)
- [Atlas acquisition](reports/atlas_downloads_proxy.json)
- [Parsed atlas matrices](reports/atlas_matrices.json)
- [Source overlap and sample audit](reports/source_audit.json)
- [Published baseline compatibility audit](reports/pasrga_compatibility.json)

## Scientific scope

Learn a reusable representation from versioned DNA, proteins and measured molecular data. Evaluate gene prioritization, stress-type prediction and sequence-to-regulation transfer. Intervention direction and allele effects require their own audited experimental outcomes; these tasks are enabled only after suitable labels are assembled.

The earlier PlantCAD2-S integration is retained as a comparator, not the main model. `model.py`, `backbone.py` and `pretrain.py --dna-backbone` reproduce that integration. The main implementation and training entry point are now under `phytoadapt/`. A same-study reporter adaptation has completed; external regulatory transfer and functional performance remain unestablished.

## Reproduce the data preparation

Install the released package and research dependencies in an isolated environment:

```bash
python -m pip install -e '.[research]'
python -m research.fetch_data --workers 3 --max-mb 150
python -m research.audit_public
python -m research.prepare_atlas
python -m research.fetch_data --registry research/metadata_registry.json
python -m research.audit_sources
```

Every artifact receives a timestamp and SHA256. Files remain quarantined until the assembly mapping, evidence, experimental design and licensing checks pass. Public spreadsheets contain raw phenotype values; their presence alone does not establish admitted training labels.

`prepare_atlas` converts the downloaded rice accessibility and soybean expression/accessibility matrices into checked numeric arrays. It preserves the authors' values, handles the omitted row-name header in R-style tables, and records shared regions across tissues. The rice file named CPM contains negative numbers; it is not admitted as raw counts. Matrix conversion alone does not complete unit, reference-sequence or replicate mapping. GEO metadata identifies MSU7 for rice and Williams 82 v4 for soybean.

The optional legacy migration requires an existing research workspace and the historical files named by the migration tool:

```bash
python -m research.migrate_legacy \
  --legacy-root /path/to/research-workspace \
  --output research/data/legacy \
  --report research/reports/legacy_audit.json
```

This preserves original labels as provenance while keeping functional supervision disabled until primary-source review. It creates a development corpus, aligned numeric protein embeddings and a leakage audit. No object-array loading is required.

## Development pretraining

```bash
python -m research.pretrain \
  --records research/data/legacy/pretraining_records.jsonl \
  --proteins research/data/legacy/proteins.npz \
  --output research/runs/development_run \
  --development --device cuda --memory-gib 8 \
  --max-bp 2048 --width 128 --layers 2 \
  --train-limit 1024 --val-limit 256 --epochs 3
```

This run tests masked nucleotide reconstruction and masked protein reconstruction on real sequences. Species/source sampling is balanced; validation masks remain fixed; normalization is fitted on training proteins only. A validation-selected checkpoint, optimizer, learning-rate scheduler, random-generator state and loss history are saved. Function, stress, response, expression, accessibility and intervention heads remain explicitly untrained.

Production mode omits `--development` and requires complete family assignments and passing split audits. Test species cannot enter training or validation. The present migrated weak-response corpus does not satisfy the production family gate yet.

## Pretrained backbone integration

Acquire pinned files on a network-enabled host:

```bash
python -m research.fetch_data --registry research/models.json \
  --output research/data/models --max-mb 1024 \
  --report research/reports/model_downloads.json
```

The tested CUDA environment uses PyTorch 2.6.0+cu124, Transformers 4.57.1 and mamba-ssm 2.2.4. The Mamba extension must match PyTorch and CUDA; install and validate it before submitting an offline job. This optional backbone is not required by the released inference package or CPU tests.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m research.pretrain \
  --records research/data/legacy/pretraining_records.jsonl \
  --proteins research/data/legacy/proteins.npz \
  --dna-backbone research/data/models/plantcad2_small \
  --backbone-manifest research/reports/model_downloads.json \
  --output research/runs/backbone_integration \
  --development --device cuda --memory-gib 8 \
  --max-bp 2048 --width 128 --layers 2 \
  --train-limit 4 --val-limit 2 --batch-size 2 --epochs 2
```

This is an integration test, not a functional-training recipe. The DNA backbone remains frozen, its token features are computed from the masked input, and only the shared fusion/reconstruction layers are optimized. Left padding is excluded before backbone inference. The run manifest distinguishes frozen backbone parameters, trainable fusion parameters and untrained task heads. Freeze the data and verify all production gates before scaling.

Only the explicitly selected CUDA device should be visible to the process. The memory budget limits PyTorch allocation and retains a 6 GiB free-memory check before model loading; this does not reserve memory against other users' concurrent jobs. `CUDA_CACHE_DISABLE=1` was needed for the local shared-cache integration test and is optional elsewhere.

## Evidence and evaluation

`contracts.py` validates records and functional evidence. `losses.py` implements masked supervised losses, evidence-weighted within-domain ranking and nonnegative positive-unlabeled risk. PU learning requires an externally estimated class prior; balanced case-control sampling is not an estimate of real gene prevalence.

`evaluation.py` reports AP, AP lift, AUROC, precision, recall, F1, MCC, balanced accuracy, Brier score and budget-based recall. Ties at the selection boundary use expected random tie-breaking. Use classification metrics only when the label and sampling definitions support them; positive-only collections cannot measure specificity or precision.

Small-cohort recall lift uses the actual rounded selection budget. Regression evaluation reports MSE, MAE, R-squared and Pearson/Spearman correlation; undefined statistics for constant targets are returned as null. Function and stress-type outputs cannot access condition tokens. Conditional molecular/phenotype heads use the shared encoder with a separate attention mask.

```bash
python -m pytest -q tests/test_research_contracts.py
```

## Release gates

1. Verified source and coordinate mapping for every included dataset.
2. Explicit masks for missing modalities and unobserved labels.
3. Independent source, family, species and temporal evaluations with documented exposure to public backbone pretraining.
4. Strong, budget-matched baselines and mechanism-specific ablations.
5. Reproducible improvement in several distinct downstream tasks, with uncertainty at the biological sampling unit.
6. Separate measured findings, untested hypotheses and experiment recommendations.
