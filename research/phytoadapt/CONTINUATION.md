# Scientific Continuation Record

**Phase III:** [Masked-study transfer](STUDY_TRANSFER_ZH.md), [public replay](STUDY_REPLAY.md), [results](../reports/study/). Use the corrected 21-source cohort (`contrast_v2`) and runs `study_v2` and `repeat_v2`; always pass the repeat destination explicitly. The preliminary cohort retained a PEG proxy and is superseded. Both phases used the same sorghum series. The 21 source groups and the field data are exposed; freeze new evaluations before testing additional sources. The response models are separate from the sequence encoder.

**Earlier:** [Phase II task map and reproduction](TRANSFER_ZH.md) and [aggregated results](../reports/transfer/). The status below predates cell annotation recovery, paired GO retrieval, Ribo-seq warm starts, the two field studies and frozen saturation inference. Rice retrieval and the third season are now exposed for research and must not be used as fresh confirmatory tests. No downstream result authorizes a crop tolerance claim.

Updated 2026-12-12. This file records reproducible research state, not a conversation transcript.

## Authoritative Entry Points

- `README_ZH.md`: scientific questions, architecture, evidence and task definitions.
- `STATUS_ZH.md`: completed experiments and unresolved prerequisites.
- `PRIOR_ART_ZH.md`: verified primary literature and novelty boundaries.
- `../reports/phytoadapt_completed_results.json`: machine-readable measured results.
- `figures/reporter_transfer/`: all comparator plots, paired gene-bootstrap differences and source data.

The original CropStressRank inference package is retained unchanged. PhytoAdaptFM is a new, randomly initialized raw-sequence model. No public model weights or embeddings are used by its encoder. It is a research prototype; functional and stress-type prediction have not been validated.

## Completed Runs

| Relative run directory | Role | Outcome |
|---|---|---|
| `research/runs/phytoadapt_sequence_v1` | First six-epoch sequence diagnostic | Source-balanced replacement sampling severely undercovered the training population |
| `research/runs/phytoadapt_sequence_coverage_v2` | Six-epoch full-coverage correction | Completed; validation selected epoch 6; sequence recovery improves over training-only unigram frequencies |
| `research/runs/phytoadapt_reporter_scratch_v1` | Nine-epoch scratch reporter adaptation | Original fit preserved; constant-prediction Spearman caused only the first result export to fail |
| `research/runs/phytoadapt_reporter_scratch_evaluated` | Exact recovery of that completed fit | No retraining; validation-selected epoch 5 retained |
| `research/runs/phytoadapt_reporter_pretrained_v2` | Ten-epoch pretrained reporter adaptation | Validation-selected epoch 6; no test-driven selection |
| `research/runs/phytoadapt_reporter_comparison_v1` | Merge of paired evaluations | Same data, architecture, training protocol and four shared baselines; no fitting |

The pretraining checkpoint SHA256 is `2ab60ac9fe7228b7277362b6cf125439097fa986faddf31aec23421a8487666c`. Models, optimizer state and detailed run files remain on project storage and are excluded from source control. `encode.py` successfully emits finite representations for five real example genes; it does not expose untrained classification heads.

## Partitions And Data

The completed pretraining uses `research/data/phytoadapt_quality/records.jsonl`, SHA256 `6553456729524a77604acfd97d560359800eb07329d2fa74c19ea4811c54991c`. MMseqs2 subsequently found 8,680 protein-similarity clusters crossing its development split. Do not claim family-independent validation from those runs.

`research/data/phytoadapt_similarity_partition/records.jsonl`, SHA256 `f7b4d29cd0a3f9c35a20f21680547d8bd9dc147e7643662350451e5cf47aa101`, is the new connected partition: 159,012 training and 25,031 validation records. It has not been trained. Old weights have seen parts of its new validation set; only a new random initialization can support a new holdout result. DNA-only records still have incomplete protein-family coverage. Operational similarity clusters are not established orthologues.

The reporter cohort contains 4,787 edits with matched within-assay deltas, not cross-assay reference subtraction. The separate positional-saturation cohort contains 11,632 complete edits and remains unevaluated. Its train/validation/test strata refer to the original GATC source-gene partition; only one gene is in the test stratum. Do not call this an independent external/species benchmark or an entirely unseen primitive edit class.

Rice whole-sample response targets are diagnostic-only. Exact reference mapping and count integrity passed, but final author cell retention/annotations are not recovered. The RDS download was truncated; the invalid file and incomplete byte ranges remain quarantined. The updated downloader checks full-response length and gzip integrity even for `.rds` names. `extract_rice_metadata.R` is prepared but has not successfully extracted the real object. Never train on the failed object or bypass the admission hold.

The complete sorghum field archive passed publisher MD5 verification. Raw count columns use library identifiers, whereas the first metadata audit attempted the distinct barcode key. Read the latest field sample-mapping report before defining any contrast. BTx642 and RTx430 use different gene-reference versions; do not map both onto BTx623 by name truncation.

The functional dossier contains 29 experiment-level records from two primary papers. They are not 29 unique genes and are not automatically admitted labels. Preserve transgene donor versus host identity, intervention constructs, stress doses/duration, endpoint units and conflicting source annotations.

## Next Scientific Gates

1. Recover exact final rice author annotations and the correct genotype-specific field reference mappings. Build biological-sample contrasts with an explicit condition ontology; reporter backbone indicators are not a universal stress-context encoding.
2. Freeze new source/species/similarity partitions before training. Add true paired DNA/protein coverage; most current records are protein-only.
3. Compare response-supervised and sequence-only pretraining using validation-only selection and unchanged external tests. Current masked pretraining has no demonstrated reporter-transfer benefit.
4. Admit primary-verified functional and intervention records with unknown-label masks. Expression response, homology and nonsignificant findings must not silently become functional positives or global negatives.
5. Run major-structure ablations and fair published-model comparators only after the supervised task is well defined. The existing implementation exposes multiscale, interaction and condition-readback switches; implementing a switch is not completing its experiment.

Do not expand parameter count solely to occupy available memory. Preserve unrelated jobs and apply current placement permissions at launch. All downloads occur on a network-enabled login host; compute workers run offline.
