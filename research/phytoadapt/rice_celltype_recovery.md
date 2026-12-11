# Rice Cell-Type Recovery Audit

Checked: 2026-12-11. Scope: read-only primary-source discovery and lightweight local QC review.

**Decision: existing whole-sample contrasts remain diagnostic-only, not formal condition-pretraining targets.** No training, relabeling, new expression targets, or scheduled jobs were performed. Existing matrices, contrasts, splits, and reports were preserved. Only this note and `rice_celltype_recovery_registry.json` were added; the registry is an evidence record, not a training configuration.

## Recovery Status

Author cell-type annotations are **reported as deposited**, but have not been extracted or independently validated here. The best recovery source is the integrated Seurat object, not an expression-based relabeling exercise.

| Resource | Primary direct link | Verified status |
| --- | --- | --- |
| GEO study | [GSE313726](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE313726) | 11 samples; live SOFT family metadata retrieved successfully. |
| Complete metadata | [GEO family text](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE313726&targ=all&form=text&view=full) | HTTP 200, 230,239 bytes. Processing descriptions matched the existing local registry for all 11 samples. |
| Author annotated object | [GSE313726_OsLeafStressIntegrated.rds](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE313nnn/GSE313726/suppl/GSE313726_OsLeafStressIntegrated.rds) | HEAD HTTP 200; 897,951,595 bytes (about 856.4 MiB). Body NOT downloaded; object contents and checksum not verified. |
| Deposited inventory | [Supplement directory](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE313nnn/GSE313726/suppl/) and [filelist](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE313nnn/GSE313726/suppl/filelist.txt) | RDS plus RAW.tar; the archive lists 33 sample matrix/feature/barcode files. No standalone annotation table listed. RAW.tar was not downloaded. |
| Primary paper | [Robertson et al., DOI 10.1111/nph.71378](https://doi.org/10.1111/nph.71378) | Publisher full text inspected; final analysis contains 126,139 nuclei. |

[GSM9373077](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9373077) and [GSM9373078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9373078) identify moderate-drought replicates in batches 2 and 3. Their matched water samples are [GSM9373073](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9373073) and [GSM9373074](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9373074), respectively. Mild drought instead uses batches 1 and 2. These are separate biological samples, not repeated measurements of the same plant.

GEO processing metadata explicitly identifies `TissueSystem` and `CellAnnotation` as author-assigned metadata columns. It describes a Seurat v5 processed, integrated, annotated RDS, and separate COPILOT count matrices with doublets already removed. Subsequent processing removes nuclei with over 10% chloroplast reads and removes rRNA, organellar genes, and low-total-count nuclear genes. The exact RDS sample column, barcode naming convention, retained-cell set, annotation levels, and available raw RNA count layers remain unverified. [GEO sample processing](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9373075)

## Public Code And Supplements

- [Wilkins-Lab repositories](https://github.com/Wilkins-Lab): the [live public API](https://api.github.com/orgs/Wilkins-Lab/repos?per_page=100) returned only `Poplar2021` and `SegmentGRN2023`. Neither identifies this rice study. The paper points to this organization, but a study-specific pipeline or barcode export was **not located**, rather than proven nonexistent.
- [ggPlantmap, pinned README](https://github.com/leonardojo/ggPlantmap/blob/48dd0fcc2d211469b3db888d81938c350211ac2d/README.md): public visualization code includes `ggPm.Os.leaf.crosssection`. Its annotations describe anatomical image polygons, not sequenced nucleus barcodes; this is not a replacement for the Seurat metadata. The repository tree was inspected without cloning or downloading data objects.
- [Rice single-cell eFP entry point](https://bar.utoronto.ca/efp_rice/cgi-bin/efpWeb.cgi?dataSource=rice_single_cell): linked by the paper; HTTP 200 returned the Rice eFP browser HTML. Dataset-specific values and a barcode export were not validated. A visualization endpoint does not establish replicate-resolved count availability.
- [Publisher supplementary figures/Methods S1](https://nph.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1111%2Fnph.71378&file=nph71378-sup-0001-FigureS1-S20.pdf): listed as 14.7 MB, including S6 tissue proportions and S7 replicate UMAPs. Not downloaded.
- [Publisher supplementary tables](https://nph.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1111%2Fnph.71378&file=nph71378-sup-0002-TableS1-S14.xlsx): listed as 5.9 MB; Table S1 contains library QC. Direct spreadsheet retrieval was not available through the web tool; contents were not inspected. Marker/DEG tables are not barcode mappings and were not activated as labels.

GEO HTML and PMC requests sometimes returned browser challenges. Live GEO SOFT, FTP HTTPS listings, GitHub API metadata, and publisher text supplied the evidence above. Negative discovery statements apply only to the inspected public resources on this date.

## Local QC Findings

Inputs inspected: `research/reports/phytoadapt_rice_counts.json`, `research/reports/phytoadapt_rice_mapping.json`, `research/reports/phytoadapt_rice_reproducibility.json`, `research/data/phytoadapt_rice/sample_counts.npz`, existing download manifests, matrix headers, and the read-only aggregation/preparation code.

**Unreconciled analysis population:** the current matrices contain 142,567 nuclei, 16,428 more than the paper's 126,139 final nuclei (11.52% of the current population). This is consistent with an intermediate-versus-final QC difference, but the precise excluded cells and causes cannot be assigned without author retained-barcode metadata. It must not be described as confirmed doublet contamination: GEO says the deposited matrices already had doublets removed. [Paper, Results 3.3](https://doi.org/10.1111/nph.71378)

| Sample | Condition / replicate | Batch | Nuclei | Provided genes | Library counts | Median UMI/nucleus | `Pt-` count share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| GSM9373072 | Water 1 | 1 | 12,682 | 30,387 | 17,514,203 | 1,037 | 2.81% |
| GSM9373073 | Water 2 | 2 | 12,625 | 31,823 | 30,703,262 | 1,931 | 2.19% |
| GSM9373074 | Water 3 | 3 | 15,776 | 32,111 | 40,891,380 | 1,966 | 4.52% |
| GSM9373075 | Mild drought 1 | 1 | 13,889 | 30,724 | 22,149,159 | 1,236 | 1.90% |
| GSM9373076 | Mild drought 2 | 2 | 10,609 | 31,311 | 21,501,342 | 1,616 | 1.87% |
| GSM9373077 | Moderate drought 1 | 2 | 17,991 | 31,867 | 47,334,897 | 1,898 | 2.67% |
| GSM9373078 | Moderate drought 2 | 3 | 10,917 | 32,463 | 29,360,737 | 1,842 | 3.27% |
| GSM9373079 | Mild salt 1 | 2 | 11,175 | 31,160 | 33,514,833 | 1,966 | 4.15% |
| GSM9373080 | Mild salt 2 | 3 | 11,864 | 31,720 | 30,907,815 | 1,826 | 5.85% |
| GSM9373081 | Moderate salt 1 | 2 | 10,824 | 31,280 | 34,452,097 | 2,032.5 | 2.24% |
| GSM9373082 | Moderate salt 2 | 3 | 14,215 | 32,456 | 34,829,317 | 1,812 | 3.62% |

`Pt-` shares are literal feature-prefix count summaries, not new gene or cell labels, and not a complete organelle annotation. They do not identify which nuclei exceed the author's per-cell chloroplast threshold. Existing CPM denominators include all provided features; the author downstream feature/cell filtering is different. No normalization or cell filtering was changed here.

Moderate-drought samples differ substantially in nucleus number, but median UMI depths are similar. Water batch 1 is shallower than batches 2/3. These are QC observations, not proof that depth or batch causes the poor response correlation; library-size normalization already removes a simple total-depth scale factor.

**No obvious local truncation detected:**

- All 33 local compressed file sizes match the live GEO filelist. All 33 recorded input hashes match successful validated-download records.
- All 11 currently read matrix headers agree with audited feature, barcode, and stored-entry dimensions. The earlier completed audit reads to EOF and checks the declared entry count and nonnegative integer values; this task did not rescan all matrix bodies.
- NPZ counts are nonnegative `int64`; the maximum gene/sample sum is 1,343,677. Every sample's count sum and provided-feature count matches the audit. All samples have zero zero-count nuclei in that audit.
- The NPZ contains 34,893 union features, not only 5,000 variable genes. The count aggregator has no row cap/downsampling branch. Missing provided features remain masked rather than silently measured as zeros. These checks cannot certify completeness upstream of the deposited files.

**Composition is not established as the cause:** the authors report broadly conserved tissue-system proportions across treatments and replicates. That does not establish matched fine cell states or RNA contributions in our larger, differently filtered population. Without author labels, current sample-by-cell-type proportions cannot be calculated defensibly. [Paper, Results 3.3 and S6/S7 references](https://doi.org/10.1111/nph.71378)

## Why Replicate Rho Is Not A Ceiling

The existing all-gene Spearman values (0.296, 0.049, 0.218, 0.209) measure cross-gene rank agreement between two **whole-sample response contrasts**. They are not a calibrated bound on achievable measurement accuracy, model performance, or cell-type-specific response reliability.

1. A contrast is a difference of two noisy measurements. Both treatment and water controls contribute uncertainty. Biological plants, batches, developmental states, and sample composition can change the underlying quantity; these are not repeated technical measurements of one fixed latent vector.
2. Weak or near-zero effects can swap ranks and signs with small perturbations. Spearman depends on the gene set, missingness, expression regime, ties, and effect-size range. It does not isolate measurement-error variance. Post hoc selection of concordant genes would inflate the diagnostic rather than solve it.
3. Whole-sample CPM is an RNA-weighted mixture. Cell abundance, per-cell RNA content, and within-cell expression can all change it. Opposing responses in different cell types can cancel. Recovering author annotations would change the estimand, not simply increase the same measurement's precision; smaller cell-type pseudobulks could also be noisier.
4. Even in the deliberately idealized model `d1 = theta + e1`, `d2 = theta + e2`, with independent equal-variance errors independent of `theta`, Pearson replicate correlation is `r = Var(theta)/(Var(theta) + Var(e))`. Correlation of the latent signal with one observation is `sqrt(r)`, and with the two-replicate mean is `sqrt(2*r/(1+r))`. Thus even this idealized replicate correlation is not itself the oracle-versus-target correlation. These identities do **not** justify substituting the observed Spearman values or applying a reliability correction here.
5. Two biological contrasts per condition do not identify technical error separately from biological heterogeneity. Thousands of genes are not thousands of biological replicates. There is no gene-bootstrap biological CI, estimated irreducible noise floor, or external-performance claim. Near-zero R2 from a condition-constant baseline is also not a ceiling for a gene-dependent predictor.

Low concordance is sufficient reason to withhold these current formal targets; it is not proof that rice stress biology is intrinsically unlearnable or that a future author-QC cell-type analysis will succeed.

## Bounded Recovery Requirements

No steps below were executed; they require separate authorization for object retrieval/processing.

1. Prefer a small author export from the deposited RDS: original sample/GSM, original barcode, Seurat cell name, retained-cell/QC membership, `TissueSystem`, and `CellAnnotation`. Ask for the explicit sample/barcode renaming manifest and raw-RNA assay/layer provenance. If unavailable, the deposited RDS is the recovery candidate; its advertised size is known, but loaded memory requirements are not.
2. Validate exact `(sample, original barcode)` joins against the existing barcode lists, uniqueness, excluded/unmatched counts, and author labels. Inspected raw barcode examples are bare 16-base sequences without sample identity. Do not merge samples on barcode alone or invent prefix/suffix stripping rules; any name transformation must have explicit author provenance.
3. Reconcile the 142,567 input and 126,139 final populations by sample, then assess retained-cell counts, depths, and cell-type/state proportions. Do not recreate author labels from marker/DEG lists or project expression-based annotations onto missing cells.
4. Any later cell-type pseudobulk must retain biological-sample boundaries and use raw RNA counts, not integrated/scaled expression. Preserve frozen gene splits, exact reference matching, missing-feature masks, and external/test/quarantine exclusions. Sparse or absent sample-cell-type groups stay unavailable, not zero-filled.
5. Any new diagnostic would still have only two treated biological replicates per condition, within this study. Reassess concordance under a prespecified design before considering admission. Author cell annotations do not establish family completeness, external generalization, or functional gene labels.

The compact registry records URLs, access status, metadata hashes, the unverified RDS fields, and local artifact fingerprints. No large object, archive, supplementary PDF, or spreadsheet was downloaded or persisted.
