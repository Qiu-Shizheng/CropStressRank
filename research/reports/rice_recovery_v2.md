# GSE313726: rice leaf stress nucleus recovery

2026-12-12 | Membership and annotations recovered; training remains on hold.

**Which nuclei are in the author object?** All 126,139 author rows have a
unique match among 142,567 deposited matrix columns across 11 libraries.
This agrees with the final population reported in [the study, section
3.3](https://doi.org/10.1111/nph.71378). These are developing rice leaf
**single nuclei**, not whole cells. There are no unmatched author rows,
duplicate sample-barcode keys or missing tissue or cell labels. The 16,428
matrix-only nuclei remain unlabelled.

**What supports the linkage?** The [GEO family record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE313726&targ=all&form=text&view=full)
was rechecked against the earlier response hash. Each GEO filename maps to
one author `Identity` by changing only terminal `.RepN` to `.RN`; the
condition must also agree. Each author name contains one library-specific
integer, an underscore, and the exact 16-base barcode. The integer is
checked against Identity, not assigned from accession order. This is an
observed convention validated against the deposit, not a separate author
renaming manifest. A barcode alone would be unsafe: 2,515 sequences occur
in multiple libraries, affecting 4,516 retained rows.

All 33 matrix, feature and barcode file hashes matched the prior audit.
For every joined nucleus, raw column sums and detected features matched
`nCount_RNA` and `nFeature_RNA` exactly. The percentage of counts from
feature IDs starting with `Pt-` matched `percent.pt` to within 1e-7
percentage points. This verifies the links without comparing gene-level
expression to the RDS. The RNA assay lists `counts` and `data` layers;
their values were not extracted or certified.

**What differs after selection?** The [sample processing record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9373075)
describes doublet removal before matrix deposition and a subsequent
chloroplast filter. Of the 16,428 matrix-only nuclei, 2,546 have more
than 10% `Pt-` counts; none retained do. The other 13,882 are at or below
10%. The prefix measure alone cannot reconstruct selection, and no
exclusion reasons are assigned. Retention ranges from 83.42% in mild
salinity replicate 2 to 91.76% in mild drought replicate 2.

## Author populations

The [population table](rice_recovery_v2_populations.tsv) gives exact counts
by GSM. The [audit](rice_recovery_v2.json) gives sample names, prefixes,
denominators, retained median UMIs and integrity hashes. Each level sums
separately to 126,139; do not add the two levels.

| TissueSystem | Nuclei |
|---|---:|
| Mesophyll | 48,567 |
| Epidermis | 34,823 |
| Vasculature | 27,187 |
| Meristem | 15,562 |

All 14 fine annotations occur in every sample. The largest is
`Mesophyll.Precursor` (23,721). The smallest, `Mestome.Sheath`, has 494
nuclei across the study but only 24 to 77 per sample. Even within mild
salinity, vasculature accounts for 1,227/9,932 and 2,180/9,897 retained
nuclei in the two libraries. Pooled counts obscure this variation.
This is descriptive, not a treatment effect or an explanation for prior
whole-sample correlations. Any later pseudobulk must preserve biological
replicates (three controls and two per stress/severity). No response
targets, functional labels or training decisions were changed.

## Verification

The [author RDS](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE313nnn/GSE313726/suppl/GSE313726_OsLeafStressIntegrated.rds)
was recovered on ln02. A direct probe timed out; a credential-free proxy
returned exact ranges. Eight original 16 MiB ranges were read unchanged.
The remaining 183 ranges (up to 4 MiB each) required HTTP 206, exact
Content-Range including total, declared length and received length. No
short legacy files or failed transfers entered the assembly.

On q04, assembly verified 897,951,595 bytes, gzip EOF, CRC32 `16c7e3af`
and 4,206,207,461 decompressed bytes before the unchanged
`extract_rice_metadata.R` ran with R 4.3.3 and SeuratObject 5.2.0.
SHA-256 `753a6569e46d4a6d52a0dc0fa9356c234b0325f1f0a19184e97b73456152d724`
is a local fingerprint, not a publisher checksum. The independent column
scan and final join also ran on q04. Only aggregates are reported.
