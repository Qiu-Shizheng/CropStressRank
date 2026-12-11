# Reporter transfer figures

## Scope and uncertainty
Same-study reporter-label-held-out source genes, not family/homology-held-out. Source genes may have appeared in unlabeled pretraining. This is not an independent external/species test or a stress/whole-plant tolerance assay.
The test set contains 716 variants from 143 source genes.
The source assay is described in [Voichek et al.](https://doi.org/10.1038/s41588-024-01907-3).
Held-out status follows the supplied run audit; this analysis does not re-audit
training records or infer cohort membership from the published full-cohort size.

Metrics first average variants within each source gene, then average genes equally.
Direction accuracy is exact sign agreement, including zero: a zero prediction is
correct only for a zero observed delta. Error bars are pointwise 95% percentile
gene-cluster bootstrap intervals (2,000 draws, NumPy default_rng seed 42); each draw
samples the original number of genes with replacement and retains all their variants.
The same gene draws are used for all models and targets. Variants are not independent
replicates. Intervals condition on fitted models and do not measure experimental
replicate uncertainty, training-seed variability or dependence among homologous genes.
Only published aggregate activities are available here; no replicate SEs are inferred.
There are no hypothesis tests, p-values or multiple-comparison adjustments.

## Benchmark (benchmark.pdf / benchmark.svg / benchmark.png)
Panels a/b: 35S/pTRP1 MSE; c/d: MAE; e/f: direction accuracy. Points are
source-gene-balanced estimates, with the gene-bootstrap intervals above.
All exported models are shown: Pretrained, From scratch, 4-mer Ridge, GATC motif Ridge, Training mean, Zero change.
Panels g/h: paired MSE differences, pretrained minus each of 4-mer Ridge, GATC motif Ridge, From scratch;
negative values favor pretrained. Differences are computed inside each shared draw,
not by subtracting marginal CI endpoints. MSE and its differences have squared log2
activity units; MAE has log2 activity units. Source: benchmark_source.csv,
paired_mse_source.csv and gene_metrics_source.csv.
GATC motif Ridge uses exact overlapping YVGATCBR matches: reference count, edited-minus-reference count, and edited-minus-reference sequence length; these motif counts differ from the preparation report's nonoverlapping descriptive counts.

## Adaptation curves (training_curves.pdf / training_curves.svg / training_curves.png)
Panel a: gene-balanced training Huber loss; b: gene-balanced validation MSE.
Both average the two targets, but are different objectives and not a same-metric
train/validation gap. Training loss is the logged online, within-epoch objective,
not an end-of-epoch re-evaluation. Open circles mark validation-selected checkpoints.
All recorded epochs are shown without smoothing, interpolation or padding shorter runs.
These are single-run trajectories (training seed 42), not seed-averaged
curves or confidence bands. Source: training_source.csv.

## Held-out predictions (heldout_predictions.pdf / heldout_predictions.svg / heldout_predictions.png)
Panels are grouped by 35S and pTRP1, with every exported model shown in the
same fixed model order as the benchmark. Each panel names its target and model.
Each point is one variant, not a gene mean or independent replicate. All variants are
shown without jitter or trimming; point density is not gene-balanced. Dashed lines
indicate identity, not fitted regressions. All models share axis limits within
each target, and both axes use log2 activity differences (edited minus reference).
Source: predictions_source.csv. Scatter marks are rasterized at 300 dpi in vector
exports; axis text remains editable. These plots alone do not establish superiority.
