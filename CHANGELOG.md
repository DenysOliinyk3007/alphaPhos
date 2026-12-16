# Changelog

All notable changes to alphaPhos are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

While in `0.x`, breaking API changes may appear in any MINOR bump (`0.1 → 0.2`).
`1.0.0` will mark the first stable public API.

## [0.26.0] - 2026-12-16

The collapse lets you choose between the raw and the normalised quantity
columns of the search engine.

### Upgrade notes -- changes that alter results

- **DIA-NN: the default quantity is now the normalised column.**  With
  `quantification_level=None` (MS1 on DIA-NN), `collapse_sites` uses
  `Ms1.Normalised`; up to 0.25.5 it used the raw `Ms1.Translated` (DIA-NN
  1.x) or `Ms1.Area` (DIA-NN 2.x).  `quantification_level="MS2"` now gives
  `Precursor.Normalised`, not `Precursor.Quantity`.  To keep the old values,
  pass `advanced={"quantification_normalization": "raw"}`.  On the nanoPhos
  DIA-NN 2.x reports the per-run median of log2(normalised / raw) is -0.24 to
  0.19.  `quantification_level="auto"` still gives `Precursor.Quantity`.
- Spectronaut: no change.  The default was and stays `FG.MS2Quantity`, the
  normalised column.

### Added

- `quantification_normalization` in `collapse_sites` and
  `collapse_precursors` (`advanced=`): `None` (default), `"raw"` or
  `"normalized"`.
  - `None` uses the normalised column (`FG.MS2Quantity` / `FG.MS1Quantity`,
    `Precursor.Normalised`, `Ms1.Normalised`).  When the report also has the
    raw column and the two differ, one `UserWarning` per call names the column
    used and the setting that changes it.
  - `"raw"` uses `FG.MS2RawQuantity` / `FG.MS1RawQuantity`,
    `Precursor.Quantity`, `Ms1.Area` (`Ms1.Translated` in DIA-NN 1.x
    reports).  This gives the same matrix as the old workaround of dropping
    `FG.MS2Quantity` before the collapse.
  - `"raw"` and `"normalized"` use only columns of that kind, also along the
    `MS2 -> MS1 -> auto` fallback chain, and raise when the report has none.
    The Spectronaut `"auto"` columns and the `EG.*` quantity columns have
    unknown kind: `"raw"` or `"normalized"` never selects them.
- The collapse compares the raw and the normalised column of the level used
  (rows with both values above 1.0) and records it in
  `uns["alphaphos"]["stats"]`: `quantification_normalization_requested`,
  `quantification_column_kind`, `raw_normalized_columns`,
  `raw_normalized_differ`, `normalization_factor_min` / `_max` (per-run
  median factor), `normalization_within_run_iqr_log2_max` (spread within a
  run, from retention-time-dependent normalisation) and
  `normalization_floored_fraction` (normalised values set to 1.0).  The
  setting is also in `pipeline_params`.
- `read_diann` keeps `Ms1.Normalised`.
- `collapse_precursors` records `quantification_level_requested` in `stats`,
  as `collapse_sites` does.
- `alphaphos.io.schemas`: `QUANT_COLUMN_KIND`, `QUANT_NORMALIZATIONS`,
  `quant_column_kind`, `raw_normalized_pair`; `resolve_quant_column` takes
  `normalization=`.

## [0.25.5] - 2026-12-08

The Kinase Library wrappers follow the authors' substrate rule, and the
docs say how far their p-values can be trusted.

### Upgrade notes -- changes that alter results

- **`kinase_mea`, `kinase_enrichment_from_diffexp` and
  `kinase_enrichment_binary` assign sites to kinases by the published rule**:
  the top 15 Ser/Thr kinases (Johnson et al. 2023, Methods) and the top 8
  tyrosine kinases (the kinase-library MEA notebook) by percentile rank.
  `kl_method` defaults to `"percentile_rank"` and `kl_thresh` to `None`,
  which resolves per kinase pool (`PUBLISHED_RANK_THRESHOLDS`).  Up to 0.25.4
  the default was `kl_method="percentile", kl_thresh=90` for both pools; pass
  these to keep the old sets.  A `kl_thresh` without `kl_method` now means a
  rank (top-N), not a percentile.
- `kl_thresh` also takes a dict `{"ser_thr": ..., "tyrosine": ...}`;
  `kl_method` accepts `"score_rank"` and `"percentile_rank"`.
- The hit list of `kinase_enrichment_from_diffexp` is unchanged
  (`fdr < 0.05`, `|log2fc| >= 0.585`).

### Validated

- `kinase_mea` on 70 null comparisons (every 4 vs 4 split of the 8 dishes of
  one condition, EGF-stimulated HeLa, 5,500 sites; 311 Ser/Thr kinases):
  6.3 % of kinases at p < 0.05, a kinase at FDR 5 % in 14 % of the
  comparisons, at most 3 in one.  The percentile >= 90 rule gave 7.3 % and
  16 % but up to 92 kinases in one comparison; ranking by `t_stat` gave
  12.6 % and 29 %.  On the real EGF vs ctrl comparison the default calls 72
  kinases at FDR 5 % (192 with the old rule), led by RSK3, p90RSK, p70S6K,
  RSK2 and SGK3.

### Added

- `docs/benchmark/calibration_benchmark.py mea-null`: `kinase_mea` on null
  comparisons of your own data (local files only).

### Changed

- `docs/modules/kinase.md`: the substrate rule with its sources, the null
  calibration table, family-level reading of the results, `rank_col="log2fc"`
  rather than `"t_stat"` for MEA; the tyrosine kinome reference is
  Yaron-Barir et al. 2024 (it was misattributed).

## [0.25.4] - 2026-12-08

The kinase test is decoupler's ULM / MLM again, and only that: the
relabelled null is removed.

### Upgrade notes -- changes that alter results or break existing code

- **`kinase_activity` takes a result table only**, as before 0.25.3:
  `kinase_activity(ap.diff_exp(adata, ...))`.  An `AnnData` raises a
  `TypeError` that points to `ap.diff_exp`.  The arguments of the sample
  route are gone: `null`, `condition_column`, `contrast`, `covariates`,
  `block_column`, `block_model`, `unit_column`, `layer`, `advanced`,
  `missing`, `min_obs_per_group`, `n_permutations`, `moderate`, `seed`.  The
  first argument is called `diff_exp_result` again.
- **`kinase_activity_calibrated` and the relabelled null
  (`null="relabel"`) are removed**, together with
  `alphaphos.enrichment.ksea.calibrated` and the columns `null_sd`,
  `null_sd_moderated`, `score_calibrated`, `df`, `p_value_naive`,
  `fdr_naive` and `n_null`.  A new null distribution is a method of its own
  that would need its own publication; alphaPhos keeps the published,
  widely used test and documents how far its p-values can be trusted.
- The provenance no longer has a `null` key.
- Unchanged from 0.25.3: the scores are computed by alphaPhos and match
  decoupler 2.3.1; `stat_col` defaults to `"t_stat"`; results are sorted by
  `p_value`; decoupler is not a dependency.

### Changed

- `docs/benchmark/calibration_benchmark.py`: `kinase-sim` and
  `null-splits --network` measure the plain kinase test only (no
  `--n-permutations`).  A 3 vs 3 design was added to the documented
  simulation: 31 % of kinases at p < 0.05, a hit at FDR 5 % in every null
  experiment.
- `docs/modules/enrichment/ksea.md` describes the one test, how far its
  p-values can be trusted, and a methods sentence to cite it.
- `alphaphos.stats.linear_model_observed.residuals_observed`, added for the
  relabelled null, stays as a general helper.

## [0.25.3] - 2026-12-08

One function for kinase activity, on alphaPhos's own scoring engine.
decoupler is no longer a dependency.

### Upgrade notes -- changes that alter results or break existing code

- **`kinase_activity` takes the samples or a result table, and `null=`
  chooses the reference of the score.**  `kinase_activity(adata,
  condition_column=..., contrast=(treatment, control))` runs the differential
  test and measures the null spread of every kinase score on relabelled
  residuals (`null="relabel"`, the default for an `AnnData`).
  `kinase_activity(table)` reads the score against the independent-sites t
  reference (`null="independent"`, the only choice for a table, as before).
  `null="independent"` on the samples gives exactly the table result.
- **`kinase_activity_calibrated` is deprecated** and removed in 0.27.  It
  warns (`DeprecationWarning`) and calls `kinase_activity(adata,
  null="relabel", contrast=comparison, method="ulm", ...)`; results are
  unchanged.
- **`stat_col` defaults to `"t_stat"` for a result table too** (it was
  `"log2fc"`).  The t-statistic weighs a site by its precision; the benchmark
  in `docs/modules/enrichment/ksea.md` was run on it.  Pass
  `stat_col="log2fc"` to keep the old scores, and for a table without a
  `t_stat` column (e.g. PCA loadings).
- **Table results are sorted by `p_value`** (then `kinase`), as the relabelled
  results already were; they were sorted by `fdr`.
- **Provenance**: `method`, `null`, `engine="alphaphos"` and `stat_col` are
  recorded; `decoupler_version` and `seed` are gone from the table route.
- **`fdr_method="bh"`** still works with a `DeprecationWarning` (BH is the only
  method) and goes away in 0.27; any other value raises, as before.
- **`[enrichment]` no longer installs `decoupler`.**  The extra keeps `gseapy`
  and `omnipath`; `kinase_activity` itself needs neither (only the first
  OmniPath fetch needs `omnipath`).

### Added

- **MLM with the relabelled null** (`kinase_activity(adata, method="mlm")`).
  Kinases with identical substrate sets on the tested sites of the real
  contrast are fitted as one and listed in
  `provenance["identical_substrate_sets"]`; the relabelings use the same
  groups.
- `alphaphos.enrichment.ksea._scores`: ULM / MLM scores for a matrix of
  contrasts (the real one and every relabelling at once), membership matrix,
  multiplicity-variant collapse.

### Validated

- Scores against `decoupler` 2.3.1 (`dc.mt.ulm`, `dc.mt.mlm`): on the EGF HeLa
  series with the OmniPath network (255 kinases, `log2fc` and `t_stat`) and on
  synthetic networks with overlapping, signed and fractional weights, the scores
  agree to a relative 1e-12; MLM p-values to 2e-14 (decoupler floors them at
  2.2e-16); ULM Benjamini-Hochberg values to 6e-8 (decoupler returns only
  adjusted p-values for ULM).  The kinases scored are the same.
  `TestMatchesDecoupler` in `tests/unit/test_enrichment_ksea.py` repeats this
  where decoupler is installed.  decoupler's source was not used: the models
  were written from their published definition.
- ULM against `scipy.stats.linregress` (1e-10) and MLM against a direct
  least-squares fit (1e-9).

### Fixed

- `kinase_activity` fails no more on numpy 2.4+: the numba dependency came
  with decoupler.
- A test that checks the input `AnnData` is left untouched now passes on
  anndata 0.13, which lists `X` as `layers[None]`.

## [0.25.2] - 2026-12-07

One function for the differential test, on alphaPhos's own engine only.
This release changes the API and some results: read the upgrade notes.

### Upgrade notes -- changes that alter results or break existing code

- **`ap.diff_exp` replaces `diff_exp_limma` and `diff_exp_limma_contrasts`.**
  `contrasts=("EGF", "ctrl")` returns one table; a list of pairs or a dict
  `{name: (treatment, control)}` returns `{name: table}`.  By default
  (`joint=True`) all samples and all levels enter one model, so with more than
  two levels a two-group contrast now uses the residual variance of every
  level: same `log2fc`, more residual df, different t / p.  `joint=False` fits
  each contrast on its own two groups, as `diff_exp_limma` did.
- **The old names are deprecated** and removed in 0.27.  They warn
  (`DeprecationWarning`) and call `diff_exp`: `diff_exp_limma(comparison=...)`
  is `diff_exp(contrasts=..., joint=False)`, so it gives the same statistics as
  before; `diff_exp_limma_contrasts` always returns a dict.
- **`diff_exp_limma_observed_only` is removed.**  Without imputation it was
  `on_off_detection` + the two-group test on the measured values; use
  `ap.on_off_detection(...)` and `ap.diff_exp(..., min_obs_per_group=3)` (sites
  the test cannot use come back with `NaN` statistics).  The imputing variant is
  gone; its steps can still be run one by one.
- **`se` of a two-group test on a complete matrix is now the standard error.**
  Up to 0.25.1 that column held inmoose's `lfcSE`, which is limma's unscaled
  standard deviation `sqrt(1/n_treatment + 1/n_control)` -- one constant for
  every site.  It is now `log2fc / t_stat`, as on every other path.  Nothing in
  alphaPhos read the old value.
- **Tables gain columns**: every complete-matrix table has `log2fc, se, t_stat,
  p_value, fdr, B, ave_expr, df_moderated, prior_variance`.  `B` is new on
  multi-contrast tables; `df_moderated` / `prior_variance` are new on
  two-group tables.
- **An infinite prior df no longer fails.**  When the residual variances vary
  no more than sampling explains (the EGF HeLa two-group design does), inmoose's
  `eBayes` raised and so did `diff_exp_limma`; the test now runs, every site on
  the prior variance.  As in limma, the moderated df is capped at the pooled
  residual df, here and wherever the prior df is huge: p-values come from a t
  on that df instead of the normal (with 12,000 sites x 4 df: 0.01 % larger at
  t = 2, 2 % larger at t = 8).
- **`advanced={"winsor_tail_p": ...}`** is ignored with a `DeprecationWarning`
  (it only reached inmoose's robust prior, which never ran).
  `DEFAULT_STATS_SETTINGS` is `{"trend": True, "robust": False}`.
- **`ap.stats` exports less**: `ObservedContrastFit`, `consensus_correlation`,
  `fit_contrasts_observed`, `moderated_t_test_observed` and
  `moderated_f_test_observed` are imported from
  `alphaphos.stats.linear_model_observed`.
- **`diff_exp_protein_adjusted`** accepts one `(treatment, control)` tuple and
  then returns one table, like `diff_exp`.

### Changed

- **No inmoose in the differential tests.**  The two-group test on a complete
  matrix ran on inmoose's limma port; every path now runs on the clean-room
  stack (`alphaphos.stats.linear_model`, `linear_model_observed`), and the
  design is built by `design_matrix` instead of patsy.  The `[stats]` extra
  (inmoose, patsy) is needed for `batch_correct_combat` only.
- **`B` (log-odds of a change) on the clean-room stack**, written from Smyth
  2004 (eq. 9 and the estimator of the prior variance of the contrasts in
  section 6): `alphaphos.stats.linear_model.log_odds_de` and
  `estimate_coefficient_prior_variance`.  Complete matrices only, as before.
- `methods_text` no longer cites InMoose for new tables (older tables that
  record `engine="inmoose"` still get the sentence).
- `ap.recommend_pipeline` snippets use `diff_exp` and `on_off_detection`.
- The plotting helpers reject a dict of tables with a message naming the keys.

### Fixed -- variance prior on degenerate data (found by the edge-case comparison)

- **Rounding-level variances are recognised per feature.**  A constant feature
  leaves a residual variance of ~1e-30, not 0.  Up to now `fit_f_dist` set every
  variance below `1e-20 x` the largest one to 0, so a few huge variances (a span
  over 20 orders of magnitude) turned ordinary variances into zeros and shrank
  the prior.  The model fits now set a residual sum of squares to 0 when it is
  at most `(100 eps)^2` of the feature's own sum of squares
  (`alphaphos.stats.moderated.zero_rounding_residuals`); `fit_f_dist` takes the
  values as given, like limma.  On ordinary data nothing changes.
- **The intensity trend of the prior is numerically stable.**  The spline basis
  of limma-trend (truncated-power form) was ill-conditioned when the average
  intensity had a few extreme values, and least squares lost one direction of
  the spline.  The covariate is now mapped onto [0, 1] by the boundary knots
  and the columns scaled to unit norm, which spans the same space.  The prior
  no longer depends on the units of the covariate; on ordinary data the change
  is at the 1e-15 level.

### Validation

- `docs/benchmark/inmoose_parity_egf.py` (new): the EGF HeLa series, sites
  measured in all samples and the whole imputed matrix; two groups, two groups
  + batch, a 4-level factor with two contrasts on one fit; trended and constant
  prior.  Against inmoose's `lmFit -> contrasts_fit -> eBayes -> topTable`, the
  largest relative difference over 12 fits was 0 for `log2fc` / `ave_expr`,
  2e-13 for `se` / `t_stat`, 9e-13 for `p_value`, 5e-13 for `fdr`, 6e-10 for
  `B`, with identical FDR < 5 % hit lists.  On the 4 two-group fits inmoose's
  `eBayes` fails (infinite prior df); the prior agrees with its `squeezeVar` to
  6e-15.
- Edge cases on synthetic data, both priors (36 cases, 72 fits): n = 2 per
  group, a singleton group, 2 vs 12, 1 to 10 features, 10 % / 60 % constant
  features, zero within-group variance, a null, an infinite prior df, prior df
  1 and 0.3, t ~ 1e3, data x 1e-6, a flat or bimodal intensity, 400 duplicated
  features, 50,000 features, 4 groups with 3 contrasts, covariates (batch,
  continuous, confounded, df = 3), and missing values.  Wherever inmoose runs
  and the data are complete, the largest relative difference is 3e-9 for
  p-values and 4e-8 for `B`, with identical hit lists.  Differences by design:
  rounding-level variances of constant features (a majority of them sets
  limma's prior scale to rounding noise), and with missing values the
  likelihood prior when residual df differ (with the moment prior forced, the
  missing-value path agrees with inmoose to 2e-11).  inmoose fails on 2-5
  features, an infinite prior df, a group with no value for a site, and NaN
  intensities with the trend; its `topTable` misorders rows that hold NaN.
- `tests/unit/test_stats_moderated.py` compares `diff_exp` with inmoose called
  directly (t, p, FDR, `B`, `se`) on 2- and 3-group designs, both priors; it is
  skipped when inmoose is not installed.  The other differential-test tests no
  longer need inmoose.

## [0.25.1] - 2026-12-07

Mostly fixes: tests that no longer need imputation, set-test p-values that
were too optimistic, documentation that did not match the code.  The evidence
is in `docs/design/assessment_2026-12.md`; the numbers are reproduced by
`docs/benchmark/calibration_benchmark.py`.

### Upgrade notes -- changes that alter results of existing code

- **A matrix with `NaN` is tested instead of refused.**  `diff_exp_limma`,
  `diff_exp_limma_contrasts` and `diff_exp_anova` default to
  `missing="observed"` with `min_obs_per_group=2`; sites with fewer values in a
  group get `NaN` statistics (not tested).  `missing="raise"` restores the old
  refusal.  A complete matrix gives the same numbers as before.
- **`diff_exp_anova(partial=True)`** is the default: a site not measured in
  every group is tested on the groups where it was.  `partial=False` tests
  complete sites only.
- **`diff_exp_limma_observed_only(imputer=None)`** is the default: the sites
  are tested on their observed values.  Pass `imputer="hybrid"` to reproduce
  results of 0.25.0 and earlier.
- **`kinase_activity(method="mlm")["fdr"]`** is now Benjamini-Hochberg
  adjusted (it was the unadjusted p-value); a nominal `p_value` column is added
  for both methods.
- **Untested sites leave the enrichment universes**: `gsea` drops `NaN`
  statistics instead of raising, and `pathway_enrichment` builds the
  phosphoproteome background from the tested rows.  P-values change for tables
  that contain untested rows.
- **`on_off_detection` counts measured values only**: on an object imputed in
  place it no longer calls every site `both`.
- `ap.viz.volcano_categories` labels rows without an FDR `not_tested`, not
  `ns`.
- The imputers add `layers["is_imputed"]` and `uns["alphaphos"]["imputation"]`.
- `±inf` and sparse matrices are refused by the differential tests; a block
  confounded with the condition and a level compared with itself raise.
- `ap.dimred.get_*_dataframe` return copies, not views of `obsm` / `varm`.

### Added

- **`ap.proteome.well_id(name)`**: the 96-well position (`A1` .. `H12`) a run
  name ends with, or `None` -- the definition `phospho_over_proteome` pairs on,
  now public and reused by it.
- **`ap.proteome.match_runs_by_well(phospho_runs, proteome_runs)`**:
  `{proteome_run: phospho_run}` for wells found exactly once on each side.
  Lenient where `phospho_over_proteome`'s pairing is strict: runs without a
  well ID and ambiguous wells are left out instead of raising, so a caller can
  match what it can.
- First tests for the well-ID pairing (`tests/unit/test_proteome_pairing.py`).
  `phospho_over_proteome` itself still has no tests.

### Fixed -- raw-report QC metrics failed on reader output

- **`ap.qc.compute_*` (contaminant fraction, PSM counts, run TIC, RT drift)
  defaulted to underscore column names** (`R_FileName`,
  `EG_TotalQuantity_(Settings)`, ...) from an earlier reader schema, so called
  with defaults on a `read_spectronaut` result they raised `KeyError`.  The
  defaults are now the dotted names the reader returns.  The cardio integration
  tests had read the raw parquet directly, which hid the mismatch; they now go
  through the reader.
- **RT drift still cannot run on reader output**: `read_spectronaut` does not
  keep `EG.ApexRT`.  Its cardio test maps the raw export's columns by hand.

### Fixed -- `read_spectronaut_short` failed on real Spectronaut exports

- Spectronaut writes `PG.ProteinGroups` and `[1] <run>.raw.PG.Quantity`; the
  reader only accepted the underscored `[1]_<run>_raw_PG_Quantity` form of
  re-saved test fixtures, so every real short report raised `ValueError`.  Both
  spellings are now accepted (dotted identifier columns come out underscored,
  as before).  Tested on a header copied from a real export.

### Added

- **`read_spectronaut(..., progress=callback)`** reports
  `callback(bytes_done, bytes_total)` while the file is read, ending at
  100 %.  It wraps the same single `read_csv` / `read_parquet` call in a
  byte-counting file object, so the parsed result is identical (tested on TSV
  and parquet).  For parquet the total is the compressed size of the columns
  actually read.
- **`ap.viz.contaminant_fraction`**: bar per run of the % of precursor
  intensity from contaminants, from `compute_contaminant_fraction_per_sample`.
  The dashed line is the flag threshold from the table's provenance; when no
  run reaches it, the line is left out and a note says all runs are below it.
- **`read_spectronaut` keeps `R.Condition`** when the report has it (as a
  category), for prefilling a condition table.  Collapse ignores it.
- **`ap.proteome.read_diann_pg_matrix`**: DIA-NN `report.pg_matrix.tsv` →
  the same protein-level AnnData as `read_spectronaut_short`.  Run names are
  the raw-file names without path or extension, matching `ap.read_diann`.
- **`ap.proteome.detect_report_format(path)`**: engine (Spectronaut / DIA-NN)
  and layout (short / long) from the header alone.
- **Protein-level contaminants**: `ap.proteome.contaminant_fraction(adata)`
  (same columns as the precursor metric, so `ap.viz.contaminant_fraction`
  plots it) and `ap.proteome.drop_contaminant_proteins(adata)`.
- **`ap.io.contaminants.contaminant_mask`**: the one definition of a
  contaminant protein group, now shared by `filter_contaminants` and the
  protein-level functions (each distinct group is evaluated once).

### Changed -- differential tests work on the measured values (behaviour change)

- **`diff_exp_limma`, `diff_exp_limma_contrasts` and `diff_exp_anova` no longer
  need a complete matrix.**  New `missing="observed"` (default): every site is
  fitted on the samples in which it was measured, with its own residual degrees
  of freedom and standard error, and the variance prior is estimated from
  variances with unequal df.  A site is tested for a contrast when both groups
  have at least `min_obs_per_group` (default 2) measurements; otherwise its
  statistics are `NaN` -- not tested, which is not "not significant".  `fdr` is
  Benjamini-Hochberg over the tested sites.  `missing="raise"` restores the
  refusal of matrices with `NaN`.  A complete matrix gives the same numbers as
  before.  New columns where they apply: `df_residual`, `df_moderated`,
  `n_observed_treatment`, `n_observed_control`, `n_groups_observed`.
- Estimates, standard errors, df, moderated t and p-values agree with
  R limma 3.66.0 to 1e-8 on group, covariate and block designs with missing
  values (the within-block correlation to 1e-6).  Reference values are stored in
  `tests/data/limma_observed/` and regenerated by
  `docs/benchmark/limma_observed_reference.R`; the tests need no R.  Written
  from the published methods, compared with limma as a black box.
- Where the fit differs from limma on purpose: standard errors are exact for
  every missingness pattern; a contrast the observed samples cannot identify is
  `NaN`; the F-test uses each site's own covariance of the contrasts.
- **`diff_exp_anova(partial=True)`** (default): a site that was not measured in
  every group is tested on the groups in which it was (`df_between`,
  `n_groups_observed` say which test it got).  `partial=False` tests complete
  sites only.
- **Repeated measures: `block_model="random"`** in `diff_exp_limma_contrasts`
  and `diff_exp_anova` (with `block_column`): one consensus within-block
  correlation, generalised least squares.  It is the model for a condition that
  is a property of the block (disease of a patient with several samples), which
  the fixed block cannot fit.  `block_correlation=` fixes the correlation.  A
  block that is confounded with the condition is refused with the reason.
- Guards: `±inf` and sparse matrices are refused with a message; a level
  compared with itself raises.
- **`diff_exp_limma_observed_only` defaults to `imputer=None`.**  In
  simulation the old default (`"hybrid"`) found 14-34 % fewer true sites on
  the same sites, and with a detection limit that differs between the groups
  it gave 18.5 % of the unchanged sites at p < 0.05 at 40 vs 40.
- `ap.viz.volcano_categories` calls rows without an FDR `not_tested`, not `ns`.

### Added -- protein adjustment, diagnostics, methods paragraph

- **`ap.diff_exp_protein_adjusted` / `ap.adjust_for_protein`**: "does the site
  change beyond its protein?"  The same contrasts are fitted in a phospho and a
  proteome `AnnData`; per site the protein log2 fold change is subtracted, the
  standard errors are combined and the df follow Welch-Satterthwaite (as in
  MSstatsPTM).  No sample pairing is needed.  `regulation_class`:
  `site_specific`, `protein_driven`, `unresolved`, `not_regulated`,
  `no_protein`, `not_tested`.
- **`ap.on_off_detection` tests detection**: `detection_p_value` (Fisher's
  exact test), `detection_fdr` (over the sites detected in some but not all
  samples) and `provenance["min_attainable_detection_p"]`, the smallest p-value
  the design allows (0.1 for 3 vs 3).
- **`ap.calibration_check`**: repeats a test with the group labels moved
  between the independent units (`unit_column`); every relabeling is a
  comparison in which nothing differs, so the share of p < 0.05 shows whether
  the analysis invents hits.  **`ap.p_value_diagnostics`**: Storey's pi0 and the
  shape of the p-value histogram.
- **`ap.methods_text(result)`**: the statistical-methods paragraph written from
  the record a result table carries (model, block, missing-value rule with
  counts, prior, group sizes, version, numbered references).
- `alphaphos.stats` exports the lower level: `fit_contrasts_observed`,
  `moderated_t_test_observed`, `moderated_f_test_observed`,
  `consensus_correlation`, `ObservedContrastFit`.
- **`docs/benchmark/calibration_benchmark.py`** reproduces the calibration
  numbers of the docs: the differential tests on simulated data with missing
  values (`de-sim`), the kinase tests on simulated substrate sets
  (`kinase-sim`), and null comparisons built from a cohort of your own
  (`null-splits`; reads local files, sends nothing).

### Added -- imputation leaves a record

- **Every imputer marks what it filled.**  `impute_hybrid`,
  `impute_knn_site_based` and `impute_pimms` set `layers["is_imputed"]` and
  write `uns["alphaphos"]["imputation"]` (methods, parameters, number and share
  of imputed values).  `alphaphos.preprocess.impute.record_imputation` does the
  same for an imputer of your own.
- **The differential tests say when they tested imputed values**: the result
  carries `attrs["imputation"]` and `methods_text` states the number of imputed
  values and the method instead of "the data matrix had no missing values".  A
  layer kept from before the imputation is recognised as measured.
- **`on_off_detection` and `annotate_imputed_provenance` count measured values
  only**, so the detection table is the same before and after an in-place
  imputation (before, every site of an imputed object was called `both`).

### Added -- `ap.enrichment.kinase_activity_calibrated`

- Kinase scores with p-values that hold.  The ULM score is kept; its null
  variance is measured on the data: residuals of the model, group labels moved
  between the independent units, the differential test and the scoring
  repeated (`n_permutations`, default 100).  `score / null_sd` is read against a
  t-distribution whose df are those of the units, not of the sites.
  `provenance["score_needed_for_fdr_0.05"]` says how large a score a single
  kinase needs.  `moderate=True` borrows strength between kinases (more power
  in small studies, no guarantee; off by default).
- Why: substrates of one kinase are correlated between samples, so the plain
  test is liberal.  On 115 comparisons of a patient cohort in which nothing
  differs it called 17 % of the kinases at p < 0.05 and at least one kinase at
  FDR 5 % in 74 % of the comparisons; the calibrated test 4 % and one
  comparison.  Simulation numbers per design are in
  `docs/modules/enrichment/ksea.md`.

### Changed -- enrichment on tables with untested sites

- **`kinase_activity` returns the nominal `p_value`** next to `fdr`, and the
  docs say how far to trust it (a ranking).  Rows without a statistic are left
  out and counted (`n_sites_tested`, `n_sites_used`); a table without any
  tested site raises.
- **`kinase_activity(method="mlm")`: `fdr` was the unadjusted p-value**
  (decoupler adjusts ULM only); it is now Benjamini-Hochberg for both methods.
  Kinases with identical substrate sets among the tested sites are fitted once
  and reported for each (`provenance["identical_substrate_sets"]`); linearly
  dependent sets raise `RuntimeError` with the rank instead of returning
  scores of 1e5.
- **`ap.enrichment.gsea` leaves out `NaN` statistics** (sites not tested)
  instead of raising; `attrs["n_dropped_nan"]`, `attrs["n_universe"]`.
- **`pathway_enrichment` builds the phosphoproteome background from the tested
  rows** (`provenance["n_rows_not_tested"]`).  Its docs now state that the gene
  symbols are uploaded to the Enrichr web service.
- The enrichment docs carry a table of how each set test behaves on null data.

### Fixed

- **Proteome long reader dropped every row when `EG.IsDecoy` was text.**
  `"False"` is truthy, so string-typed decoy flags marked all precursors as
  decoys.  The flag is now parsed as in the phospho reader.  Q-value columns
  stored as text are converted; rows without a Q-value are dropped as before
  and now counted (`attrs["n_rows_without_pg_qvalue"]`,
  `["n_rows_without_eg_qvalue"]`) and reported in one warning.
- **Variance trend with a tied covariate** (many sites of equal mean intensity):
  a repeated spline knot divided by zero (`SVD did not converge`).
- **Kinase Library enrichment on a redirected Windows console**: its progress
  bar could not be encoded (cp1252) and the call failed.
- `ap.dimred.get_*_dataframe` return copies; editing one no longer changes
  `adata.obsm` / `varm`.
- Dose-response: a fractional `treatment_time` (2.5) is written as given.
- Docs and docstrings that did not match the code: quickstart column names
  (`log2fc`, `p_value`), `ap.dimred.pca(handle_missing=...)`,
  `map_to_human(human_fasta=...)`, `ap.kinase.score_kinases`, the signalome
  input of the how-to (percentile matrix, not raw scores), what the imputers
  write, the confidence-bound examples, `min_precursors` of `collapse_proteome`,
  four `ap.qc` metric descriptions.

## [0.25.0] - 2026-10-28

### Upgrade notes -- changes that can break existing code

- **`prior_variance` moved from `attrs` to a column** in `diff_exp_anova` and
  `diff_exp_limma_contrasts(joint=True)` results.  Read
  `result["prior_variance"]` instead of `result.attrs["prior_variance"]`.
- **A SILAC (labelled) Spectronaut report exported without `FG.Id` raises**
  instead of silently summing light, medium and heavy into one value.
- **For a labelled report, `condition_df` must name channels** (`run::channel`),
  not runs.

### Added -- `alphaphos.viz`: publication-style figures

- **New `ap.viz` module** (optional `[viz]` extra: `plotly`, `kaleido`).  Each
  builder takes an alphaPhos result as-is and returns a Plotly figure:
  `volcano` (DE table), `embedding` (PCA / UMAP / t-SNE from `obsm`),
  `intensity_distribution` (one box per sample, for loading / normalisation
  checks), `site_abundance` (one site across groups with every replicate),
  `heatmap` (z-scored or raw, clustered), `kinase_activity_bar` (KSEA),
  `enrichment_dotplot` (site-set `ora` / `gsea` and gene-level
  `pathway_enrichment` / `pathway_gsea`), `retention_curve`
  (`wilson_threshold_sensitivity` or any sweep).  `save_figure` writes one
  format chosen by suffix (`.html` self-contained, `.pdf` / `.svg` / `.png`).
- **One house style for all of them**, kept in `ap.viz.style`: `plotly_white`,
  a black outline on every mark, colourblind-audited palettes keyed by group
  count (condition, embedding, volcano, heatmap, diverging), individual points
  for groups under n = 100, height 600 with width growing in 300 px steps to
  1800, tick labels over 20 characters shortened to their distinguishing token,
  annotations instead of legends.
- **The volcano's y-axis is always -log10 FDR**, never the nominal p-value, so
  the dashed line at `fdr_threshold` is exactly where significance starts.
- **Every categorical fill is light enough to carry black replicate points**
  (L\* ≥ 34.5): the near-black `#001219` of the earlier palette draft is
  replaced, and the sets were re-audited (colourblind ΔE ≥ 11.3 for 2-8 groups;
  2-4 groups also survive grayscale printing).
- `ap.viz` imports without plotly; the builders raise with an install hint.

### Fixed -- per-feature EB prior moved out of `attrs` (breaking)

- **`prior_variance` is now a column**, not `result.attrs["prior_variance"]`,
  in `diff_exp_anova`, `diff_exp_limma_contrasts(joint=True)` and the
  `stats.linear_model.moderated_t_test` / `moderated_f_test` they wrap.  Under the limma-trend default it is one
  value per site, and an array in `attrs` had two faults: it did not follow rows
  through sorting or filtering (silently misaligned), and it made **every**
  `result.nsmallest(...)` / `nlargest(...)` raise `ValueError: The truth value
  of an array ... is ambiguous` (pandas compares `attrs` inside `concat`).
  Without a trend the column holds the one constant prior.  `attrs` now carry
  scalars only (`prior_df`, `trend`, ...).  Migrate reads of
  `attrs["prior_variance"]` to `result["prior_variance"]`.

### Added -- `alphaphos.io.silac`: multi-channel (SILAC) support

- **`read_spectronaut` now reads multi-channel reports.**  Spectronaut encodes
  the metabolic label as a residue tag inside `FG.Id`
  (`...PGPAQPGPR[Arg10]_.2`); **no other column carries it** -- `EG.PrecursorId`
  and `EG.ModifiedSequence` have the label stripped, and `EG.Workflow` only
  says LABEL / LABEL_FREE (its LABEL_FREE rows carry label tags too).  `FG.Id`
  and `EG.Workflow` were added to the Spectronaut schema, and the reader
  derives a `Channel` column plus `df.attrs["channels"]` row counts.  The
  default plex is the Lys/Arg triplex (no tag -> light, Arg6/Lys4 -> medium,
  Arg10/Lys8 -> heavy); override with
  `advanced={"label_channels": {...}}`.  A precursor carrying tags from two
  channels raises.
- **A labelled report exported without `FG.Id` now raises.**  Previously it was
  read with no warning at all: the 2-3 rows per (run, precursor) survived
  indistinguishable and `collapse_sites` summed light, medium and heavy into
  one number per run (6 samples where there should be 18).
- **`collapse_sites` treats a channel as a sample.**  The channel is folded
  into the sample id (`run::channel`), so pivoting, masking and aggregation
  all operate per channel without special-casing; `obs` gains `run` and
  `channel`.  A `condition_df` naming runs rather than channels raises, since
  in a SILAC design the condition belongs to the channel.
- **Class-I evidence is counted on the RUN grid.**  Spectronaut assigns the
  site once per channel group -- 0 of 101,076 groups in the reference dataset
  differ between channels on localisation probability, assay probability,
  protein PTM locations or q-value -- so the channels of a run carry no
  independent localisation evidence.  Counting them separately inflates the
  Wilson/Jeffreys denominator and makes the bound anti-conservative (18/18 ->
  0.871 against the true 6/6 -> 0.670; 12/18 -> 0.437 against 4/6 -> 0.286).
  New `var` columns `n_runs_detected` and `n_classI_runs` (multi-channel only)
  back `classI_wilson_lb`, so `strategy="wilson"` and
  `wilson_threshold_sensitivity` stay correct with no change at the call site.
  `n_samples_detected` still counts the channel grid, because quantification
  really is per channel.
- `docs/modules/io/silac.md`: export requirements, the plex definition, the
  run-grid rationale, the paired-design recipe
  (`diff_exp_limma(condition_column="channel", covariates=["run"])`), and what
  the reference dataset does and does not validate.

### Known limitations -- SILAC

- Spectronaut only; DIA-NN multi-channel is not wired up.
- **No precursor-level ratio output.**  Site-level ratios must not be formed by
  dividing the collapsed channels: 64.7% of sites carry more than one
  precursor and in 75.5% of those the channels do not cover the same
  precursors, so dividing per-channel sums puts different precursors in the
  numerator and denominator.  Use the blocking-factor design instead.
- **No normalisation step.**  Channels are never mixed at exactly 1:1:1, and
  the offset reads as a global fold change on top of the biology (reference
  dataset: median log2 H/L -0.25 uncorrected, +0.012 after per-sample median
  centring).  Median-centre by hand before testing.
- No label-incorporation or arginine-to-proline conversion QC.

### Validated -- SILAC

- The reference dataset is an EGF time course (light unstimulated, medium
  5 min, heavy 10 min, 1:1:1, six runs), and the expected biology comes through
  with the right sign, magnitude and ORDER: RPS6 S235 / S236 / S240 rise
  +2.0 to +2.1 at 5 min and +3.3 to +3.4 at 10 min, and the ERK feedback site
  SOS1 S1134 rises +2.14 then +3.05.  A monotonic rise across three channels
  is only possible if channels are assigned correctly, kept separate and
  quantified per channel, so this checks collapse directly.  Fold changes at
  5 and 10 min correlate at Spearman 0.59, and 173 of 344 sites up > 2x at
  10 min are already up > 2x at 5 min.
- Global motif enrichment among induced sites is weak and should not be read as
  confirmation: proline-directed 48.8% vs 44.8% background (OR 1.18, p = 0.16),
  no basophilic signal, and the only significant term is a depletion of the
  acidic CK2 motif (OR 0.72, p = 0.018).

## [0.24.0] - 2026-10-16

### Upgrade notes -- defaults that change results

This release changes several defaults so the out-of-the-box result is the
correct one.  Each is restorable:

- **Differential expression uses limma-trend.**  Results shift slightly
  (EGF HeLa: 1,782 -> 1,842 sites at 5 % FDR).  Restore the constant prior
  with `advanced={"trend": False}`.
- **`predict_kinases` ranks by percentile**, not raw log2 PWM score -- raw
  scores are not comparable across kinases.  Restore with `metric="score"`.
- **Integer-coded covariates raise** instead of being fit as a linear trend.
  Pass `.astype(str)` for a factor, `.astype(float)` for a continuous
  covariate.
- **`advanced={"robust": True}` raises `NotImplementedError`**: inmoose 0.9.1
  does not implement the Phipson 2016 robust prior and neither does alphaPhos.
- **Duplicate site ids raise in `gsea()`** instead of silently inflating the
  universe.  Aggregate first (keep the largest |stat| per site).
- **`ora()` tests depletion**: `min_overlap` defaults to 0 and the new
  `min_set_size=5` filters on the hit-independent restricted set size.
- **`gsea()` no longer caps set size** (`max_set_size=None`); fgsea's 500 is a
  gene-level heuristic that skipped 4 of the 9 shipped site-set libraries.
- **Signalome module ids changed**: all-NaN sites are excluded from the Ward
  tree and take `module_id` 0, which also changes the auto-selected k.
- **KSEA wrappers read site keys from the index** (`id_col=None`, new default)
  and raise when every pool fails instead of returning an empty dict.
- **Kinase provenance moved** from `uns["alphaphos_kinase"]` to
  `uns["alphaphos"]["kinase_scores"]`.
- **`import alphaphos` no longer reconfigures `sys.stdout` / `sys.stderr`.**

### Fixed -- `alphaphos.signalome` review

- **All-NaN sites no longer distort clustering.**  Sites the kinase library
  rejected were median-filled into identical "average" profiles, formed their
  own cluster, consumed a module slot and changed the auto-selected k
  (synthetic: k 10 -> 8).  They are now excluded from the Ward tree and get
  `module_id` 0 (the reserved "unassigned" value); proteins with only such
  sites get module 0 too.  `provenance["n_sites_all_nan"]` reports them.
- `provenance["n_modules"]` counted proteins, not modules (1,019 vs 131 on
  real data); `n_proteins_assigned` was added alongside the corrected value.
- `build_signalome` validates its input upfront (DataFrame, non-empty,
  numeric, unique site ids) instead of failing after clustering with an
  obscure broadcast error, and **warns when the matrix is not on a [0, 1]
  scale or when `substrate_support_cutoff` admits > 30 % of cells** -- both
  of which made the module x kinase table uniform with the previously
  documented input (raw log2 PWM scores, all 311 kinases, cutoff 0.5).
- `extract_site_metadata` turned a missing gene into the string `"nan"`.
- Docstrings: the module-count rule is PhosPy's threshold-then-max-mean rule
  (which favours the largest admissible k), not "smallest k above threshold";
  protein module ids follow sorted-protein order.

### Added -- `alphaphos.signalome`

- `prediction_matrix_from_adata(adata, pool, metric="percentile", sites=None,
  min_top_sites=5)`: builds the intended `build_signalome` input -- Yaffe
  percentile / 100 on the chosen sites, restricted to the kinases that are
  the top-ranked kinase of at least `min_top_sites` sites (a percentile cutoff
  cannot select kinases: every kinase has ~10 % of any site set at
  percentile >= 0.9 by construction).  Pair with
  `substrate_support_cutoff=0.9`.
- `build_signalome(min_module_share_percent=None)`: the expanded view's
  "regulated module" cutoff defaults to `max(1, 200 / n_kinases)` (twice the
  uniform share) instead of a fixed 1 %.

### Fixed -- `alphaphos.kinase` review

- **`import alphaphos` no longer reconfigures `sys.stdout` / `sys.stderr`.**
  `kinase.enrichment` changed the process-wide stream error handlers to
  `"replace"` at import (a workaround for kinase_library's tqdm output on
  Windows cp1252).  The wrappers now redirect kinase_library's stdout / stderr into a
  buffer per call (`quiet=True`, default), which also removes its
  unconditional progress chatter.
- **`predict_kinases` ranks by percentile by default** (`metric="percentile"`;
  `"score"` restores the raw log2 PWM ranking).  Raw scores are not
  comparable across kinases -- the canonical MEK site MAPK1 T185 ranked
  PRP4/BMPR1A/YANK2 first; by percentile it is MEK2 (100) / MEK1 (99), and
  RPS6 S235 is AKT1 (100).  `score_kinases` writes both matrices
  (`varm["kinase_score_<pool>"]`, `varm["kinase_percentile_<pool>"]`) and its
  provenance moved to `uns["alphaphos"]["kinase_scores"]` (was
  `uns["alphaphos_kinase"]`).
- The three KSEA wrappers no longer swallow failures into an empty dict: a
  pool that cannot be tested is omitted with a warning, and a
  `RuntimeError` is raised when every pool fails.  `id_col=None` (new
  default) reads site keys from the index, which is what `diff_exp_*`
  return (the old default `"protein"` matched no alphaPhos output).
- `add_kinase_windows` resolves accessions keyed under a contaminant twin
  (`cRAP-P00441`, collapse's deliberate tag for `P00441;cRAP-P00441`) or
  carrying an isoform suffix (`P00533-2`) to the FASTA entry, and reports the
  counts (`n_fallback_contaminant_tag`, `n_fallback_isoform`).  24 sites on
  the EGF HeLa DIA-NN run.
- Multiplicity variants share one sequence window and were counted as two
  substrates by MEA / Fisher KSEA; `dedup_sequences=True` (default) keeps one
  row per window (strongest statistic).  Duplicated `sequence_lookup`
  indices raise a clear error.  `kinase_mea(threads=1)` default
  (deterministic, like `pathway_gsea`).
- Docstrings: kinase counts (311 Ser/Thr + 78 Tyr in kinase-library 1.8),
  window format (upper-case centre, 19 characters), `rank_col="t_stat"`.
- New `docs/modules/kinase.md`; always-on tests for `annotation.py` and the
  pure helpers (`tests/unit/test_kinase_review.py`); the kinase-library-backed
  tests were made pandas-3-safe.  **kinase-library 1.8 cannot be installed
  with its own pins** (`numpy~=1.26`, `pandas~=2.2`, `matplotlib~=3.8.3`) on
  Python 3.13 / pandas 3 -- `pip install --no-deps kinase-library` plus its
  runtime deps works and is documented; all wrappers were validated against
  it on the EGF HeLa data (ERK1/2, RSK2, p90RSK, AKT1, MAPKAPK2 up at FDR 0).

### Fixed -- `alphaphos.enrichment` review

- **`gsea()` mis-scored inputs with duplicated site ids.**  Multiplicity
  variants (`...|M1` / `...|M2`) canonicalise to one `Protein_AApos`; the
  duplicates silently inflated the universe and overwrote positions (ES 0.56
  instead of 0.83 in a test case).  Duplicates now raise with an aggregation
  recipe (keep the largest |stat| per site).
- **`pathway_enrichment` had lost its `overlap` column.**  gseapy >= 1.1
  returns no `Overlap` in background mode (the default) and the normaliser
  dropped missing columns silently; the unit tests mocked the old schema.
  `overlap` (`"k/n"`) is now derived from `Genes` plus the library term
  sizes, with explicit `n_overlap` / `n_term` columns, and unexpected schema
  changes raise.
- **Two-sided ORA now tests depletion.**  `min_overlap=2` was applied before
  Fisher's test, so sets with 0-1 hits -- the most depleted -- were never
  tested and the BH denominator depended on the hits.  `ora()` filters on
  the hit-independent restricted set size (`min_set_size=5`, new); the
  `min_overlap` default is 0 and setting it with `alternative="two-sided"`
  warns.  Skip counts are in `result.attrs`.
- `gsea()` leading edge used weight 1 regardless of `weight`.
- `gsea()` no longer caps set size by default (`max_set_size=None`; fgsea's
  500 is a gene-level heuristic that silently skipped 4 of the 9 shipped
  site-set libraries, incl. the negative control).  Skipped sets are logged
  and listed in `result.attrs["skipped_sets"]`.
- `canonicalise_site_ids` / `parse_alphaphos_key` accept the empty-gene keys
  `collapse_sites` emits (`P12345||S10|M1`) and log how many keys were dropped.
- `pathway_gsea`: `size` (ambiguous) replaced by `n_set` (ranked term size)
  and `n_leading_edge`; a run in which *every* library fails now raises
  instead of returning an empty table.
- `pathway_enrichment`: foreground genes missing from a caller-supplied
  background are reported (they were silently dropped by gseapy).
- `score_against_ev3` rejects a duplicated kinase index; the directional AUC
  averages tied ranks as its docstring claimed.
- `kinase_activity` docstring: there is no `p_value` column (decoupler 2.x
  returns BH-adjusted p only -- verified against a manual univariate fit +
  BH, so the `fdr` column is correctly named); `seed` is unused.

### Added -- `alphaphos.enrichment`

- `docs/benchmark/e2e_egf_hela.py`: end-to-end run of the default pipeline
  (read → collapse → filter → observed-only limma → kinase activity → Enrichr
  ORA / GSEA → site-level ORA / GSEA) on both engines' searches of the EGF
  HeLa series, with a cross-engine comparison (benchmark report §11: 8/8
  known EGF kinases recovered by both, kinase-score Spearman 0.92).

- `library_redundancy(libraries, background=None, min_jaccard=0)`: pairwise
  Jaccard overlap between sets of a library -- the "redundancy report" the
  module docstring promised but never implemented.
- Live validation against gseapy 1.3.1 / decoupler 2.2.0 / OmniPath on the
  EGF HeLa result: site-level `gsea` == `gseapy.prerank` (ES to 4e-14, NES
  within 0.1%); `kinase_activity` ranks MAPK1/MAPK3/MAP2K*/RPS6KA1/AKT1 up;
  Enrichr ORA finds ErbB signalling among the up-hits.

### Changed -- `alphaphos.enrichment`

- The two gene-level wrappers share `enrichment/_gene_keys.py` (default
  libraries, key/gene extraction, gseapy import) instead of duplicated code.
- Docs: `enrichment/index.md` now lists the site-level engines and states
  that the PTM DB parquet is external (only the GMT libraries ship).

### Fixed -- `alphaphos.stats` review

- **Integer-coded covariates were fit as a linear trend.** `covariates=["batch"]`
  with `batch` = 1, 2, 3 produced one continuous column in both the inmoose
  path (patsy) and `design_matrix`, i.e. a silently misspecified model,
  while the docs promised dummy coding.  Integer / bool covariate columns now
  raise with instructions (`.astype(str)` for a factor, `.astype(float)` for a
  continuous covariate); floats stay continuous, strings / categoricals are
  dummy-coded as before.
- `diff_exp_limma_contrasts(joint=True)` and `diff_exp_anova` now apply the
  same guards as `diff_exp_limma`: duplicate `var_names` rejected,
  double-batch-correction refusal, NaN condition labels rejected, small-group
  warning.  `advanced=` on the joint path used to be silently ignored
  (`robust` / `trend` only exist in the inmoose backend) and now raises.
- `diff_exp_limma` compares condition levels as strings throughout, so
  integer-coded `obs` columns work with `comparison=("2", "1")` (previously
  passed validation and then failed with "No samples found").
- The double-batch guard also fires for `layer=None` (`.X` mirrors the
  corrected canonical layer).
- A covariate confounded with the condition on the inmoose path raised a raw
  `LinAlgError: Singular matrix`; the design is now rank-checked with the
  same message as the clean-room path.
- `diff_exp_limma_observed_only`: the imputer now fills the layer limma
  tests (a non-default `layer` left NaN in the tested slot); `layer=None`
  with an imputer is rejected.
- `moderated_f_test`: numerator df and divisor use `rank(C)` (limma) instead
  of the column count when the contrast matrix is redundant.
- `advanced` values are type-checked (`trend` / `robust` bool,
  `winsor_tail_p` a pair in [0, 0.5)).
- `recommend_pipeline` snippets for the DE step used a non-existent
  `condition_col=` / `design=` API; they now show runnable calls.

### Changed -- `alphaphos.stats` review

- **limma-trend is the default** (`advanced={"trend": True}`) on every entry
  point, and the clean-room stack (`diff_exp_limma_contrasts(joint=True)`,
  `diff_exp_anova`, now with an `advanced=` parameter) implements it: the
  prior variance follows a natural cubic spline in average log-intensity
  (limma's `fitFDist(covariate=Amean)`, spline df 4).  Motivation: on the
  EGF HeLa series residual SD falls from 0.33 to 0.16 between the lowest and
  highest intensity quintile (Spearman -0.38), so the constant prior is
  misspecified for MS intensities.  **Results change slightly** (EGF HeLa:
  1,782 -> 1,842 sites at 5% FDR); `advanced={"trend": False}` restores the
  constant prior.  Validated against inmoose `eBayes(trend=True)`: per-feature
  prior, `df0`, moderated t, p and F agree to ~1e-9 on 2- and 3-group designs
  and on 12,029 real sites.
- `advanced={"robust": True}` **raises `NotImplementedError`** with an
  explanation: inmoose 0.9.1 does not implement the Phipson 2016 robust
  prior (it failed deep inside `squeezeVar`) and alphaPhos does not either;
  the option had been documented as available.
- Statistical audit on the EGF HeLa data (12,029 complete sites, 3 vs 3),
  recorded in `docs/modules/stats/index.md`: BH FDR verified against scipy and
  statsmodels per contrast over the tested sites; `t = log2fc/se`,
  `p = 2 t.sf(|t|, df0 + df_res)`, pooled shrunk variance all consistent;
  parametric-bootstrap null gives 5.3% of p < 0.05 and 0.1 false FDR hits per
  12k sites; spike-in empirical FDR 0.050 / 0.023 at nominal 0.05 with 1.5x
  the power of a Student t at n = 3; impute-then-test produced 30%
  imputed-driven hits with 2x the effect size, which the observed-only flow
  removes.

- Level sanitisation is shared (`stats.design.sanitize_and_map_levels`):
  digit-leading levels encode as `x_1uM` (was `_1uM` on the inmoose path) and
  an empty level as `empty`.  Internal identifiers only; user labels are
  unchanged in results.
- Documented validation: the clean-room moderated stack reproduces inmoose's
  moderated t, prior (`df0`, `s0^2`) and F to ~1e-13 on 2- and 3-group designs
  (synthetic and 12,029 real EGF HeLa sites).  Its F p-value follows limma
  (`pf(F, rank, df_prior + df_residual)`); **inmoose 0.9.1's F p-value uses
  `df2 = inf`** (`classifyTestsF`), i.e. the chi-square limit, which is
  anti-conservative -- another reason `joint=True` is the default.
- `docs/modules/stats/index.md` rewritten: it still described a single
  two-group function; the page now covers all seven public functions, the
  design conventions, the on/off flow and the validation above.

## [0.23.0] - 2026-09-12

Review-and-validation release: `io/` and `preprocess/` were audited file by
file, and `collapse_sites` was validated end-to-end against the native site
tables of **both** engines on the same six EGF HeLa raw files (Spectronaut
21.1 and DIA-NN 2.2; per-cell r ≥ 0.998, positions 100%).  Guarded by
skip-if-absent integration tests.

**Upgrade notes**

- Collapse numbers change for every dataset: `precursor_loc_gate=True` (new
  default) lowers multi-precursor sites by up to ~0.1 log2 -- this is the
  Spectronaut/Perseus convention and removes a systematic inflation.
  `advanced={"precursor_loc_gate": False}` restores the 0.22 output.
- DIA-NN users: shared-peptide positions are now taken from the leading
  protein (previously sometimes a paralog's position); contaminants are
  dropped by default; `top_n_attribution` no longer runs on DIA-NN input;
  `quantification_level="MS2"` now really means `Precursor.Quantity`.
  The MS1-first *default* on DIA-NN is unchanged.
- Breaking: `collapse_level="P"` removed; `to_anndata` rewritten for
  `Protein|Gene|Site|Mult` keys; `preprocess.classify` is a deprecated
  shim; `preprocess.contaminants` moved to `io.contaminants` (re-export
  kept); `impute_pimms(copy=...)` defaults to `False`.
- `alphaphos.resources.external()` locates repo-level FASTAs / PTM-DB
  (`$ALPHAPHOS_RESOURCES`); gold-standard and GMT libraries now ship in
  the wheel.

### Changed -- collapse re-validated against Spectronaut's native site report

Full re-validation of `collapse_sites` on the 6-run EGF HeLa nanoPhos series
(Spectronaut 21.1; MS2 / MS1 / MS1+MS2 long exports, TSV + parquet) against
Spectronaut's own PTM site report at cutoff 0.75.  Reproducible via
`docs/benchmark/validate_collapse_egf_hela.py`; guarded by
`tests/integration/test_collapse_vs_spectronaut_native.py` (skipped when the
data is absent).  Report: `docs/benchmark/spectronaut_native_benchmark.md` §9.

- **New `advanced={"precursor_loc_gate": True}` (default ON).**  Before
  aggregation, a precursor contributes to a site in a run only if *its own*
  localization probability for that site in that run reaches the strategy's
  Class-I cutoff; when no precursor of the site is Class-I in that run, all
  are aggregated and the site-level mask decides (the `condition` strategy's
  recovery path is unchanged).  This is what Spectronaut's PTM consolidation
  does.  Previously every precursor covering a site was summed, which
  inflated 22% of observed site-run cells (those mixing Class-I and
  non-Class-I precursors) by ~+0.12 log2.  Against the native report: mean
  offset +0.063 → +0.005 log2, cells within 0.1 log2 91.6% → 97.5%,
  per-cell r 0.990 → 0.998, EGF log2FC r 0.93 → 0.98.  **Numbers change
  for every dataset** (multi-precursor sites shift down by up to ~0.1 log2);
  `precursor_loc_gate=False` restores the previous output exactly.
- Verified and documented (no code change): site positions agree with
  `EG.ProteinPTMLocations` for 100.000% of 101,636 phospho precursors;
  localization probabilities identical in 99.75% of cells; MS1+MS2 export
  at `MS2`/`auto` is byte-identical to the MS2-only export; `sum` beats
  `consolidate` and `median`.  Known, intended differences: multiplicity is
  the total phospho count on the precursor (Spectronaut's 0.75 report counts
  only *localized* groups); repeat peptides mapping to two positions in one
  protein yield one site (first mapping; Spectronaut emits both; 0.17% of
  precursors).

### Fixed -- DIA-NN arm validated against DIA-NN's own site table (EGF HeLa, DIA-NN 2.2)

- **`read_diann` assigned the wrong position for shared peptides.**
  `Protein.Sites` lists one bracket group per protein-group member in
  alphabetical order; the adapter read the *first* group regardless of
  which protein it belonged to, so e.g. `SNIS[p]PNFNFMGQLLDFER` in group
  `Q99956;Q16828;Q16829` received Q16828's S331 instead of Q99956's S328.
  The position now comes from the leading accession's entry (NaN /
  unmappable if absent).  Positions are now a subset of DIA-NN's
  `Occupied` sites for 100% of 33,672 precursors (was 99.991%).
- **`read_diann` now drops contaminants** like `read_spectronaut`
  (`drop_contaminants=True`, bundled FASTA + prefixes); the cRAP tags
  `cRAP-` / `cRAP_` that DIA-NN's `--cont-quant-exclude` uses were added to
  `DEFAULT_CONTAMINANT_PREFIXES` (456 tagged phospho rows were passing
  through).  `read_spectronaut` shares the same prefix constant.

### Changed -- `quantification_level` default is engine-aware

- `DEFAULT_COLLAPSE_SETTINGS["quantification_level"]` (and the precursor
  collapse) is now `None` = the engine's default from the new
  `alphaphos.io.schemas.DEFAULT_QUANT_LEVEL`: `"MS2"` for Spectronaut,
  `"MS1"` for DIA-NN.  Behaviour is unchanged on both engines, but the
  DIA-NN MS1 choice no longer arrives via an empty `"MS2"` slot plus a
  misleading "MS2 unavailable, falling back to MS1" warning.
- `QUANT_COLUMN_CANDIDATES["Diann"]["MS2"]` is now `Precursor.Quantity` /
  `Precursor.Normalised`, so `quantification_level="MS2"` means the
  conventional fragment-derived quant on DIA-NN as well (previously it
  silently gave `Ms1.Translated`).  `stats["quantification_level_requested"]`
  records the caller's value next to `quantification_level_used`.

### Changed -- `top_n_attribution` is engine-aware

- New default `"auto"` (was `True`): applied for `search_engine="SN"`
  only.  Spectronaut writes one row per candidate localization of an
  ambiguous precursor (each with the full intensity) and needs the dedup;
  DIA-NN writes a single peptidoform row per precursor-run, so the filter
  only deleted low-confidence peptidoforms -- 12.6% of rows and 796 real
  site-run cells on the EGF HeLa report -- that the Class-I mask handles.
  `True` / `False` still force either behaviour;
  `uns["alphaphos"]["stats"]["top_n_attribution_applied"]` records what ran.
- DIA-NN validation harness `docs/benchmark/validate_collapse_egf_hela_diann.py`
  and guard `tests/integration/test_collapse_vs_diann_native.py` (skipped
  without the data): positions vs `site_report`, gated-sum oracle from the
  site table (r 0.999, 99.3% of cells within 0.1 log2), site set vs
  `phosphosites_90`, EGFR autophosphorylation recovered by both engines.
  Documents that DIA-NN's native matrices are Top-1 `Fragment.Sum ×
  Normalisation.Factor` (a top-3-fragment quantity DIA-NN itself calls
  preliminary), not a precursor-quantity sum.

### Added -- collapse literature review

- `docs/design/collapse_literature_review.md`: how the field builds site
  tables (Olsen 2006 Class I; MaxQuant / Perseus Peptide Collapse /
  Spectronaut / DIA-NN conventions; Lou 2023 and Pham 2024 threshold
  mappings; MSstatsPTM, PhosR), the caveats the literature itself flags,
  a point-by-point defensibility assessment of alphaPhos's choices, and
  suggested methods-section wording.  Clarifies that the Lou 2023 / Pham
  2024 "Spectronaut 0.75 ≈ DIA-NN 0.01" mapping refers to DIA-NN 1.8's
  site-confidence *score*; DIA-NN 2.x reports per-site posterior
  probabilities (thresholded at 0.90 / 0.99 in its own matrices), and
  alphaPhos's 0.75 applies to exactly that quantity (benchmark §10).

### Fixed -- duplicate-run warning false positive

- `collapse_sites` warned "Potential duplicated run files" for two unrelated
  runs (r = 0.92, 0% identical values) because the fingerprint was the first
  100 precursor ids in sorted order, which deep DIA runs of the same sample
  type share.  The fingerprint now includes the quantities.

### Fixed -- `alphaphos.preprocess` review

- **`collapse_sites`**: `adata.write_h5ad()` failed with "inhomogeneous
  shape" whenever `uns["alphaphos"]["short_key_collisions"]` was non-empty
  (any dataset where two protein groups share a gene at the same residue).
  Collisions are now stored as `{short_key: [full_key, ...]}`.
- **`collapse_sites`**: gene names containing `_` leaked a `#` into
  `var.index` and `short_key` (`A0A0B4J2F2|GENE#X|S435|M1`) while
  `var["gene"]` showed `_` -- a leftover of the pre-`|` delimiter
  workaround.  The substitution is gone; gene names are used verbatim.
- **`collapse_sites`**: `advanced={"drop_all_nan": False}` with the
  `per_run` / `condition` strategies raised "site_quant and site_meta must
  share the same index".  The aggregation stage now returns all three
  matrices index-aligned.
- **`collapse_sites` / `collapse_precursors`**: a duplicated `sample` row in
  `condition_df` raised "Setting with non-unique columns"; integer sample
  ids silently joined to NaN.  `condition_df["sample"]` is str-cast and
  de-duplicated before the join (as `to_anndata` already did).
- **`localization_strategy="condition"`**: samples present in the data but
  absent from `condition_df` silently bypassed Class-I masking entirely.
  They now get the strict `per_run` rule and a warning naming them; a
  duplicated `condition_df` row no longer inflates the per-condition `N`.
- **`impute_hybrid`**: a sample with fewer than two observed values had its
  MNAR cells written as `0.0` on the log2 scale (zeros-initialised buffer
  short-circuited the global-Gaussian fallback).  Buffer is NaN-initialised.
- **`collapse_precursors`**: `uns["pipeline_params"]["classI_cutoff"]` was
  stamped as `0.75` regardless of the cutoff actually applied.
- **`parse_localization_probabilities`** raised `ValueError` on an unclosed
  bracket despite its "never raises" contract; it now returns the partial
  result.
- **`collapse_sites(verbose=False)`** forced the module logger to WARNING
  on every call, overriding any level the user had configured.  The
  logger is now left untouched unless `verbose=True`.

### Changed -- `alphaphos.preprocess` review

- **`to_anndata` rewritten for the current key format.**  It parsed the
  pre-`|` `PG~Gene_S100_M1` keys and required a `PTM_Collapse_key` column,
  so it could not consume anything alphaPhos produces today.  New
  signature: `to_anndata(sites, *, var_meta=None, loc_per_run=None,
  condition_df=None, ...)` where `sites` is a numeric (sites × samples)
  frame indexed by `Protein|Gene|Site|Mult`; motif flags are derived from a
  `kinase_sequence` column in `var_meta`.  **Breaking** for old-format callers.
- **`preprocess.classify`** is now a deprecated shim: `apply_condition_aware_classI_mask`
  takes `(site_quant, loc_per_run, sample_to_condition)` and delegates to
  `_collapse.masking.mask_condition_aware` with a `DeprecationWarning`;
  `META_COLS` / `DEFAULT_META_COLS` are removed.
- **`collapse_level="P"` removed** -- documented as "protein resolved" but it
  only kept the raw `;`-joined group string.  `"PG"` is the only value.
- **Imputers and ComBat keep `.X` in sync with the canonical layer**: when
  `layer="intensity_log2"` is written, `.X` is updated too (collapse
  contract `.X == layers["intensity_log2"]`).  Previously `impute_pimms`
  mirrored and `impute_hybrid` / `impute_knn_site_based` /
  `batch_correct_combat` did not, so `.X` readers
  (`filter_by_completeness`, `wilson_threshold_sensitivity`, scanpy) saw
  stale NaN.  Other layers remain independent.
- **`impute_pimms`**: `copy` default is now `False` (same as the other
  imputers); `patience` is documented as unused (no validation split ->
  no early stopping) and recorded as `patience_requested` /
  `patience_used=None`; a missing `layer` raises `KeyError` instead of
  silently falling back to `.X`; removed a reference to a non-existent
  `alphaphos.impute.benchmark`.
- `resolve_settings` rejects `bool` and `str` for `cutoff`,
  `classI_cutoff`, `condition_threshold`, `wilson_threshold`.
- Internals: one shared `select_quantification_column` /
  `enable_verbose_logging` (were copy-pasted in both entry points);
  `attribution.parse_loc_dict` / `top_n_positions` delegate to the
  `_collapse.parsing` implementations; row-wise `DataFrame.apply` in the
  explode stage and the per-run boolean scan in the duplicate-file check
  replaced with list comprehensions / one `groupby`; `precursor_to_site_view`
  no longer uses `iterrows`.

### Changed -- package structure cleanup

- **Packaging**: `resources/goldstandard/` and `resources/libraries/` moved
  into the package (`src/alphaphos/resources/`) so they ship in the wheel;
  `alphaphos.enrichment.validation` and `load_libraries` users no longer
  need a git checkout.  The ~84 MB FASTAs and the PTM-DB parquet stay
  repo-level and are located via the new `alphaphos.resources.external()`
  (`$ALPHAPHOS_RESOURCES` → `<repo>/resources` → `~/.alphaphos/resources`)
  instead of hard-coded `parents[3]` paths that only worked from a checkout.
- **Version**: single source in `alphaphos/_version.py`, read by hatchling
  (`dynamic = ["version"]`).  Modules that stamp provenance import from
  there instead of from `alphaphos` (removes an import-order dependency).
- **`preprocess.contaminants` → `io.contaminants`**: the PSM-boundary
  contaminant filter moved next to the readers that call it, breaking the
  `io ↔ preprocess` import cycle.  `alphaphos.preprocess.contaminants` and
  `ap.preprocess.filter_contaminants` remain as re-exports.
- **Lazy optional imports**: `scikit-learn` (dimred) and `inmoose`/`patsy`
  (stats, batch correction) are now imported on first use instead of at
  package import.  Net effect on `import alphaphos` is modest (~1.3 s →
  ~1.2 s) because they share `scipy`/`pandas` with the core `anndata`
  dependency, which is the remaining floor; the change mainly keeps
  optional-extra packages out of the import path.
- Loggers use `logging.getLogger(__name__)` uniformly.
- Removed the empty `alphaphos.viz` stub, `tests/regression/`, the unused
  `regression` pytest marker, and empty placeholder directories
  (`envs/`, `studies/_template/`).
- `mkdocs.yml`: nav now only lists pages that exist (11 phantom `api/*` and
  `design/*` entries dropped; signalome + getting-started docs added);
  `docs/index.md` landing page added; docstring style set to numpy.
- Added `.pre-commit-config.yaml` (ruff check + format, mirrors CI);
  CI matrix + classifiers include Python 3.13; project URLs point at the
  actual repository; `Development Status` bumped to `3 - Alpha`.

### Fixed -- `alphaphos.io` reader review

- **`read_fragpipe_sites`**: sample ids are now derived with
  `PureWindowsPath`, so headers written by FragPipe on Windows
  (`D:\data\run_01_uncalibrated.mzML`) normalize to `run_01` when alphaPhos
  runs on macOS / Linux (previously the whole `D:\data\run_01_uncalibrated`
  string leaked into `obs.index`).
- **`read_fragpipe_sites`**: non-numeric extra columns (e.g. a protein
  description from another FragPipe version) are excluded with a warning
  instead of being treated as samples and crashing the float conversion;
  sample headers that collide after normalization raise a `ValueError`
  naming the offenders; a duplicated `sample` row in `condition_df` no
  longer multiplies `obs` rows (mirrors `to_anndata`); a missing `Gene`
  yields `""` in the site key instead of `"nan"`; a missing `Multiplicity`
  raises a clear error.
- **`read_spectronaut`**: the decoy filter parses `EG.IsDecoy` explicitly.
  `Series.astype(bool)` mapped the *string* `"False"` (and NaN) to `True`,
  so string-typed or NaN-containing decoy columns dropped every row.
- **`read_spectronaut` / `read_diann`**: TSV inputs with a UTF-8 BOM
  (Windows exports) are read with `utf-8-sig`; previously the first column
  came back as `\ufeffR.FileName` and was reported missing.
- **`read_diann`**: the phospho filter matches the exact `(UniMod:21)` token
  (was a substring match on `UniMod:21`).
- **`resolve_io_settings` / `resolve_diann_io_settings`**: `bool` is
  rejected for the float thresholds (`eg_qvalue_max=True` used to pass as
  1.0); `contaminant_prefixes` elements must be `str`.

### Changed

- **`read_fragpipe_sites`** adds `var["n_samples_detected"]` and
  `var["max_loc_prob"]` (alias of `best_localization`) so completeness
  helpers find the `collapse_sites` column names; docs now list the
  per-run localization columns FragPipe cannot provide.
- **`read_diann`** stamps `n_rows_has_gene` and `columns_read` in
  `df.attrs`, aligning its lineage keys with `read_spectronaut`, and logs a
  warning when `require_locprobs=True` but `Site.Occupancy.Probabilities`
  is absent.
- Docs / comments: DIA-NN quant selection is documented as a deliberate
  MS1-first choice (`Precursor.Quantity` *is* fragment-derived; the old
  wording "DIA-NN has no MS2 quant" was inaccurate). `collapse_sites`
  docstrings no longer claim only `"SN"` is implemented.

## [0.22.0] - 2026-07-21

### Added -- Wilson lower-bound Class-I filter for large phospho cohorts

Corrects the two failure modes of naive per-site Class-I filtering at
scale (`n_samples >= 100`):

- `global_max` / `max_loc_prob >= 0.75`: too permissive; a single
  1/200 measurement keeps the site.
- `per_run` / `min_loc_prob >= 0.75`: too strict; a single 0.74
  measurement kills a site with 99/100 Class-I detections.

Wilson's binomial lower confidence bound on the per-site Class-I
fraction (`k = n_classI_samples`, `n = n_samples_detected`) adjusts for
sample size automatically — a 1/1 site gets Wilson_lb = 0.21 (rejected)
while a 100/100 site gets Wilson_lb = 0.96 (kept).  Standard biostat
machinery (Wilson 1927; Newcombe 1998; Brown, Cai & DasGupta 2001)
applied to the Class-I fraction; not a novel method.

- **`adata.var["classI_wilson_lb"]`** — auto-populated at
  `collapse_sites` time via the Jeffreys interval
  (`Beta.ppf(0.025, k+½, n-k+½)`, equivalent to Wilson within 0.01
  for `n >= 5`).  Zero-cost per site; always present.
- **`advanced={"localization_strategy": "wilson"}`** — new collapse
  strategy that runs `global_max` at the precursor level and then
  applies the Wilson site filter.  Bundles the recommended two-step
  recipe under one knob.  Backward-compatible with the three existing
  strategies (`per_run`, `global_max`, `condition`).
- **`advanced={"wilson_threshold": "auto"}`** — default; picks the
  threshold via Kneedle elbow detection (Satopää et al. 2011) on the
  retention curve, within a cohort-size-informed range: `[0.20, 0.40]`
  for `n ∈ [30, 100)`, `[0.30, 0.55]` for `n ∈ [100, 300)`, and
  `[0.45, 0.65]` for `n >= 300`.  Falls back to range midpoint if the
  curve is too flat.  Below `n = 30` the auto path raises `ValueError`.
- **`advanced={"wilson_threshold": 0.5}`** — accepts a fixed float in
  `[0, 1]` for user-controlled thresholding.
- **`ap.wilson_lower_bound(k, n, alpha=0.05)`** — public helper for
  computing the bound on arbitrary counts; vectorised.
- **`ap.auto_wilson_threshold(wilson_lb, n_samples)`** — public helper
  for the Kneedle elbow picker.  Returns `(threshold, reason)`.
- **`ap.apply_wilson_filter(adata, threshold="auto")`** — standalone
  post-collapse filter; stamps
  `adata.uns["wilson_filter"] = {threshold, reason, ...}` for
  provenance.
- **`ap.wilson_threshold_sensitivity(adata, thresholds=..., reference_threshold=0.5)`**
  — returns a DataFrame of retention, %NaN, median SD, median
  detection breadth at swept thresholds, with a `vs_ref_delta_pct`
  column for robustness assessment in a supplement table.
- **`ap.recommend_pipeline`** now prescribes `strategy="wilson"` with
  `wilson_threshold="auto"` for `phospho` / `other_ptm` datasets at
  `n >= 100`; keeps the `mean_loc_prob >= 0.75` recipe for smaller
  cohorts.

Empirical basis: sfPhospho SF (n=304), uPhosHT full-plate (n=383),
PhosphoScape rapamycin (n=305) retention curves (internal analysis
scripts `wilson_retention_curve.py` / `classI_wilson_filter.py`, not
shipped).  Frame in a methods section as
"Wilson binomial CI on Class-I fraction (Wilson 1927; Newcombe 1998)".

Backward compatible.  Existing collapse calls using the three prior
strategies (`per_run`, `global_max`, `condition`) behave identically;
the only change is one new `var` column (~microseconds per site).

### Fixed -- docs/version sync

- `README.md` status line + "What ships in …" heading were still pinned
  to **v0.20.0** while the package shipped **0.21.0**; bumped to match
  `pyproject.toml` / `__init__.py`.
- Added a `README.md` module-table row for `ap.recommend_pipeline`
  (0.21.0) and refreshed the `alphaphos.qc` row to list the shipped
  QC v2 raw-PSM metrics + Plotly `panel_*` renderers.
- `pyproject.toml` `description` no longer advertises the removed
  `acquisition` module or a `visualization` submodule (still a stub).
- `docs/how-to-use-alphaphos.md` header date corrected (0.19.0 shipped
  July 2026, not September) and annotated that its body still documents
  the 0.19.0 API surface.

## [0.21.0] - 2026-07-16

### Added -- `ap.recommend_pipeline` advisory decision tree

New top-level function that inspects an ``AnnData`` plus a stated
analytical goal and prints a copy-paste-ready pipeline recipe:
Class-I cutoff, per-cell design audit, completeness-filter parameters,
whether to impute, which imputer, and which DE call.

- **`ap.recommend_pipeline(adata, *, goal, data_type, primary_factor,
  secondary_factor=None, subject_col=None)`** — prints to stdout, returns
  ``None``.  Executes nothing beyond a cheap filter dry-run used to
  estimate the recipe's retention.  Read the trace, copy the code,
  apply it yourself.
- **Goals**: ``primary_de`` (main + interaction), ``marginal_de``,
  ``interaction_de``, ``onoff_discovery``, ``profiling``, ``viz_only``.
- **Data types**: ``phospho`` / ``other_ptm`` (Class-I filter on
  ``var["mean_loc_prob"]``), ``proteome`` (skips PTM filter).
- **Design audit**: any ``primary × secondary`` cell with n<3 samples
  is auto-flagged for dropping so ``keep_strategy="each"`` stays viable.
- **Filter sizing**: ``min_valid_n = max(3, min(10, round(0.6 × smallest_cell)))``.
  Capped at 10 because past that the test is well-powered and higher
  thresholds drop good sites without adding rigour.
- **Imputer selection**: KNN for n<50 (below PIMMS's paper floor);
  PIMMS-DAE for n>=300 (~10 s vs ~25 min for KNN at cohort scale);
  PIMMS-DAE when post-filter NaN>=40%; KNN otherwise.  Skipped entirely
  when the DE method handles NaN natively (limma observed-only,
  msqrob2, on/off detection) and post-filter NaN<60%.

Empirical basis: 10-config grouping grid over the sfPhospho 304-fiber
cohort plus MAE benchmarks across EGF (n=6), cardio (n=69), bulk phospho
(n=99), SF phospho (n=304), and bulk proteome (n=367) (internal analysis
scripts ``sfphospho_grouping_grid.py`` / ``imputation_benchmark_*``, not shipped).

The advisor is additive.  All existing calls (``filter_by_completeness``,
``impute_pimms/knn/hybrid``, ``diff_exp_*``, ``on_off_detection``) keep
their current signatures and behaviour.

## [0.20.0] - 2026-07-10

### Added -- t-SNE + UMAP in `alphaphos.dimred`

Closes the "UMAP / t-SNE are not yet implemented" limitation flagged in
the README status line since 0.15.  Both share the same API as
`ap.dimred.pca`, so any pipeline that ended in
``ap.dimred.pca(adata)`` can swap in ``ap.dimred.tsne(adata)`` or
``ap.dimred.umap(adata)`` with no other changes.

- **`ap.dimred.tsne(adata, ...)`** -- Barnes-Hut t-SNE via
  ``sklearn.manifold.TSNE``.  No new dependency (sklearn is core).
  Default perplexity 30, auto-clipped when ``perplexity >= n_samples``.
  Deterministic given ``seed``.  Sample coordinates written to
  ``adata.obsm["X_tsne"]``, provenance to ``adata.uns["tsne"]``.
- **`ap.dimred.umap(adata, ...)`** -- UMAP via ``umap-learn`` (McInnes
  et al. 2018).  Guarded behind the new ``[dimred]`` optional extra
  (``pip install "alphaphos[dimred]"``).  Default ``n_neighbors=15``,
  ``min_dist=0.1``, ``metric="euclidean"`` -- match ``umap-learn`` +
  scanpy defaults.  Auto-clips ``n_neighbors`` when it exceeds
  ``n_samples``.  Sample coordinates written to ``adata.obsm["X_umap"]``,
  provenance to ``adata.uns["umap"]``.
- **NaN handling**: neither method has native NaN support.  Both raise
  a clear ``ValueError`` on NaN input with a pointer to
  ``ap.impute_hybrid`` or the ``n_pca_components=`` bridge.
- **Small-n reliability warnings**: emit ``UserWarning`` when
  ``n_samples < MIN_RECOMMENDED_N_TSNE`` (=30) or
  ``n_samples < MIN_RECOMMENDED_N_UMAP`` (=20).  Thresholds derived
  from an empirical sweep on synthetic 2- and 3-group data (10 seeds
  per (n, config), boost = 2-3 std, features = 400): below these,
  silhouette recovery is either variable across seeds (t-SNE) or
  collapses to near-zero (UMAP), while PCA remains reliable at
  n >= 6 (internal sweep script ``tsne_umap_n_threshold_study.py``, not
  shipped).  Silence via ``warnings.filterwarnings("ignore",
  category=UserWarning)`` when you know what you're doing.
- **`n_pca_components=` bridge**: when set, ``tsne`` and ``umap`` read
  ``adata.obsm["X_pca"]`` (from a prior ``ap.dimred.pca`` call) as
  their input instead of the raw layer -- the scanpy convention for
  pre-reducing high-dimensional feature matrices before manifold
  learning.  Works with any of the ``pca(handle_missing=)`` backends
  so the whole pipeline stays NaN-tolerant.
- **`ap.dimred.get_tsne_dataframe`, `ap.dimred.get_umap_dataframe`** --
  plot-ready ``DataFrame`` accessors matching the existing
  ``get_pca_dataframe`` pattern: sample coordinates + ``.obs`` metadata
  joined in one frame, method settings in ``.attrs``.

### Docs + release

- README status line dropped the "not yet implemented" clause; module
  table row for ``alphaphos.dimred`` expanded to document the new
  functions + the NaN policy.
- New ``[dimred]`` optional-extra advertised in the install snippet.
- 27 new unit tests in ``tests/unit/test_dimred_manifold.py`` covering
  the settings resolvers, NaN guard, ``perplexity`` / ``n_neighbors``
  clipping, seed determinism, cluster-recovery on 2-block synthetic
  input, the ``n_pca_components=`` bridge, both DataFrame
  accessors, and the new small-n warnings (fires below threshold,
  does not fire at threshold, constants exported).  UMAP tests
  auto-skip when ``umap-learn`` is absent.
- Full suite: **840 tests passing**, ruff check + ruff format --check
  clean.

### Real-data validation

- **Cardio phospho** (n=72, 5 disease groups x 3 tissue regions):
  PCA, t-SNE, and UMAP all recover the same primary structure
  (Healthy vs Disease as the dominant axis).  Silhouette per method:
  PCA -0.01, t-SNE +0.11, UMAP +0.09 for disease labels.  Region is
  not a driver in any method (silhouette ~0), patient is
  anti-clustered (spread across the embedding by tissue region).
  Runtimes on the full 4,687-site matrix: PCA 0.03s, t-SNE 3.1s,
  UMAP 7.9s.  The ``n_pca_components=10`` bridge speeds t-SNE up
  30x and UMAP 60x with negligible loss of structure.
- **EGF +/-** (n=6): PCA gives silhouette 0.51, t-SNE 0.12, UMAP
  degenerates (all points collapse to a tiny cluster,
  centroid separation 0.32 vs 96 for PCA).  Motivated the small-n
  warning thresholds above.

## [0.19.0] - 2026-07-09

### Added -- `alphaphos.signalome` subpackage

Module detection + kinase-network extraction from a per-site kinase-
prediction matrix (e.g. Yaffe PSSM scores from `ap.score_kinases`).
Ports the signalome algorithm from PhosR (Kim et al. 2021,
*Cell Rep Meth*) via PhosPy (github.com/falconsmilie/phospy) as a
numerical oracle -- alphaPhos code is a clean-room MIT re-implementation.

**Single-call entry point**:

```python
result = ap.build_signalome(
    prediction_matrix,                # (sites x kinases) DataFrame
    kinase_substrates=my_network,     # {kinase: [substrate_site_ids]}; auto-derived if None
    scoring_mode="auto",              # "exact" or "sampled" for scale control
    network_correlation_threshold=0.5,
)
```

Returns a frozen `SignalomeResult` with:

- `.site_assignments` -- per-site DataFrame: `module_id`,
  `top_kinase`, tie diagnostics, module-level attribution
- `.protein_modules` -- protein -> module_id `pd.Series`
- `.module_table` -- (modules x kinases) percent-share matrix
- `.network` -- `KinaseNetwork(edges, nodes, candidate_correlations,
  provenance)` from kinase-column Pearson correlations
- `.expanded` -- denormalised per-focal-kinase view for graph
  export tools
- `.clustering` -- Ward tree + module-count selection diagnostics
- `.provenance` -- pipeline settings + counts

**Per-stage functions** for advanced use / testing: `precondition_scores`,
`build_ward_tree`, `cut_labels`, `summarize_profile_degeneracy`,
`select_module_count`, `cluster_sites`, `derive_protein_modules`,
`build_module_assignments`, `select_kinase_substrates`,
`build_module_table`, `build_kinase_network`, `build_expanded_table`,
`extract_site_metadata`, `extract_site_to_protein`, `resolve_scoring_mode`.

### Added -- scale-aware clustering (module-count selection)

Explicit `scoring_mode` on `cluster_sites` and `select_module_count`:

- `"exact"` -- full `N x N` Pearson correlation matrix for candidate
  scoring.  `O(N^2)` memory; recommended for `N <= max_exact_sites`
  (default 5000).
- `"sampled"` -- per-cluster subsampling; `O(N * S)` memory where
  `S = n_clusters * max_samples_per_cluster` (default 200).
- `"auto"` (default) -- picks `"exact"` when `N <= max_exact_sites`,
  otherwise `"sampled"` with a `UserWarning`.

Deterministic under `seed` in sampled mode.  Provenance records
`scoring_mode_used` so callers know when auto-approximation kicked in.

### Numerical parity

Bit-exact stage-by-stage vs PhosPy on real algorithms
(`tests/unit/test_signalome_phospy_parity.py`):

- Ward linkage matrix + cluster labels: identical (`atol == 0`).
- Auto-selected module count: matches PhosPy's rule (filter by
  `min_median_correlation >= threshold`, rank candidates by
  `mean_median_correlation` with smallest `k` as tiebreak).  This
  differs from the naive "smallest passing `k`" strategy I initially
  used -- aligned to PhosPy after finding the divergence.
- `protein_modules` (cluster-signature grouping): identical.
- Module table (percent shares): identical to floating-point precision.
- Kinase network edges (correlations) + nodes (degrees + n_substrates):
  identical.
- Expanded table content: **every column of every row matches PhosPy**
  after common sort, including JSON-encoded `linked_kinases`,
  `regulated_module_ids`, `support_kinases` fields.

### Real-data cardio validation

`examples/cardio_signalome.py` runs the full pipeline on the shipped
cardiomyocyte DVP phospho dataset (72 samples, 20,953 raw sites ->
4,687 after filter+impute -> 4,454 S/T sites after kinase library
scoring; 311 Ser/Thr kinases via Yaffe / Johnson 2023 PSSMs) and
compares stage-by-stage against PhosPy on the 4,000-site subset that
fits under PhosPy's own scale guards.

**Runtime**: `build_signalome` finishes in ~10 s on this matrix
(4,454 sites x 311 kinases, `scoring_mode="auto"` -> `exact` at this
scale).  Selects 8 modules via fallback threshold, produces 1,347
protein-modules with support, 14,326 kinase-network edges, 57,456
expanded rows.

**Biology recovered**: top modules attribute to canonical cardiac
kinases (DNA-PK / CAMK2 in module 1, p38 MAPK family in module 7,
SGK1 / RSK2 / AKT2 in module 9).  Top network edges are established
kinase paralog pairs whose substrates overlap heavily -- CK2A1-CK2A2
(0.994), CDK8-CDK19 (0.991), AMPKA1-AMPKA2 (0.988), CDK17-CDK18,
PAK4-PAK5, CDK12-CDK13, AKT1/2/3, ROCK1-ROCK2, DAPK1-DAPK3.

**Real-data PhosPy parity** on the cardio prediction matrix (4000
sites x 311 kinases):

- Ward linkage max-diff: **0.00e+00**.
- Cluster labels at `k=8`: **identical**.
- `protein_modules` across 1,167 proteins: **exact match**.
- Module table `(133 x 311)` max-diff: **0.00e+00**.
- Network edges: 14,126 = 14,126, same set, max-diff **0.00e+00**;
  nodes (degree + n_substrates): **exact match**.

### Docs + examples

- `docs/modules/signalome/index.md` -- full narrative doc: biology
  intro, algorithm walk-through with ASCII pipeline diagram, public
  API reference, `scoring_mode` scaling guide, deliberate deviations
  from PhosPy, testing + parity guarantee, PhosR/PhosPy attribution
  + citation guidance.
- README module table row expanded to reference the signalome
  subpackage.
- `examples/cardio_signalome.py` -- end-to-end walkthrough on the
  shipped cardio phospho DVP dataset (collapse -> filter -> impute ->
  add_kinase_windows -> score_kinases -> build_signalome), followed by
  a real-data stage-by-stage PhosPy parity check on the same
  prediction matrix.  See "Real-data cardio validation" above.

### Tests

57 new tests across 3 files:

- `test_signalome_clustering.py` (25 tests) -- preconditioning, Ward
  tree, cut_labels, resolve_scoring_mode auto/exact/sampled behaviour,
  profile degeneracy, module-count selection with new PhosPy-aligned
  rule.
- `test_signalome_pipeline.py` (15 tests) -- protein resolution,
  assignments (lex tie-break, module-level majority vote), module
  table (% shares, block-biology recovery), kinase network
  (within-block edges, degree consistency, positive-only policy),
  expanded table (all-kinase coverage, JSON validity), orchestrator
  (defaults, derived substrates, requested_module_count).
- `test_signalome_phospy_parity.py` (17 tests) -- stage-by-stage
  bit-exact parity vs PhosPy at multiple sizes (`n_sites=200`, `1000`),
  including the full expanded table content check.  Skipped
  automatically when PhosPy isn't installed.

Full suite: **813 passing**, 0 failures, 0 lint or format errors.

### Attribution

The signalome method was introduced in PhosR (Kim et al. 2021,
*Cell Reports Methods* 1(6): 100056,
https://doi.org/10.1016/j.crmeth.2021.100056), an R package.  PhosPy
(https://github.com/falconsmilie/phospy) is a Python port of PhosR
under GPL-3.0.  alphaPhos's signalome subpackage is a **clean-room
MIT re-implementation** from published methods, with PhosPy used only
as a numerical oracle during development (no code copied).  Citation
recommendation: cite PhosR for the underlying algorithm.

## [0.18.0] - 2026-07-08

### Added -- ANOVA → downstream enrichment integration

Follow-up to the 0.17.0 multi-contrast / ANOVA statistics: wires
`diff_exp_anova` output cleanly into the existing enrichment consumers,
so a full multi-group workflow (ANOVA → site ORA + gene pathway ORA)
runs end-to-end without user-side glue.

- **`ap.anova_hits(anova, fdr_threshold=0.05)`** — one-liner splitting an
  ANOVA / F-test result into ``(hits, background)`` ready for
  :func:`alphaphos.enrichment.ora`.  Drops rows with NaN FDR from both
  arms (they were not tested and do not belong in the Fisher table).

- **`ap.enrichment.pathway_enrichment(direction="any")`** — new
  direction-agnostic mode.  Skips the up/down sign split, takes every
  gene below ``fdr_threshold`` as a single foreground, does not require
  ``stat_col``.  Works identically on phospho (default key parser) and
  proteome (via ``gene_column=``).  This is the ANOVA-friendly path
  through gene-level pathway ORA.

- **`ap.enrichment.canonicalise_site_ids(keys, drop_unparseable=True)`**
  — public helper bridging alphaPhos
  ``Protein|Gene|Site|Mult`` keys to the ``Protein_AApos`` format used
  by the PTM-DB GMT libraries.  Makes the site-level ORA path a
  three-liner::

      hits, bg = ap.anova_hits(anova, fdr_threshold=0.05)
      hits = ap.enrichment.canonicalise_site_ids(hits)
      bg   = ap.enrichment.canonicalise_site_ids(bg)
      ap.enrichment.ora(hits, bg, libraries=PTM_LIBS)

### Added -- input-shape guards for signed enrichment methods

`pathway_gsea`, `kinase_activity`: detect ANOVA-shape input (missing
``stat_col`` but ``F`` column present) and raise a `ValueError` that
points users to the correct alternative (`pathway_enrichment(direction=
"any")` for direction-agnostic ORA, or `diff_exp_limma_contrasts` for
signed downstream).  Replaces a bare `KeyError` on missing column.

### Added -- cardio ANOVA end-to-end walkthrough

New example demonstrating the full three-layer ANOVA → downstream
pipeline on the cardiomyocyte DVP dataset:

- `examples/cardio_anova.py` -- runnable script.
- `examples/cardio_anova_walkthrough.ipynb` -- annotated notebook, all
  cells pre-executed on the shipped ``test_data/proteome_path/`` data.

Layers: **proteome**, **phospho** (raw), and **normalized**
(phospho / matched-sample parent-protein, log2 subtraction).  The
notebook demonstrates that the normalized layer is where the biology
sharpens: after protein-abundance is removed, the surviving ANOVA hits
are 2–3× enriched for phospho sites that **actually change substrate
function** (`disrupts_ppi` log2FE=+1.20 fdr=0.024, `alters_stability`
log2FE=+1.44 fdr=0.024) — signal that raw phospho ORA does not
surface (top-quartile Ochoa functional sites appear **depleted** there).

Top-10 ANOVA hits at the normalized layer are the textbook
cardiomyopathy panel: **ACTC1** (α-cardiac actin), **MYH7**
(β-myosin heavy chain, the classic HCM/DCM gene), **DSP**
(desmoplakin, ARVC gene), MTOR, NEBL — none of which surface at the
top of the raw phospho layer.

### Docs

- `diff_exp_anova` docstring gets a "Downstream compatibility" section
  laying out which enrichment consumers work directly on ANOVA output
  and which require per-contrast input.
- `pathway_enrichment` docstring documents the new `direction="any"`
  mode and its intended pairing with `diff_exp_anova`.
- README module-table rows expanded for the new API surface
  (`anova_hits`, `canonicalise_site_ids`, `direction="any"`).

### Tests

- 17 new tests across three files:
  - `test_stats_moderated.py`: 4 tests for `anova_hits`
    (fdr split, NaN handling, real diff_exp_anova end-to-end, missing
    column raises).
  - `test_enrichment_pathway.py`: 3 tests for
    `pathway_enrichment(direction="any")` (all-sig foreground, ANOVA-
    shape without stat_col, signed modes still fail loud on
    ANOVA-shape input).
  - `test_enrichment_pathway_gsea.py`: 2 tests for the ANOVA-shape
    guard on `pathway_gsea`.
  - `test_enrichment_ksea.py`: 2 tests for the ANOVA-shape guard on
    `kinase_activity`.
  - `test_enrichment_matching.py`: 6 tests for
    `canonicalise_site_ids` (basic conversion, multi-protein groups,
    unparseable drop / keep, pandas Index input, end-to-end
    `anova_hits → canonicalise → ora`).

Full suite: **756 / 756 passing**.

## [0.17.0] - 2026-07-08

### Added -- multi-contrast + ANOVA moderated statistics

Two new top-level entry points for multi-group / multi-contrast designs
on a clean-room Smyth 2004 empirical-Bayes stack:

- **`ap.diff_exp_anova(adata, condition_column=..., covariates=None,
  block_column=None, layer=..., reference_level=None)`** — moderated
  F-test across all condition levels. One test per feature answering
  "does *any* group differ from the reference?" -- the natural first-pass
  filter for multi-group cohorts before drilling into individual
  contrasts.
- **`ap.diff_exp_limma_contrasts(adata, condition_column=...,
  contrasts={"name": (group_a, group_b), ...}, joint=True|False,
  covariates=None, block_column=None, layer=...)`** — moderated t-test
  for arbitrary user-defined contrasts. `joint=True` (default) fits one
  linear model shared across all contrasts, so the empirical-Bayes
  prior sees the full residual pool (higher power than looping
  `diff_exp_limma` per pair). `joint=False` re-runs `diff_exp_limma`
  per contrast for a manual sanity-check path. Returns a dict of
  per-contrast per-feature DataFrames.

Both support continuous / categorical covariates, paired-block designs
(patient as a fixed effect), and any of the standard preprocessing paths
(filter / impute / batch-correct).

**Internal (public via `alphaphos.stats.*`, MIT-licensed clean-room re-
implementation from Smyth 2004; PhosPy is GPL-3.0 and was used only as
a numerical oracle, not as a source):**

- `alphaphos.stats.design.design_matrix(...)` + typed `DesignMatrix`
  dataclass — categorical + continuous + batch covariates + paired-block
  factor, no-intercept `0 + condition` parameterisation.
- `alphaphos.stats.moderated.fit_f_dist`, `moderate_variance` — Smyth
  2004 empirical-Bayes prior fit + moderation
  (method-of-moments on log-variances via digamma / trigamma).
  Trigamma-inverse via bracketed root-finding
  (`scipy.optimize.brentq`).
- `alphaphos.stats.linear_model.lm_fit`, `contrasts_fit`,
  `moderated_t_test`, `moderated_f_test` — QR-based per-feature OLS,
  contrast reprojection via `Cᵀ (XᵀX)⁻¹ C`, moderated
  t (`estimate / √(σ²_mod · unscaled)`) and moderated
  F (`q_g / (n_contrasts · σ²_mod)`).

**Numerical validation:**

- vs `inmoose` `diff_exp_limma` on real EGF phospho (2 conditions,
  n=15,186 sites): **2,057 = 2,057** significant hits (identical),
  `|t_inmoose − t_joint| = 4.5e-13`, `|F − t²| = 1.7e-13`.
- vs `PhosPy` empirical-Bayes prior fit on the same synthetic
  input: `s0²` diff `2.75e-13`, `df0` diff `6.82e-12`.
- Wald identity F = t² on 2-group designs to `1.7e-13`.

**Real-data biology validation** on the cardiomyopathy dataset:

- Phospho (5 disease groups × 72 samples, 4,687 sites): **1,188 F-sig
  at FDR<0.05**; per-contrast: ICM 1,350 / HCM 1,132 / NICM 1,069 /
  ACM 167. Top F hits SYNPO2L / CKM / SORBS1 / CALU / RBM14 — sarcomere-
  specific, cardiomyocyte-relevant.
- Proteome (5 disease groups × 70 samples, 4,489 proteins): **777
  F-sig at FDR<0.05**; per-contrast: ICM 462 / HCM 361 / NICM 339 /
  ACM 130. Top F hits P00915 (CA1), P69905 (HBA1), P68871 (HBB),
  P02042 (HBD), Q8WX93 (PALLD) — surfaces a **differential-
  vascularisation signal in the protein layer that the phospho layer
  filters out**. Different biology at each layer, same pipeline.

### Added -- 19 stats regression tests

`tests/unit/test_stats_moderated.py`:

- 8 parametric trigamma-inverse round-trips (max err 3.6e-11).
- 3 empirical-Bayes prior recovery tests (synthetic scaled-F, n=5000).
- 3 `lm_fit` sanity tests (single-contrast recovery, QR-vs-inv agreement,
  residual-df arithmetic).
- 1 bit-exact `moderated_t` vs `inmoose` regression.
- 2 `moderated_f` tests including the Wald F = t² identity.
- 1 joint-vs-looped-contrasts equivalence test.

Full suite: **739 / 739 passing**.

### Fixed

- `test_enrichment_pathway.py` + `test_enrichment_pathway_gsea.py`: two
  error-message assertions were still matching the old
  `"No parseable alphaPhos keys"` string after the 0.16.0 `gene_column=`
  change swapped in `"No parseable gene names"`. Corrected in this
  release.

### Docs

- `README.md`: dropped the "No multi-contrast ANOVA / F-test" limitation
  line, refreshed the module table with the new
  `alphaphos.stats.design` + `alphaphos.stats.moderated` +
  `alphaphos.stats.linear_model` rows, and rewrote the top-of-README
  status line to reflect that multi-group designs now ship.

## [0.16.0] - 2026-07-08

### Added -- `alphaphos.proteome` subpackage

New top-level module for proteome (non-phospho) DIA analysis. Two
Spectronaut input formats are supported; both land in the same AnnData
shape so every downstream op that works on phospho AnnData works on
proteome AnnData with the same interface (filter / impute /
batch-correct / limma / PCA / pathway ORA + GSEA).

- **`read_spectronaut_short(path, condition_df=None)`** — reads the
  wide, pre-collapsed protein-group report (~2 MB parquet). Regex-
  extracts run names from the `[N]_<runname>_raw_PG_Quantity` column
  headers, log2-transforms, attaches `condition_df` to `.obs`. Fast;
  trusts Spectronaut's internally-computed MaxLFQ-style `PG.Quantity`.
- **`read_spectronaut_long(path, pg_qvalue_max=0.01, eg_qvalue_max=0.01,
  drop_decoys=True, drop_contaminants=True, ...)`** — reads the
  precursor-level report with the **same QC filters as the phospho
  `read_spectronaut`** (reuses the bundled MaxQuant `contaminants.fasta`).
  Auto-coerces string `EG.Qvalue` → float. Falls back to
  `EG.ModifiedSequence` when `EG.PrecursorId` is absent (older Spectronaut
  exports).
- **`collapse_proteome(prec_df, condition_df=None,
  aggregation_method="sum"|"median"|"top3", min_precursors=None)`** —
  aggregates precursors → protein groups. Output shape matches
  `read_spectronaut_short` so downstream is interchangeable.
- **`phospho_over_proteome(adata_phos, adata_prot, sample_pairing=
  "auto"|dict, missing_protein="drop"|"carry"|"fail",
  protein_group_policy="first"|"best_q")`** — **the killer feature for
  paired studies**: divides phospho intensities by matched-sample
  parent-protein intensities in log2 space to yield "log fraction
  phosphorylated" (removes protein-abundance confounding from phospho
  fold-changes). Sample pairing via DVP well-ID regex
  (`_A1`..`_G11`) by default, or explicit `{phos: prot}` dict.

**Real-data validation** on 77-well cardiomyocyte DVP dataset (Mann lab
single-cell DVP, 5 disease groups × 3 tissue regions):
- Short reader: 77 samples × 5,644 proteins.
- Long reader: 3.58 M → 3.48 M precursor rows after Q + contaminant
  filters (2.82% contaminants).
- Short vs long agreement: Pearson r = 0.92 (methodological +1.9 log2
  offset from `sum(EG.TotalQuantity)` vs MaxLFQ; users pick one path
  per analysis).
- Pairing: 76/76 phospho wells matched to proteome via well-ID; 17,153
  / 20,953 sites matched a protein group.
- Textbook cardiomyopathy biology recovered end-to-end: **MYH7 down**
  (FDR 9×10⁻⁷), DSP down, TTN down; **PLN up in proteome**; **PRKACA
  (PKA) inhibited** (KSEA score −3.85, FDR 0.006) — canonical
  β-adrenergic desensitization; **MAP2K3/6 → p38 MAPK activated**;
  Hallmark Enrichr: **glycolysis / pyruvate metabolism / oxidative
  phosphorylation / mTORC1 signalling** — the failing-heart metabolic
  switch.

### Added -- `gene_column=` parameter on gene-level enrichment

`alphaphos.enrichment.pathway_enrichment` and `pathway_gsea` gain a new
optional `gene_column: str | None` parameter. When set, gene names are
read directly from that column of the diff-exp DataFrame instead of
being parsed from the phospho `Protein|Gene|Site|Mult` site-key format.
Enables the proteome workflow:

```python
result["gene"] = adata_prot.var.loc[result.index, "PG_Genes"].values
ap.enrichment.pathway_enrichment(result, gene_column="gene", ...)
ap.enrichment.pathway_gsea(result, gene_column="gene", ...)
```

Semicolon-joined multi-gene entries take the first name. Default
`None` preserves the phospho-key parser — fully backwards compatible.

### Fixed -- `alphaphos.dimred` variance ratios > 1 on masked data

Both NIPALS and PPCA previously reported per-PC variance that could
exceed the total variance on sparse-NaN input, producing
`variance_ratio` values > 1 (up to ~1000 in extreme cases). On the
real cardiomyocyte 72 × 4,687 phospho matrix, NIPALS-on-raw was
reporting `PC1 = 10.768` (should be ≤ 1).

**Root causes:**
- NIPALS: score update `t_i = Σⱼ(mask·X·p) / Σⱼ(mask·p²)` divides by
  a small denominator when few features are observed for sample `i`,
  inflating `|t|` and therefore `var(t, ddof=1)`.
- PPCA: scores were the SVD-rotated posterior means of the latent
  variable `z ~ N(0, I)` (unit-ish variance under the prior) rather
  than the projection-space scores that sklearn/NIPALS return, so
  per-PC variance was ~10× too small.

**Fix (both methods now use):**
- Per-PC variance = SS of reconstruction at observed cells / (n-1).
- Total variance = SS of centered X at observed cells / (n-1).
- PPCA additionally switches scores to the mask-aware projection
  `X @ loadings`, matching NIPALS's convention so `.obsm["X_pca"]`
  is semantically consistent across all three methods.

**Verified**: on complete data, all three methods now give
`variance_ratio` matching sklearn's to 4 decimals (sklearn 0.4313,
NIPALS 0.4313, PPCA 0.4312 for the top-5 PCs of a 20 × 100 random
matrix). On the real cardiomyocyte 72 × 4,687 phospho matrix with
~30% NaN, both NIPALS and PPCA now give bounded, near-identical
cumulative ratios (~0.376 across top-5). Four regression tests added
in `TestNipals` and `TestPpca`; 36/36 dimred tests pass.

### Added -- proteome walkthrough notebook

`examples/proteome_walkthrough.ipynb` (16 cells, ~75 s wall time)
runs the full proteome pipeline end-to-end on the bundled
cardiomyocyte DVP data. Demonstrates:

- Both short + long reader paths and their consistency check.
- Phospho ↔ proteome pairing via `phospho_over_proteome`.
- `batch_correct_combat` with a synthetic batch.
- `dimred.pca` + per-PC disease-η² on all three layers (proteome /
  phospho / normalized).
- `diff_exp_limma`, `kinase_activity` (KSEA), `pathway_enrichment`
  and `pathway_gsea` on all three layers.

Recovers textbook cardiomyopathy signatures (see proteome subpackage
notes above).

### Tests

**720 tests pass** (up from 716 in 0.15.0): +4 dimred regression
tests for the NIPALS/PPCA variance-ratio bounds. Ruff check +
format both clean.

## [0.15.0] - 2026-07-07

### Added -- `alphaphos.dimred` module (top-level)

New dimensionality-reduction module that answers three exploratory
questions on a phospho ``AnnData``:

1. **Sample-space clustering** -- do replicates group by condition
   (biology) or by batch (artifact)?
2. **Effective dimensionality** -- how many PCs carry real variance?
3. **Imputation impact** -- does the imputation step distort the
   sample-space structure vs a missing-value-aware PCA on the raw
   matrix?

**Three PCA backends** exposed via a single :func:`pca` entrypoint
(`handle_missing="error"|"nipals"|"ppca"`):

- ``"error"`` -- standard SVD via sklearn; requires a complete matrix.
- ``"nipals"`` -- Wold 1966 iterative PCA; skips NaN natively (the
  chemometrics / metabolomics standard, used by MetaboAnalyst and
  mixOmics).
- ``"ppca"`` -- Tipping & Bishop 1999 probabilistic PCA with EM;
  principled MV handling but slower.

Results attach to ``adata.obsm["X_pca"]``, ``.varm["PCs"]``, and
``.uns["pca"]`` (scanpy convention).  ``.uns["pca"]["method"]`` records
the algorithm that actually ran (``"standard"`` / ``"nipals"`` /
``"ppca"``).

**Downstream accessors and diagnostics:**

- :func:`compare_imputation_impact` -- run NIPALS on the raw
  (with-NaN) matrix and standard PCA on the imputed copy, sign-flip
  align each PC, return per-PC correlation + per-sample displacement
  + a plain-language verdict (``OK`` / ``BORDERLINE`` / ``DISTORTED``).
- :func:`get_pca_dataframe` -- plot-ready sample-level DataFrame with
  ``PC1..PCK`` + all ``.obs`` columns joined in.  Ready to hand to
  matplotlib / seaborn / plotly.
- :func:`get_pca_loadings` -- feature-level loadings DataFrame,
  optionally restricted to top-N per PC.
- :func:`loadings_for_enrichment` -- **canonicalized loadings ready
  for the enrichment submodules with no wrappers**.  Returns a
  DataFrame indexed by ``Protein_AApos`` site IDs with PC columns.
  Drops straight into :func:`alphaphos.enrichment.gsea`,
  :func:`alphaphos.enrichment.kinase_activity`, and
  :func:`alphaphos.enrichment.ora`.  Handles multiplicity collisions
  by ``abs_max`` sum-of-squares (or ``dedup="error"``).
- :func:`feature_variance_contribution` -- per-feature share of the
  top-K PC variance (loading² weighted by variance_ratio).
- :func:`sample_distance` -- pairwise NaN-safe sample distance
  (euclidean / correlation / cosine).
- :func:`hierarchical_cluster` -- scipy linkage + leaf-order.

**Validated on the real EGF walkthrough (6 samples × 15,186 sites,
4.4% missing)**: PC1 (35.8% var) cleanly separates EGF vs ctrl.
Imputation-impact verdict: **OK** (min per-PC |r| = 0.972 across the
top-5 PCs) -- imputation preserved the biology.  Standard PCA and
NIPALS on raw produce PC1 correlation of exactly 1.000.

**32 unit tests** (settings, standard/NIPALS/PPCA numerics, NaN
handling, loadings collision dedup across object / pd.StringDtype /
pyarrow backends, imputation-impact heuristic, accessor attrs
survival through ``pd.concat``).

### Fixed -- `alphaphos.enrichment.matching` NaN handling (CI failure)

CI runs on the ``pca`` / ``main`` branches failed 8 tests in
``test_enrichment_matching.py`` with
``AttributeError: 'float' object has no attribute 'split'``.  Root
cause: :func:`_build_lookup_indices` called ``.astype(str)`` on the
``substrate_uniprot`` column of the PTM DB fixture, which has 249
NaN rows.  On pandas 2.2 with object-dtype backing this coerces NaN
to the string ``"nan"`` (handled at the empty-check).  On the pandas /
pyarrow backends CI runs, NaN can leak through as a float or
``pd.NA``, breaking the downstream ``.split(";")``.

**Fix**: ``fillna("").astype(str)`` before iterating, and skip rows
with an empty uniprot field.  Deterministic across all pandas
backends.

**Regression test**: parametric across ``object``, ``string``, and
``string[pyarrow]`` dtypes.

### Fixed -- `alphaphos.orthology.map_to_human` window-format mismatch

:func:`alphaphos.add_kinase_windows` writes windows in
``_LEFT*S*RIGHT_`` format (underscores at protein boundaries + stars
flanking the phospho residue).  :func:`map_to_human` looked up the
raw string against the human window index without stripping these
ornaments, so **every site produced by add_kinase_windows silently
missed** (0/N mapping rate on the primary integration path).

**Fix**: strip ``_`` and ``*`` from the source windows before lookup.
Confirmed on real EGF data: 0/200 → 196/200 mapped after fix
(pipeline_walkthrough) and 195/200 (egf_walkthrough).  The
mouse-SwissProt validation numbers from v0.14.0 remain valid (that
run used a differently-formatted input; the bug affected only the
add_kinase_windows → map_to_human integration path).

**Regression test**: ``test_alphaphos_ornamented_window_format_maps``
covers both ``KST*Y*PQR`` and ``_KST*Y*PQR_`` forms.

### Added -- walkthrough notebooks demonstrate the new modules

- **`docs/benchmark/pipeline_walkthrough.ipynb`** (the canonical
  pipeline) gains four new sections:
    - §7b -- `alphaphos.dimred` (advanced PCA + loadings + imputation-
      impact QC).  Old `apt.tl.pca` kept at §7 for continuity.
    - §12b -- PTM-DB site-set enrichment (`emit_libraries` +
      `load_libraries` + `ora` + `gsea`; also GSEA on PC1 loadings
      via `loadings_for_enrichment`).
    - §12c -- gene-level pathway enrichment (Enrichr /
      gseapy-based `pathway_enrichment` + `pathway_gsea`).
    - §14b -- cross-species orthology (`map_to_human`).
- **`examples/egf_walkthrough.ipynb`** mirrors the same four sections.
- **`README.md`** module table refreshed to include `dimred`.

Both notebooks run end-to-end on the bundled EGF benchmark
(egf_walkthrough: 18/18 cells in ~100s; pipeline_walkthrough: 21/21
cells in ~103s).  Top-loader biology recovered: EGFR Y1172, SHC1
Y427, STAT5A Y694 all in PC1 top loaders on the imputed data.

### Fixed -- pre-existing pipeline_walkthrough API drift

While running the canonical notebook end-to-end, several stale API
calls surfaced.  Fixed alongside the new sections:

- Cell 1: `Path(__file__)` NameError in a Jupyter kernel (egf notebook
  only; pipeline_walkthrough uses a hardcoded ROOT).  egf now falls
  back to `Path.cwd()` with a repo-root sanity check.
- `read_spectronaut(quant_level=..., drop_decoys=..., ...)` -- the
  signature is now `(path, *, advanced=None)`.  Simplified to defaults.
- `collapse_sites(..., return_decision_table=True)` -- collapse now
  returns an AnnData directly; the 3-tuple return and separate
  `to_anndata` step are gone.  Cells 7 + 9 collapsed into one.
- `_, audit = impute_hybrid(...)` -- was discarding the imputed
  AnnData; changed to `adata, audit = ...` and added an explicit
  `adata.X = adata.layers["intensity_log2"].copy()` so downstream
  tools reading `.X` see imputed values.
- Cell 26 `kinase_mea` -- added the same `if kinase_sequence` guard
  that cell 25 (`kinase_enrichment_from_diffexp`) already had.
- Network KSEA cell -- imports moved from `alphaphos.ksea`
  (deleted namespace) to `alphaphos.enrichment` (top-level
  re-exports of `fetch_omnipath_ks_network` + `kinase_activity`).

### Tests

**716 tests pass** (up from 680 in 0.14.0): +32 dimred, +3 matching
NaN parametric (object / string / pyarrow), +1 orthology ornamented-
window regression.  Ruff check + format both clean.

## [0.14.0] - 2026-07-07

### Added -- orthology Phase 3: broader-window verification

- **New setting `verify_window_size`** (default `None`) in
  ``DEFAULT_ORTHOLOGY_SETTINGS``.  When set (typically 15-30) *and* a
  ``source_fasta`` path is passed to :func:`map_to_human`, the module
  runs a second pass over the primary mappings:
    1. For each mapped site, extract the ``±verify_window_size`` window
       from both the source protein and the matched human paralog;
       compute the Hamming distance.
    2. Emit ``.var["verification_mismatches"]`` and
       ``.var["verification_identity"]`` (fraction in [0, 1]) as quality
       signals.  Users can filter on identity post-hoc.
    3. When a site is paralog-ambiguous, re-score *all* paralogs at
       ``±verify_window_size`` and prefer the paralog with the fewest
       verification mismatches as the primary pick, overriding the
       gene-name-consistent tiebreak when a different paralog aligns
       better across the broader flank.

- **New parameter `source_fasta`** on :func:`map_to_human` -- path to
  the source-species FASTA.  Required when ``verify_window_size`` is
  set; silently ignored otherwise.

- **New ``.var`` columns**: ``verification_mismatches`` (int, -1 when
  not verified) and ``verification_identity`` (float in [0, 1] or NaN).

- **New provenance stats**: ``verify_window_size``, ``n_verified``,
  ``n_verify_edge_dropped``, ``n_verify_reassigned``.

### Validated on full mouse SwissProt (946,010 sites mapped at default)

Measured with ``verify_window_size=30`` on 44,690 verifiable
ambiguous-paralog sites:

| verdict | count | share |
| --- | ---:| ---:|
| Primary pick sole best at ±30 | 32,769 | **73.3%** |
| Primary tied with alternatives | 8,759 | 19.6% |
| Alternative would win at ±30 (reassigned) | **3,162** | **7.1%** |

**Interpretation**: gene-name tiebreak agrees with the independent ±30
evidence in 93% of ambiguous cases -- validating the current default.
The 7.1% reassignment rate is the improvement Phase-3 verification
delivers on top: ~3,000 mouse sites (0.33% of all mapped) get their
primary pick corrected.

**±30 identity distribution across mapped sites** (mouse -> human):
- 100% identity: 19.6% of sites
- ≥97% identity: 44.6%
- ≥87% identity: 80.8%
- ≥75% identity: 93.5%

Users can filter on ``verification_identity`` as a quality signal
(higher = stronger orthology evidence).

### Backwards compatibility

Zero-break: ``verify_window_size`` defaults to ``None`` (feature off).
Existing callers get identical behaviour to 0.13.1.  The new
``verification_*`` columns are always emitted (with sentinel values
-1/NaN when the feature is disabled).

### Tests

7 new tests in ``TestVerifyWindowSize`` cover: column emission,
paralog reassignment to a broader-window-better paralog, disabled
default, sentinel values when source_fasta missing, settings
validation (must be positive int and > window_size), stats population.

**680 tests pass** (up from 673).  Ruff clean.

## [0.13.1] - 2026-07-07

### Validation -- strict species-entrapment FDR

Ran the module against **complete bacterial and archaeal proteomes** as
strict entrapment sources (bundled at `resources/fastas/`).  Any hit is
unambiguously a false positive by construction.  This is a stronger
audit than the shuffle-preserve-STY internal decoy (which uses
shuffled *human* sequence -- same AA composition).

**Results at default `max_mismatches=2`**:

| Entrapment source | n_sites | Mapping rate | Empirical FDR |
| --- | ---:| ---:| ---:|
| *M. jannaschii* (archaeon) | 62,932 | 0.151% | 1.2&times;10⁻⁴ |
| *S. solfataricus* (archaeon) | 22,184 | 0.334% | 9.5&times;10⁻⁵ |
| *H. salinarum* (archaeon) | 20,682 | 0.353% | 9.4&times;10⁻⁵ |
| *E. coli* K-12 | 181,350 | 0.283% | 6.6&times;10⁻⁴ |
| *B. subtilis* | 178,754 | 0.223% | 5.1&times;10⁻⁴ |
| *M. tuberculosis* | 104,924 | 0.294% | 4.0&times;10⁻⁴ |
| *S. aureus* | 42,970 | 0.358% | 2.0&times;10⁻⁴ |
| **hamster (positive control)** | **1,401,396** | **55.5%** | (denominator) |
| Internal target-decoy (hamster) | — | — | 4.9&times;10⁻⁵ |

**Key findings**:

- **Signal-to-noise: ~150-370&times;** real biology vs random cross-species
  collisions.
- **Archaea &lt; bacteria** for entrapment rate -- consistent with bacterial
  proteomes sharing more ancient housekeeping with eukaryotes.
- **Internal target-decoy FDR is anti-conservative** by ~2-13&times; vs
  empirical species-entrapment.  Both remain orders of magnitude below
  conventional 1% thresholds; documented honestly in the docs.

### Documentation

- `docs/modules/orthology.md` gains two new subsections:
    - "Strict species-entrapment FDR" -- the full validation table
      above.
    - "FDR calibration caveat" -- honestly explains why the internal
      decoy underestimates the empirical FDR (composition drift
      between bacterial source and shuffled-human decoy).
- Recommends manuscript-methods practice: cite the internal T-D FDR
  as the per-run number, run species-entrapment as a validation
  check (small archaeal proteomes complete in &lt; 1 minute).

### Bundled reference proteomes

Added 7 new FASTAs to `resources/fastas/`: `ecoli.fasta`,
`bacillus_subtilis.fasta`, `mycobacterium_tuberculosis.fasta`,
`staphylococcus_aureus.fasta`, `methanocaldococcus_jannaschii.fasta`,
`sulfolobus_solfataricus.fasta`, `halobacterium_salinarum.fasta`.
Each is UniProt SwissProt reviewed only.

## [0.13.0] - 2026-07-07

### Added -- orthology audit hardening

- **Gene-name-consistent tiebreak** in the primary ortholog pick.  When
  multiple human paralogs match a source window, the paralog whose gene
  symbol matches the source (case-insensitive) is preferred.  Fixes the
  hamster ``Actb`` &rarr; ``ACTA1`` (alphabetically-first) bug -- now
  correctly returns ``ACTB``.  Fall-back is SwissProt-first alphabetical.
- **Residue-class enforcement** on fuzzy matches (`require_center_sty=True`,
  default).  S/T are treated as one residue class (hydroxyl); Y is a
  separate class (aromatic).  A fuzzy hit swapping across classes is
  rejected.  Matches PhosphoSitePlus site-group conventions.  Disable via
  ``require_center_sty=False``.
- **Motif-promiscuity flag** on ``.var``: ``n_paralogs_distinct_genes``
  counts distinct human genes among the matches; ``motif_promiscuous=True``
  when > 3 distinct genes share the source window.  Warns users that the
  window is a shared motif (kinase substrate consensus, SH3-binding,
  common regulatory motif) rather than a specific ortholog.

### Validation -- comprehensive stress-test suite

Reproducible via ``scripts/orthology_audit.py``.  Results demonstrate
methodological soundness:

- **Self-mapping sanity**: 12,937 human sites &rarr; 100% exact-match, 0
  decoy wins.  Fundamental correctness confirmed.
- **Random-null**: 1,000 random ±7 windows &rarr; 0 matches at any
  ``max_mismatches`` from 0-3.  No background collisions on genuinely
  random data.
- **Hamster sensitivity curve** (500 proteins &rarr; 54,293 sites):
    - H=0 &rarr; 40.8% mapped, 0 decoys, FDR=0
    - H=1 &rarr; 59.6% mapped, 0 decoys, FDR=0
    - **H=2 (default) &rarr; 70.7% mapped, 0 decoys, FDR=0**
    - H=3 &rarr; 77.0% mapped, 2 decoys, FDR=5&times;10⁻⁵
    - H=4 &rarr; 81.2% mapped, 19 decoys, FDR=4&times;10⁻⁴
  The response curve proves target-decoy is discriminating: as
  ``max_mismatches`` grows, both target and decoy hits grow, but target
  grows much faster.  Default H=2 is at the FDR=0 boundary.
- **Cross-species graceful degradation** (H=2, 500 proteins each):
    - human self: 100.0%
    - hamster (~90 Mya): 70.7%
    - zebrafish (~450 Mya): 24.5%
    - yeast (~1 Bya negative control): 3.9%
  Mapping rate degrades gracefully with evolutionary distance -- a
  divergent species doesn't force-map, it correctly reports "mostly
  unmapped".

### Documentation

- New `docs/modules/orthology.md` documenting the algorithm, community
  precedent (PhosphoSitePlus site groups, iPTMnet, Ochoa 2020,
  Beltrao 2012), when the method is defensible vs weak, the five
  reviewer-defensibility design choices (window-is-identity,
  target-decoy, gene-name tiebreak, residue-class enforcement,
  motif-promiscuity flag), and the full validation table.
- Six methodological caveats (skipped protein-orthology verification,
  motif promiscuity handling, divergent-species behaviour, decoy
  strategy, paralog-as-biology, mapped-vs-unmapped reporting).
- Wired into `mkdocs.yml` nav under a new "Orthology" section.

### Tests

13 new unit tests covering the A1-A3 code fixes:
- `TestPickCanonical`: source-gene-consistent tiebreak (case-insensitive,
  prefers reviewed within gene hits, falls through to alphabetical when
  no gene match).
- `TestResidueClass`: S/T-vs-Y swap rejected by default, S/T swap
  allowed (both in {ST} class), class check disabled when
  ``require_center_sty=False``.
- `TestMotifPromiscuity`: flagged when > 3 distinct genes share the
  window, not flagged when paralogs are all the same gene (isoforms).

**672 tests pass** (up from 664).  ruff clean.

## [0.12.0] - 2026-07-07

### Added -- orthology Phase 2

- **Fuzzy fallback (Hamming &le; `max_mismatches`)** for `map_to_human`, via
  a pigeonhole segment index.  A window of length ``W = 2*window_size+1`` is
  partitioned into ``max_mismatches + 1`` (nearly) equal segments; any window
  differing by &le; ``max_mismatches`` residues must share at least one
  segment exactly.  Look up candidates via segment hits, Hamming-check each.
  Default ``allow_fuzzy=True``, ``max_mismatches=2``.

  On real CHO data (1,000 hamster proteins &rarr; 105,484 sites):
  - Exact-only: 42,303 mapped (40.1%)
  - Fuzzy H&le;2: **73,044 mapped (69.2%)** -- +30,741 sites recovered
  - Overhead: ~5 s vs exact-only, all-inclusive

- **Per-site q-values** (`.var["mapping_qvalue"]`) via proteomics-style
  target-decoy ranking: for each site, determine the "winner" (target hit vs
  best decoy hit); rank all wins by score (fewer mismatches = better);
  q at rank `i` = cumulative decoy wins / cumulative target wins, with
  monotone-non-decreasing envelope walking down the ranks (Storey-Tibshirani
  q-value convention).  Sites with no target and no decoy hit get NaN.

- **`fdr_threshold` filter** (default 0.01).  Sites whose q-value exceeds
  the threshold are demoted to ``mapping_source="below_fdr"`` -- the human
  annotation columns are cleared, but the raw ``kinase_sequence`` and
  ``mapping_qvalue`` are retained for inspection.  Pass ``None`` to disable
  filtering.

- **Decoy-won demotion**.  Sites where the best decoy hit has fewer
  mismatches than the best target hit are demoted to
  ``mapping_source="decoy_won"``.  These are spurious ortholog assignments
  by definition -- the shuffled human proteome literally fits the source
  window better than the real one -- and would inflate false positives if
  reported.

- **New `.var` columns**: ``mismatches`` (0 for exact match, 1-2 for
  fuzzy, -1 for unmapped/decoy-won/below-fdr) and ``mapping_qvalue``.
  New ``mapping_source`` values: ``"approximate"``, ``"below_fdr"``,
  ``"decoy_won"``.

- **Provenance stats** now include ``n_exact_hits``, ``n_fuzzy_hits``,
  ``n_below_fdr``, ``n_mapped_after_fdr``, ``max_mismatches``,
  ``fdr_threshold``.  Old ``n_target_hits`` / ``n_decoy_hits`` renamed to
  ``n_target_wins`` / ``n_decoy_wins`` (target-decoy semantics rather than
  raw hit counts).

- **Gold-standard iron-law site set** at
  ``test_data/orthology/gold_standard_sites.tsv``.  32 canonical
  mammalian phospho sites (kinase activation loops, receptor
  autophosphorylation, cell-cycle regulatory, translation-control)
  derived from bundled mouse/rat FASTAs against bundled human.
  Covers 26 exact-match cases, 4 1-mismatch cases, 2 3-mismatch cases.

- **Gold-standard regression tests** (4 new tests in
  `TestGoldStandardSites`) that require:
    - All 0-mismatch sites map to the expected human ortholog (either as
      primary mapping or as a paralog side-table entry for ambiguous cases
      like Mapk1/Mapk3 sharing an activation-loop window).
    - Fuzzy-tier (1-2 mismatch) sites are mapped when fuzzy is on.
    - 3+ mismatch sites are correctly held below the default
      ``max_mismatches=2`` cap.
    - Overall recall on mappable (mm &le; 2) sites &ge; 85%.

### Changed

- `resolve_orthology_settings` now validates `allow_fuzzy`,
  `max_mismatches`, and `fdr_threshold`; unknown / out-of-range values
  raise ``ValueError``.
- Log line on completion reports exact + fuzzy counts + demoted counts +
  global FDR estimate.

## [0.11.0] - 2026-07-07

### Added

- **New top-level subpackage `alphaphos.orthology`** for cross-species
  phosphosite ortholog mapping to human.  Motivated by CHO / mouse / rat
  phosphoproteomics: KSEA, OmniPath, PhosphoSitePlus, and Reactome are all
  human-centric, so non-human data cannot run downstream without site-level
  ortholog assignment.
- **`ap.orthology.map_to_human(adata, source_fasta=None, human_fasta=None, ...)`**
  -- window-based site ortholog mapping using the `±window_size` sequence
  context around each phospho site as the identity check.  Same principle
  PhosphoSitePlus uses for its cross-species site groups
  (Hornbeck et al. 2012 *Nucleic Acids Res* 40:D261) and iPTMnet (Huang et
  al. 2018), applied here as a FOSS-reproducible pipeline with the human
  proteome as the target index.

  On CHO source data, this simultaneously answers "which human gene does
  this phospho site correspond to?" and "what's its human position?"
  without requiring a separate protein-level ortholog resolution step --
  the window IS the identity.

- **Target-decoy FDR estimation** built in.  A shuffle-preserving-STY decoy
  index is built alongside the target index (same length, same phospho-
  acceptor density, but scrambled AA composition per protein).  Adapted
  from Elias & Gygi 2007 to sequence-window matching.  Global FDR estimate
  = `n_decoy_hits / n_target_hits`.  On real CHO data (1,000 hamster
  proteins &rarr; 105k sites), global FDR = 7&times;10⁻⁵ (3 decoy hits vs
  42,303 target hits).

- **Paralog handling.**  When a source window matches multiple human
  proteins (e.g. actin family sites &rarr; ACTA1/2/B/G1/G2/..., ~12
  paralogs), all matches are recorded in a side table at
  `adata.uns["orthology"]["paralogs"]`, the primary `.var["human_uniprot"]`
  is set to the SwissProt-preferred canonical match, and
  `.var["ortholog_ambiguous"]` = `True`.

- **Provenance columns on `.var`**: `human_gene`, `human_uniprot`,
  `human_site` (e.g. "S862"), `human_site_key` ("P31749_S862" --
  OmniPath-consumable), `site_conserved` (bool), `ortholog_ambiguous`
  (bool), `mapping_source` (`"exact_match"` / `"unmapped"`), `n_paralogs`.

- **Parquet-backed cache** for the human window index at
  `~/.alphaphos/orthology/`, keyed on `sha256(human_fasta)[:12]` + window
  size + decoy seed.  First run builds the index (~10s for full human
  SwissProt); subsequent runs load in <1s.

- **Bundled reference proteomes** in `resources/fastas/`: human, mouse,
  rat, chinese_hamster, yeast, zebrafish -- covers well-conserved
  mammalian (mouse/rat), the CHO use case (hamster), and divergent
  controls (yeast for negative case, zebrafish for edge-of-conservation
  testing).

### Validated on real data

- **1,000 hamster proteins &rarr; 105,484 ±7 STY windows tested against the
  bundled human proteome (20,597 entries, 1.8M target windows):**
  - Exact-match mapping rate: **40%** (42,303 sites mapped)
  - Ambiguous (paralogs): 2.6% (2,784 sites, 6,929 paralog rows in side
    table)
  - Decoy hits: **3** (global FDR 7&times;10⁻⁵)
  - Biology cross-checks: FICD sites map to human FICD with consistent
    N-term offset; β-actin (Actb) sites correctly ambiguous across the
    actin family; RhoA to small-GTPase family; GATA3 sites primary +
    GATA1/2/4/5/6 paralogs.
- The 60% unmapped is expected on exact matching only -- fuzzy fallback
  (Hamming &le; 2) lands in Phase 2 alongside per-site q-values (currently
  only a global FDR is emitted).

### Scope for v1

Phase 1 (this release) is exact-match only with global FDR.  Phase 2
brings:
1. Fuzzy fallback for the ~60% unmapped tail (Hamming &le; 2 across
   the flanking window).
2. Per-site q-values (requires graded scores, i.e. fuzzy).
3. Ships gold-standard test set of well-known conserved phosphosites
   for regression testing.

### Tests

25 unit tests covering FASTA parsing (both `sp|` and `tr|` prefixes,
multiline sequences, missing GN fallback), S/T/Y window extraction with
edge-truncation, decoy shuffle correctness (preserves STY positions +
AA composition), settings validation, end-to-end mapping on synthetic
FASTAs, paralog ambiguity + SwissProt preference, cache round-trip, and
FDR sanity on random source windows.

## [0.10.3] - 2026-07-07

### Documentation

- **`collapse_precursors.md` gains a "Reporting best practices" section.**
  Motivated by a redundancy audit on the EGF walkthrough: of the raw
  5,524 significant precursors reported by the precursor path, only
  4,199 collapse to unique alphaPhos sites (25% inflation from charge /
  multiplicity / missed-cleavage variants).  The section spells out
  the recommended reporting pattern (aggregate to unique sites before
  quoting counts, use ``aggregate_to_site_level``), gives the exact
  code snippet + Methods-section language, and explains why raw
  precursor counts overstate independence under BH-FDR.
- The "Validated on real EGF data" section is expanded with the
  redundancy audit table + a counter-intuitive negative finding: on the
  EGF dataset, relaxed site-level (``global_max`` + ``cutoff=0.5``)
  recovers only 41 additional hits over strict site-level.  Per-run
  masking is NOT the main driver of the site-vs-precursor gap here --
  it's site-level's ``Protein|Gene|Site|Mult`` key baking multiplicity
  into the feature identity.
- The "Downstream compatibility" section cross-links to the new
  best-practices section so users see the reporting guidance before
  running anything.

## [0.10.2] - 2026-07-07

### Added

- **`alphaphos.aggregate_to_site_level(precursor_result, site_view, ...)`**
  -- new helper that collapses a precursor-indexed diff-exp DataFrame to
  a site-indexed one, so the KSEA hand-off from a precursor-level
  pipeline is one call.  Aggregates via ``max_abs`` (default),
  ``mean``, or ``first`` for the effect stat; ``min`` or ``mean`` for
  the FDR.  Adds an ``n_precursors`` column noting how many precursors
  were collapsed at each site.  Raises when nothing survives the
  bridge (bug-shaped-empty guard).

### Fixed

- **`pathway_enrichment` and `pathway_gsea` now accept BOTH alphaPhos
  key formats.**  The previous implementation ran the strict site-key
  regex ``Protein|Gene|<AA><pos>|M<mult>`` in ``_keys_to_genes``, so
  precursor keys ``Protein|Gene|Peptide|Charge|Mods`` would fail with
  "No parseable alphaPhos keys".  Replaced with a permissive
  pipe-split -- gene is field 1 in both formats -- so precursor-level
  ``diff_exp_limma`` output flows straight into either pathway module
  with zero user-side conversion.  Zero-break for existing site-level
  callers.

### Validated on real EGF data (0.10.2 EGF benchmark, 6 samples, 619k PSMs)

The precursor path is now drop-in compatible with the full downstream
stack.  On the same input:

| stage | site-level | precursor-level (default) |
| --- | --- | --- |
| initial features | 34,227 | 39,323 (2,321 dropped by classI 0.75) |
| after completeness filter (2/3 each) | 15,186 | **38,170** |
| significant at FDR<0.05 | 2,057 | **5,524** (3,932 up / 1,592 down) |
| top KEGG (ORA, up) | ErbB signaling FDR 6.2e-04 | **ErbB signaling FDR 2.0e-06** |
| KSEA top-5 up (via bridge + aggregate) | -- | **EGF, MAPKAPK2, LCK, BRAF, KSR1** |

Site-level's completeness filter drops 55% of features; precursor-level
drops 3%.  Confirms the "abundance-biased culling" pattern the
rationale doc predicted.

### Documentation

- ``docs/modules/preprocess/collapse_precursors.md`` gains a
  "Downstream compatibility" table, an ``aggregate_to_site_level``
  section, and a real-EGF validation table.
- Full end-to-end example now shows both the pathway path (works on
  precursor keys directly) and the KSEA path (bridge + aggregate +
  kinase_activity).

### Tests

- 16 new tests: 13 covering ``aggregate_to_site_level`` (all three
  ``stat_agg`` values, both ``fdr_agg`` values, ``fdr_col=None`` skip,
  ``n_precursors`` column, unique index, drop-no-site, four error
  paths) and 3 covering the permissive gene-extraction in the two
  pathway modules.

## [0.10.1] - 2026-07-03

### Fixed / added

- **`collapse_precursors` now applies a Class I gate by default**
  (`classI_cutoff=0.75`). Precursors whose PEAK localization probability
  across all PSM rows never reached the cutoff are dropped. This is the
  natural analog of the site-level ``localization_strategy="global_max"``
  rule at precursor granularity: a phospho precursor confidently
  localized in ANY run passes; one that was never confident anywhere is
  dropped. Prevents the "keep all phosphoprecursors including
  unlocalized garbage" trap of the initial v0.10.0 release.

  - **Non-phospho precursors bypass the gate** (when
    ``phospho_only=False``) since localization confidence is not a
    meaningful concept for them.
  - **NaN best-loc** (no parseable loc string anywhere) counts as "below
    the cutoff" and is dropped.
  - Comparison is ``>=`` so a precursor exactly at the cutoff is kept.
  - Pass ``classI_cutoff=None`` to disable the gate entirely -- the
    rationale-doc fallback for datasets where the localization metric is
    known unreliable.
  - Validation: ``classI_cutoff`` requires ``annotate_localization=True``
    (no loc info to gate on otherwise). Out-of-range or non-numeric
    values raise ``ValueError``.
  - Provenance: ``adata.uns["alphaphos"]["stats"]`` gains
    ``n_dropped_classI`` and ``classI_cutoff`` for reproducibility.
  - If EVERY precursor gets gated out, ``collapse_precursors`` raises
    with a helpful message pointing at lowering or disabling the gate.

- 9 new tests locking the gate behaviour: default cutoff drops low-loc
  precursors, ``None`` disables, lower cutoffs keep more, boundary is
  inclusive, non-phospho precursors bypass, the raise-on-empty behaviour,
  and the three validation paths (out-of-range, bool coerced-in, missing
  annotate_localization).

### Documentation

- `docs/modules/preprocess/collapse_precursors.md` parameter table now
  documents ``classI_cutoff``; the "design goals" section replaces the
  "no classI_cutoff" line with a precise statement of how the gate
  differs from site-level per-cell masking.

## [0.10.0] - 2026-07-03

### Added

- **`alphaphos.preprocess.collapse_precursors`** -- new precursor-level
  collapse, sibling of `collapse_sites`. Quantifies each identified
  precursor (peptide sequence + charge + modifications) as one feature
  per sample, without residue attribution and without
  localization-probability masking. Trades site-level resolution for a
  more complete, less-punctured quantification matrix -- the right
  choice when the primary question is detection / differential and
  localization is unreliable on low-abundance features (e.g. RTK
  activation loops).

  Motivating case (documented in
  `D:/Projects/miniBinders/CHO_TAB2_H2F/docs/peptide_level_collapse_rationale.md`):
  the TRKA activation-loop precursor `DIYSTDYYR` (pY680), detected in
  56/60 runs at 99.9% localization on Y680, was still culled by
  site-level masking because per-run localization was inconsistent.
  Precursor-level collapse keeps this feature.

  Public API:
    - `ap.collapse_precursors(psm_df, condition_df=..., advanced=...)`
      returns an `AnnData` shape `(n_samples, n_precursors)` matching
      the standard alphaPhos contract (`.layers["intensity_log2"]`,
      `.obs.condition`, `.uns["alphaphos"]`) so `filter_by_completeness`
      / `impute_hybrid` / `batch_correct_combat` / `diff_exp_limma` all
      work unchanged.
    - `.var.index` = alphaPhos precursor key
      ``Protein|Gene|Peptide|Charge|Mods``.
    - `.var` columns include `peptide_sequence`, `charge`, `mods`,
      `n_phospho`, `peptide_start`, `best_localization_prob`,
      `best_localization_pos_peptide`,
      `best_localization_pos_protein` -- localization is annotation
      only, **never** used for filtering.
    - `DEFAULT_PRECURSOR_COLLAPSE_SETTINGS` +
      `resolve_precursor_settings` mirror the settings-validation
      pattern from `collapse_sites`.  Simpler surface -- no
      `localization_strategy`, `classI_cutoff`, or `top_n_attribution`
      knobs.  Adds `phospho_only` (drop non-phospho precursors,
      default `True`) and `annotate_localization` (extract loc info
      for `.var`, default `True`).

- **`alphaphos.precursor_to_site_view`** -- bridge that maps each
  precursor to its best-guess alphaPhos site key
  ``Protein|Gene|<AA><absolute_pos>|M<n_phospho>`` for hand-off to
  KSEA / pathway analyses that need residue attribution. Not a
  re-collapse -- annotation only.  Configurable
  `require_localization` threshold (default 0.75); precursors below
  the threshold get `site_key = NaN` and stay in the AnnData.
  Handles the peptide-local &rarr; protein-absolute position
  arithmetic (``peptide_start + peptide_pos - 1``).

### Documentation

- New `docs/modules/preprocess/collapse_precursors.md` with the full
  parameter table, output schema, worked example, and "when to use
  precursor-level over site-level" guidance.
- `docs/modules/preprocess/index.md` and README module table updated to
  list both collapse variants side-by-side.
- `mkdocs.yml` nav updated.

### Scope

- Spectronaut only for v1.  DIA-NN and FragPipe precursor collapse
  will land in a follow-up.
- 31 new tests covering settings validation, PSM parsing, key
  construction, end-to-end AnnData contract, aggregation modes,
  localization annotation, noise-floor filter, the phospho-only
  filter, and the bridge (including a TRKA-style rescue scenario
  that reproduces the motivating rationale).

## [0.9.2] - 2026-07-03

### Fixed

- **`diff_exp_limma` crashed with `SyntaxError` on condition or covariate
  level names that aren't valid Python identifiers** (e.g. `EGF+` / `EGF-`,
  `1uM` / `10uM`, `KO/WT`, names with spaces or dots). `inmoose.limma.makeContrasts`
  evaluates the contrast string via `eval()`, so `+`, `-`, `.`, `/`, spaces
  and leading digits blew up parsing.

  The fix sanitises non-identifier characters internally (replace with `_`,
  prepend `_` for digit-starts, disambiguate collisions like
  `EGF+`/`EGF-` &rarr; `EGF_` / `EGF__2` by numeric suffix) before values reach
  patsy + inmoose. Sanitisation is a bijective, collision-safe
  implementation detail; the user's original labels round-trip through
  `result.attrs["treatment"]`, `["control"]`, `["contrast_direction"]`,
  and `["contrast_string"]`.

  12 new tests cover the user's exact `EGF+`/`EGF-` case plus `1uM` (digit
  start), spaces (`"not treated"`), slashes (`KO/WT`), collision handling,
  covariate-level sanitisation, sign-convention preservation, and direct
  tests of the sanitiser helpers.

## [0.9.1] - 2026-07-03

### Fixed

- **`impute_hybrid`, `impute_knn_site_based`, `batch_correct_combat` now
  always return the AnnData** -- previously they returned `None` when
  `copy=False` (the default), which silently destroyed the reference on
  `adata = ap.impute_hybrid(adata)`. Non-breaking: existing
  `ap.impute_hybrid(adata)` calls still work; the fix removes the
  footgun for anyone who assigns the return.

  In-place semantics are unchanged (`copy=False` still mutates the input);
  the object returned is now the same AnnData that was mutated (with
  `copy=True`, still a fresh copy). `impute_hybrid(..., return_audit=True)`
  now returns `(adata, audit)` instead of `(None, audit)` when
  `copy=False`.

  Both usage patterns are safe:

  ```python
  ap.impute_hybrid(adata)               # in-place, return ignored
  adata = ap.impute_hybrid(adata)       # equivalent, same object
  new_ad = ap.impute_hybrid(adata, copy=True)   # fresh copy
  ```

  Type hints updated to `-> ad.AnnData` (no more `| None`). Docstrings,
  module docs (`docs/modules/preprocess/imputation.md`,
  `.../batch_correct.md`, `.../index.md`), the EGF walkthrough
  (`.py` + `.ipynb`), and the README quickstart all updated to use the
  assignment pattern by default.

- 11 new unit tests locking the return-contract into place across the
  three functions.

## [0.9.0] - 2026-07-03

### Added

- **`alphaphos.enrichment.pathway_gsea` submodule** -- third
  inhabitant of the elevated `alphaphos.enrichment` namespace.
  Sibling to `pathway` (ORA); same Enrichr libraries, rank-based
  statistics instead of threshold-based.
- **`alphaphos.enrichment.pathway_gsea(diff_exp_result, ...)`** --
  classical Subramanian 2005 preranked GSEA on the same limma output
  KSEA and pathway_enrichment consume. Wraps `gseapy.prerank`
  (permutation-based FDR). Returns a tidy DataFrame with columns
  `library, term, es, nes, p_value, fdr, size, leading_edge, direction`
  sorted by FDR within each library, with leading-edge genes exposed
  as a semicolon-joined string. Provenance stamped on
  `.attrs["provenance"]` (method, stat_col, site_to_gene_agg,
  n_permutations, seed, gseapy version, collapse-stats).
- **Configurable site-to-gene collapse** -- the phospho-specific piece:
    - `site_to_gene_agg="max_abs"` (default) keeps the site with the
      largest `|log2fc|` per gene and retains its signed value.
      Captures peak regulation without averaging away opposing sites.
    - `site_to_gene_agg="top_significant"` keeps the site with the
      lowest per-site FDR per gene. Prioritises statistical evidence
      over effect magnitude.
- **No background parameter** -- unlike ORA, GSEA's null is built by
  permuting set membership; the ranked list itself is the universe.
  Simpler API by design.
- **Per-library isolation** -- each Enrichr library is called
  independently, so a single flaky/missing library (network hiccup,
  404) doesn't kill the whole run. Failures are logged as warnings.

### Validated on real data

- On the EGF walkthrough result (15,185 sites collapsed to 4,048
  ranked genes via `max_abs`), pathway_gsea recovers the
  coherent-motion signature of EGF stimulation with 1000 permutations:
    - **KEGG** at FDR < 5e-03: **GnRH signaling** (NES +2.00),
      **Relaxin signaling** (NES +2.00), **TNF signaling** (NES +1.98),
      **Prolactin signaling** (NES +2.01) -- all RTK/MAPK-convergent
      pathways.
    - **Reactome** top hits: **Signaling By ERBB4** (NES +1.82),
      **PI5P/PP2A/IER3 Regulate PI3K/AKT Signaling** (NES +1.76),
      **Constitutive Signaling By Aberrant PI3K In Cancer**,
      **Signaling By Insulin Receptor** -- textbook EGF/RTK biology.
- Complements the ORA path: pathway_enrichment surfaces
  ErbB/MAPK/Insulin as top-ORA hits (threshold-based), while
  pathway_gsea additionally surfaces coherent-motion pathways
  (GnRH/Relaxin/TNF signaling) that don't cross the ORA hit
  threshold but move as a set.
- 24 tests: 22 mocked-gseapy unit tests (schema, per-library
  isolation, both collapse strategies with known ground truth,
  NaN handling, error paths, provenance) plus 2 real-Enrichr-API
  integration tests.

## [0.8.0] - 2026-07-03

### Added

- **`alphaphos.enrichment.pathway` submodule** -- second inhabitant of
  the elevated `alphaphos.enrichment` namespace.
- **`alphaphos.enrichment.pathway_enrichment(diff_exp_result, ...)`** --
  gene-level pathway ORA on significant phosphosites. Splits up- vs
  down-regulated hits by default (`direction="split"`), extracts gene
  symbols from alphaPhos `Protein|Gene|Site|Mult` keys, and runs
  hypergeometric enrichment against the Enrichr gene-set libraries via
  `gseapy` (Fang et al. 2023). Returns a tidy DataFrame with columns
  `direction, library, term, overlap, p_value, fdr, odds_ratio,
  combined_score, genes, n_foreground, n_background` sorted by FDR
  within each direction+library slice. Provenance stamped on
  `.attrs["provenance"]`.
- **Rigorous background handling** -- the scientifically-critical piece:
    - `background="phosphoproteome"` (default) uses every parseable
      gene in `diff_exp_result.index` (all tested sites); this is the
      right choice when no proteome data is available.
    - `background=[genes...]` or `background=<DataFrame>` accepts a
      caller-supplied list, e.g. proteome-identified genes, which is
      the rigorous choice when it is available.
    - `background="genome"` is a deliberate opt-in and emits a
      `UserWarning` -- genome-wide background inflates enrichment for
      a phospho experiment because the detection universe is much
      smaller than the genome.
- **Default library set** for human: GO_Biological_Process_2023,
  GO_Molecular_Function_2023, GO_Cellular_Component_2023,
  KEGG_2021_Human, Reactome_2022, MSigDB_Hallmark_2020 (KEGG_2019_Mouse
  for mouse). Anything Enrichr hosts is fair game via
  `libraries=[...]`.
- **New `[enrichment]` optional-extra** bundling `gseapy>=1.1`,
  `decoupler>=2.0`, `omnipath>=1.0` so the whole enrichment stack
  installs with `pip install 'alphaphos[enrichment]'`. Import is
  guarded; missing gseapy raises a clear `ImportError` pointing at
  the extra.

### Validated on real data

- On the EGF walkthrough result (15,186 sites; 1,255 up + 567 down at
  FDR 5%; 4,048 phosphoproteome background genes) the up-regulated set
  cleanly recovers the textbook EGF response:
    - **KEGG**: ErbB signaling pathway (FDR 6.2e-04), Insulin signaling,
      VEGF signaling, MAPK signaling pathway (all < 5% FDR).
    - **Hallmark**: PI3K/AKT/mTOR Signaling (FDR 3.0e-02).
    - **Reactome**: NTRK signaling, AP-1 transcription-factor activation.
- Down-regulated set recovers the counter-regulated small-GTPase
  signaling changes: RAC1/RHO/CDC42 GTPase cycles (Reactome, FDR
  1e-05 -- 5e-04), Regulation of Small GTPase Mediated Signal
  Transduction (GO BP, FDR 1e-02), TGF-beta Signaling (Hallmark,
  FDR 1.7e-02).
- 27 tests: 25 mocked-gseapy unit tests (schema, direction split/up/
  down/both, background resolution across all input types, gene
  extraction edge cases, empty-foreground handling, custom library
  lists, error paths) plus 2 real-Enrichr-API integration tests.

## [0.7.0] - 2026-07-02

### Added

- **`alphaphos.enrichment` elevated to a top-tier namespace**; the
  submodule `alphaphos.enrichment.ksea` is the first inhabitant.
- **`alphaphos.enrichment.kinase_activity(diff_exp_result, ...)`** --
  decoupler-py ULM (default) / MLM kinase-activity inference in one
  clean call. Auto-detects and canonicalises alphaphos
  ``Protein|Gene|Site|Mult`` keys to the OmniPath ``Protein_AApos``
  format that decoupler expects, dedups multiplicity variants by
  ``|log2fc|``, and returns a per-kinase DataFrame with
  ``score, fdr, n_substrates, direction``. Provenance
  (method, network, seed, decoupler version, n_kinases_tested) is
  stamped on ``result.attrs["provenance"]``. Wraps
  ``decoupler-py`` (Badia-i-Mompel et al. 2022 *Bioinformatics
  Advances* 2:vbac016) -- the modern replacement for the classical
  Wiredja 2017 KSEA z-score.
- **Two bundled kinase-substrate networks** + BYO:
    - ``network="omnipath"`` (default) -- fetches Enzsub via the
      ``omnipath`` package (~50k edges, community standard). Cached
      to parquet on first use.
    - ``network="ptm_db"`` -- built ad-hoc from our curated PTM
      functional database with per-edge ``curation_confidence``
      tier filtering.
    - ``network=<DataFrame>`` -- caller-supplied edge table
      validated against the decoupler schema
      (``source``, ``target``, ``weight``).
- **MLM error message steers users to a fix.** MLM's regression is
  rank-deficient on the full OmniPath network (many kinases share
  substrates). When that happens the raw ``numpy.linalg.LinAlgError``
  is caught and re-raised as a ``RuntimeError`` pointing at ULM or a
  higher-confidence network subset. MLM works cleanly on the
  high-confidence PTM-DB slice.

### Removed

- **`alphaphos.ksea` module removed entirely** (hard-cut,
  pre-alpha). Its functions are superseded by
  `alphaphos.enrichment.kinase_activity` and the network helpers in
  `alphaphos.enrichment.ksea.network`. In particular the stale
  `alphaphos_site_to_omnipath` converter (broken since the 0.1.0
  site-key format migration) is gone -- key conversion now goes
  through the current
  `alphaphos.enrichment.matching.parse_alphaphos_key`.
- `alphaphos.ksea.kinase_activity_ora` / `kinase_activity_gsea`
  removed -- redundant with the generic
  `alphaphos.enrichment.ora` / `.gsea` engines which work against any
  library including a kinase-substrate network wrapped as
  `{"kinase_substrate": build_kinase_substrate_library()}`.

### Validated on real data

- End-to-end on the EGF walkthrough result (15,186 sites, 84.2%
  matching the DB, 255 kinases scored):
    - Top-15 kinases by ULM score include **EGF, MAPKAPK2, MAP2K3,
      MAP3K8, BRAF, RAF1, JAK2, LCK, HCK, KSR1** and the
      DUSP1/4/8/16 phosphatase feedback family -- textbook EGF
      biology.
    - **GSK3B** correctly comes back as significantly down (AKT
      inhibits GSK3B downstream of EGF).
    - **MLM on the PTM-DB high-confidence subset** (~510 kinases,
      curation_confidence == "high") ranks **MAPKAPK2, EGFR, MAPK1
      (ERK2), MAP2K1 (MEK1), BRAF** in the top 10 -- the canonical
      RAS/RAF/MEK/ERK cascade.
    - Top-20 overlap between ULM on OmniPath and ULM on PTM-DB is
      14/20 kinases -- strong network-agnostic biology.
- 21 unit + integration tests exercise validation, both networks,
  synthetic recovery of known direction, auto-conversion of
  alphaphos keys, and every error path.

## [0.6.3] - 2026-07-02

### Added

- **Proteome FASTAs now committed** at ``resources/fastas/``: human
  (13.7 MB), mouse (11.7 MB), Chinese hamster / CHO (11.6 MB). Sourced
  from UniProt (CC-BY 4.0). The ``ap.add_kinase_windows`` step and the
  ``examples/egf_walkthrough`` notebook now work out of the box for any
  collaborator who clones the repo -- no extra download step.
  ``resources/fastas/*.fasta`` was removed from ``.gitignore``.
  Attribution added to the README.
- **``examples/egf_walkthrough.ipynb``** -- Jupyter notebook version of
  the walkthrough, paired with the existing ``.py`` percent-format file.

## [0.6.2] - 2026-07-02

### Added

- **End-to-end EGF walkthrough notebook** at
  ``examples/egf_walkthrough.py`` (jupytext percent format; opens as a
  Jupyter notebook and pairs with an ``.ipynb`` if you convert). Runs
  the full pipeline on the ``test_data/benchmark/EGF_diff_exp.tsv``
  Spectronaut report:
    read -> collapse -> filter -> impute -> QC dashboard ->
    kinase-window FASTA annotation -> ComBat batch correction (with a
    fake batch to show the correction) -> limma differential
    expression -> volcano plot -> Yaffe-library PWM scoring -> KSEA
    kinase-activity inference via OmniPath. Each optional-dep section
    is guarded with try/except. Verified end-to-end: top-KSEA kinases
    are the canonical EGF signature (EGF receptor, MK2, Src-family,
    JAK2, BRAF).

### Removed

- **`[r]` optional extra (rpy2)** -- dead scaffolding. No code in the
  package ever imported ``rpy2``; the ``alphaphos.enrichment`` module
  (which the extra was reserved for) is still an empty ``__init__.py``.
  Also removed the paired ``requires_r`` pytest marker and the README
  references.  If R-backed PTM-SEA is added later, the extra can come
  back at that point.

### Known limitations surfaced by the walkthrough

- **``alphaphos.ksea.alphaphos_site_to_omnipath`` is stale**: still
  expects the pre-0.1.0 ``Protein~Gene_Site_Mult`` site-key format
  (with ``~`` and ``_`` delimiters), but the current pipeline emits
  ``Protein|Gene|Site|Mult`` (with ``|``).  The notebook works around
  this by building the OmniPath-format identifier manually and passing
  ``convert_site_ids=False`` to ``kinase_activity_ulm``.  A future
  patch should update the converter to accept the new format.

## [0.6.1] - 2026-07-02

### Tests

- **Introduced a real+spiked integration-test framework** for the
  collapse module.  ``tests/data/egf_mini.tsv`` (1.2 MB filtered
  slice of the EGF benchmark, 9 real proteins, all 6 samples),
  ``tests/fixtures/synthetic_psms.py`` (a factory that emits
  Spectronaut-format PSM rows byte-identical to real exports), and
  ``tests/integration/test_collapse_spiked.py`` (31 tests covering
  M1-M4 multiplicity, mixed modifications, all three localization
  strategies, all four aggregation methods, multi-protein groups,
  weird biology, and rejected bad inputs).  These tests spike
  synthetic PSMs into the real EGF data and assert on the exact site
  keys, intensities, and multiplicities that collapse emits.
- **Pruned the unit test suite** from 454 to 396 tests (-13%).
  Consolidated near-identical tests into ``@pytest.mark.parametrize``
  matrices; removed defensive trivialities (empty/None/NaN input
  guards where the behavior is obvious); removed unit tests whose
  behavior is now covered by the spike-in integration suite. Biggest
  cuts:
    - ``test_collapse_end_to_end.py``: 27 → 14 (13 tests overlapped
      with integration).
    - ``test_collapse_aggregation.py``: 13 → 8 (the four aggregation
      dispatch tests are covered end-to-end).
    - ``test_collapse_masking.py``: 8 → 4 (the three localization
      strategies are covered end-to-end).
    - ``test_attribution.py``: 54 → 35 (parametrized loc-prob and
      precid parsers; dropped tautologies like
      ``test_result_always_sorted_ascending``).
  No test that exercised a real invariant was removed.

## [0.6.0] - 2026-07-02

### Added

- **ComBat batch-effect correction**
  (`alphaphos.preprocess.batch_correct.batch_correct_combat`, re-exported
  as `ap.batch_correct_combat`) with `DEFAULT_COMBAT_SETTINGS`. Wraps
  `inmoose.pycombat.pycombat_norm`: empirical-Bayes adjustment of
  per-site batch means and variances on the canonical
  `intensity_log2` layer. Preserves biology via `covariates=[...]`.
- **Pre-correction layer kept by default**
  (`keep_precombat=True`) -- ComBat writes to `intensity_log2` and
  copies the pre-correction values to
  `layers["intensity_log2_precombat"]`. Both are then addressable
  from downstream analysis, per AnnData conventions.
- **Provenance stamp**:
  `adata.uns["alphaphos"]["batch_correction"]` records method,
  batch column, covariates, `ref_batch`, `par_prior`, `mean_only`,
  target layer, batch sizes, and the inmoose version.
- **Double-correction guard in `diff_exp_limma`**: reads the
  provenance stamp and refuses to run when the user passes the
  same batch column as a limma covariate AND the tested layer is
  the ComBat-corrected one. Error message spells out both valid
  fixes:
    A. (statistically preferred) test the `intensity_log2_precombat`
       layer with the batch covariate;
    B. test the ComBat-corrected layer without a batch covariate
       (fine for visualisation, anti-conservative for stats).

### Validation guards
`batch_correct_combat` refuses to run when inputs would silently mislead:

- Fewer than 2 batch levels OR a batch with <2 samples (ComBat
  cannot estimate a batch effect from a singleton).
- NaN in the target layer -> pointer to
  `filter_by_completeness` + `impute_hybrid`.
- Non-log-scale data (median > `LOG_SCALE_MEDIAN_CEILING = 30`).
- Duplicate `var_names`.
- Covariate equal to the batch column (self-adjust).
- `ref_batch` that is not actually a level.
- Unknown `advanced` keys.
- Warns when any batch has fewer than 3 replicates
  (`MIN_REPLICATES_WARNING = 3`) or when a covariate level appears
  in only one batch (confounded).

### Refactored

- **`LOG_SCALE_MEDIAN_CEILING` and `MIN_REPLICATES_WARNING` hoisted
  to `alphaphos.constants`** -- shared between
  `stats.diff_exp` and `preprocess.batch_correct` rather than
  duplicated per module.

### Validated on real data
- On the EGF benchmark with an injected synthetic batch effect
  (`b1` = 4 samples, `b2` = 2 samples with a +2 log2 site-wide shift):
    - Path A (raw layer + limma batch covariate): 1,839 sig sites at
      FDR<0.05.
    - Path B (ComBat-corrected + limma, no batch covariate): 3,593
      sig sites -- strict superset of Path A (0 unique to Path A,
      1,754 extra in Path B).
  The Path-B > Path-A gap is the textbook anti-conservative-p-value
  phenomenon (ComBat drains batch variance out of the residuals,
  inflating t-stats), which is why the guard defaults to steering
  users toward Path A for statistics.

## [0.5.2] - 2026-07-02

### Fixed

- **CI green again after 0.5.0 / 0.5.1.** `patsy` was imported
  unconditionally at the top of `alphaphos/stats/diff_exp.py`, but that
  module is re-exported from ``alphaphos/__init__.py`` -- so a bare
  `import alphaphos` on a core-only install (as CI does) crashed with
  `ModuleNotFoundError: No module named 'patsy'` before any test could
  run. Same failure mode as the 0.1.1 pyarrow break. Both `patsy` and
  `inmoose.limma` are now behind a single ``try/except`` at module top
  under a `_HAS_STATS_DEPS` flag; `diff_exp_limma()` checks the flag and
  raises a clean `ImportError` pointing at `pip install alphaPhos[stats]`
  when either is missing. `tests/unit/test_stats_diff_exp.py` gets a
  module-level `skipif` on the same flag, so the file skips cleanly on
  CI rather than erroring at collection time.

## [0.5.1] - 2026-07-01

### Changed

- **`impute_hybrid` and `impute_knn_site_based` default `layer` is now
  `"intensity_log2"`** (was `None`, which meant ``.X``). This closes a
  silent-wrong-result trap: `collapse_sites` initialises both `.X` and
  `layers["intensity_log2"]` with the same values, but the two diverge
  once any layer is mutated. With the old default, calling
  `impute_hybrid(adata)` would fill `.X` while leaving the log2 layer
  full of NaN -- and `diff_exp_limma` (which defaults to
  `layer="intensity_log2"`) would then trip the NaN guard on the
  stale layer. If the NaN guard were relaxed in the future, wrong
  stats would be reported without any warning. Aligning the default
  makes the whole `filter -> impute -> diff_exp` chain read/write the
  same slot. Pass `layer=None` explicitly to keep the old behaviour.

### Validated on real data

- End-to-end pipeline verified on the EGF diff-exp benchmark (Spectronaut
  TSV, 3x withEGF vs 3x woEGF, 621k PSMs -> 34,227 collapsed sites -> 15,186
  after ``keep_strategy="each"`` at ``min_valid_frac=2/3`` -> 3,999 cells
  imputed -> 2,057 sites at FDR<0.05 with limma). Top hits include the
  canonical EGF-pathway substrates (MAPK7/ERK5 activation loop
  T733/S731, EP300, DAB2, WIPF1, RSK1 hydrophobic-motif S732). Site
  positions faithfully carry Spectronaut's ``EG.ProteinPTMLocations``
  through the collapse.

## [0.5.0] - 2026-07-01

### Added

- **Two-group moderated t-test via limma**
  (`alphaphos.stats.diff_exp.diff_exp_limma`, re-exported as
  `ap.diff_exp_limma`) with `DEFAULT_STATS_SETTINGS`. Wraps
  `inmoose`'s limma port: `lmFit -> contrasts_fit -> eBayes ->
  topTable`. Returns a per-site DataFrame indexed by
  `adata.var_names` with columns
  `log2fc, se, t_stat, p_value, fdr, B, ave_expr`. The contrast
  convention (`log2fc = mean(treatment) - mean(control)`) is stamped
  on `result.attrs["contrast_direction"]` so downstream plotting code
  never has to guess the sign.
- **Batch / nuisance adjustment** via `covariates=` (list of
  `adata.obs` columns) -- design becomes `~ 0 + condition + covar_1
  + ...`. Categorical covariates are patsy-dummy-coded automatically.
- **`[stats]` optional extra** in `pyproject.toml`
  (`inmoose>=0.9.1`, `patsy>=0.5`). Core install stays lean; the
  stats module ImportErrors with a clear install hint if the extra
  is missing.

### Validation guards
`diff_exp_limma` refuses to run when the inputs would silently give
wrong results:

- **Non-log-scale input**: rejects a layer whose median exceeds
  ~30 (a linear-scale MS intensity is typically 1e6+; a log2 one is
  10-30).
- **NaN in the tested layer**: rejects and points at
  `filter_by_completeness` + `impute_hybrid`.
- **Duplicate `var_names`**: would silently misalign rows after the
  `topTable` sort; rejected upfront.
- **Log** a warning when either group has fewer than 3 replicates
  (moderated statistics still run but interpretation is fragile).

### Known
- **ANOVA / multi-contrast F-test intentionally deferred.** inmoose
  0.9.1 has a `KeyError: -2` bug in `_ebayes` when `df_prior` comes
  back as scalar `inf` (pathological homogeneous variance across
  features). Real biological data with heterogeneous per-site
  variance does not hit this, but the multi-contrast path has not
  yet been regression-tested against R limma. When
  `diff_exp_limma` does hit that path, the raw `KeyError: -2` is
  translated into a targeted `RuntimeError` explaining the cause.

## [0.4.0] - 2026-07-01

### Added

- **Site-completeness filter** (`alphaphos.preprocess.filter.filter_by_completeness`,
  re-exported as `ap.filter_by_completeness`) -- native alphaPhos filter,
  no external dep. Three group-handling strategies:
    - ``"all"`` (default; no ``group_column``): global valid-fraction filter.
    - ``"any"`` (needs ``group_column``): keeps sites passing in >=1 group
      -- preserves condition-specific sites.
    - ``"each"`` (needs ``group_column``): keeps sites passing in EVERY
      group -- strictest, safest before differential testing.
  Uses ``min_valid_frac`` (fraction of NON-NaN samples required, in ``[0, 1]``)
  rather than the older ``max_missing`` convention. Always returns a new
  ``AnnData``; input is untouched. Layer-aware: computes missingness on
  the specified layer (default ``.X``), but the drop applies to every
  layer / obsm / varm via AnnData subsetting.
- **`ap.impute_hybrid` and `ap.impute_knn_site_based` re-exported at the
  top level** (they were already in ``alphaphos.preprocess.impute``;
  now they show up in ``ap.*`` for consistency with ``ap.filter_by_completeness``).

### Changed

- **`impute.py` no longer references `alphapepttools`**. The docstring
  and the "features have no observed values" error now point at
  ``alphaphos.filter_by_completeness`` -- alphaPhos is self-contained
  for the filter -> impute path.

## [0.3.0] - 2026-07-01

### Added

- **FragPipe DIA site-abundance reader**
  (`alphaphos.io.fragpipe.read_fragpipe_sites`, re-exported as
  `ap.read_fragpipe_sites`) with `DEFAULT_FRAGPIPE_IO_SETTINGS` and
  `resolve_fragpipe_io_settings`. Consumes FragPipe's
  ``abundance_{single,multi}-site_MS{1,2}quant_{None,Norm}.tsv`` and
  returns a fully-packaged `AnnData` directly -- FragPipe already emits
  site-level matrices via IonQuant + PTM-Prophet, so we trust their
  collapse and skip our own pipeline for this engine. Same AnnData
  contract as `collapse_sites` output (canonical `Protein|Gene|Site|Mult`
  keys, `layers["intensity_log2"]`, `.var` schema with `sequence_window`
  and auto-converted `kinase_sequence`). Class-I filter on
  ``Best Localization >= 0.75`` on by default; sample-column paths
  auto-normalized to base names.
- **`alphaphos.constants`** extended with FragPipe abundance column
  constants (`FRAGPIPE_*` and `FRAGPIPE_META_COLUMNS`).

## [0.2.0] - 2026-07-01

### Added

- **DIA-NN reader** (`alphaphos.io.diann.read_psm`, re-exported as
  `ap.read_diann`) with `DEFAULT_DIANN_IO_SETTINGS` and
  `resolve_diann_io_settings`. Ports the manuscript-validated pipeline
  from `nanoPhos_env/nanoPhos_Figure3_DIANN_v00.ipynb`. Column pruning
  at read time (same pattern as `read_spectronaut`), engine-specific QC
  filter chain (`PG.Q.Value`, `Global.PG.Q.Value`, `Lib.PG.Q.Value`,
  `Quantity.Quality`, `PG.MaxLFQ.Quality`), phospho-only filter
  (`UniMod:21`), and adapter that emits Spectronaut-canonical PSM
  columns so the SAME `collapse_sites` pipeline runs on both engines.
  Requires DIA-NN >= 1.9 (needs `Protein.Sites` and
  `Site.Occupancy.Probabilities` columns).
- **`search_engine="Diann"`** is now accepted by `collapse_sites`; the
  MS2 → MS1 → auto fallback chain correctly falls to MS1 for DIA-NN
  (DIA-NN doesn't split MS1/MS2 quant the same way Spectronaut does).
- **`alphaphos.io.schemas` extended** with `REQUIRED_COLUMNS["Diann"]`,
  `OPTIONAL_COLUMNS["Diann"]`, and `QUANT_COLUMN_CANDIDATES["Diann"]`.
- **`alphaphos.constants` extended** with `DIANN_*` and
  `UNIMOD_PHOSPHO` constants so the DIA-NN column names live in the
  same single-source-of-truth as Spectronaut's.

### Fixed

- **`pyarrow` added to runtime deps**. It was silently pulled in by other
  packages in the dev env, so `import alphaphos` worked locally. On a
  fresh CI install it broke every test with `ModuleNotFoundError: No module
  named 'pyarrow'` because ``io/spectronaut.py`` now imports
  ``pyarrow.parquet`` at module top.

## [0.1.1] - 2026-07-01

Internal refactor pass to align with the coding principles in
`CLAUDE.coding.md`. No public behavior change.

### Added

- **`alphaphos.constants`** module — single source of truth for column
  names, layer keys, obs / var / uns keys, and internal working-column
  identifiers (``COL_*``, ``PTM_*``, ``VAR_*``, ``OBS_*``, ``LAYER_*``,
  ``UNS_*``). All internal modules now import from here rather than
  hardcoding strings.

### Changed

- **In-function imports lifted to module top** across
  ``io/spectronaut.py``, ``preprocess/collapse.py``, and
  ``preprocess/_collapse/site_pipeline.py``. No more deferred imports
  except in the module-level try/except guards for optional dependencies.
- **Docstrings scoped tighter** — removed caller / downstream references
  from function docstrings (e.g. "for the QC dashboard's PSM lineage
  panel"). Docstrings now describe what the function itself does and
  what it returns.
- **`io/schemas.py`** now references named column constants from
  ``alphaphos.constants`` rather than hard-coding string literals in its
  lookup tables.

### Fixed

- **`test_uns_provenance`** hardcoded the version string ``"0.0.0"``,
  which broke CI on the 0.1.0 bump. Now reads from ``ap.__version__``
  so future bumps don't re-break the test.

## [0.1.0] - 2026-07-01

The first tagged pre-release. Establishes the public API shape that
`collapse_sites` returns an `AnnData` and that all algorithmic knobs live in
`DEFAULT_*_SETTINGS` dicts overridable via an `advanced=` kwarg.

### Added

- **Functional collapse pipeline** (`alphaphos.preprocess.collapse.collapse_sites`)
  that composes 7 submodules under `preprocess/_collapse/`:
  `parsing`, `keys`, `aggregation`, `selectivity`, `site_pipeline`, `masking`,
  `output_format`. Each stage is a pure function with a proper docstring
  explaining what it does and why.
- **`DEFAULT_COLLAPSE_SETTINGS`** with `search_engine`, `quantification_level`,
  `top_n_attribution`, `cutoff`, `classI_cutoff`, `condition_threshold`,
  `collapse_level`, `aggregation_method`, `localization_strategy`,
  `noise_floor_filter`, `drop_all_nan`. Unknown keys / bad values raise
  early with helpful error messages.
- **`Protein|Gene|Site|Mult` site identifiers** (`|` delimiter throughout,
  never conflicting with gene / accession content). Short human-readable
  label (`Gene|Site|Mult`) available in `adata.var["short_key"]` with
  deterministic `#N` suffixes on collisions.
- **Per-sample phospho selectivity** computed at collapse time from raw
  PSMs and attached as `adata.obs["phospho_selectivity_pct"]`.
- **Quantification level with fallback chain**: `MS2 -> MS1 -> auto`.
  Default is `"MS2"`; if MS2 columns aren't present the reader falls back
  to MS1, then to Spectronaut's `(Settings)` column, warning the user and
  stamping the actual level used in `adata.uns["alphaphos"]["stats"]`.
- **`alphaphos.io.spectronaut.read_spectronaut`** with `DEFAULT_IO_SETTINGS`
  and `advanced=` override dict. **Column pruning at read time**: a Spectronaut
  Normal report with 30-50+ columns gets pruned to ~15 loaded, saving
  2-3x RAM on large files. `df.attrs["columns_dropped"]` reports the count.
- **`alphaphos.io.schemas`** as the single source of truth for engine-specific
  column names (`REQUIRED_COLUMNS`, `OPTIONAL_COLUMNS`, `QUANT_COLUMN_CANDIDATES`,
  `FALLBACK_CHAINS`). Adding a new engine (DIA-NN, FragPipe, PEAKS) is a
  one-file change here.
- **FASTA / kinase-window annotation** as a standalone step
  (`alphaphos.kinase.annotation.add_kinase_windows`), operating on the AnnData
  after collapse. Decoupled so non-human workflows never need to touch a FASTA.
- **QC dashboard** (`alphaphos.qc.generate_dashboard`): one-call HTML QC
  report using bokeh, with 6 sections (pipeline waterfall, sample-level QC,
  reproducibility, Class-I + contaminant, imputation diagnostics, provenance).
- **CurveCurator wrapper** for dose-response
  (`alphaphos.dose_response.fit_dose_response`).
- **Kinase activity**: Yaffe library PWM scoring (`alphaphos.kinase.library`)
  and OmniPath / decoupler-based KSEA (`alphaphos.ksea`).
- **Hybrid imputation** (`alphaphos.preprocess.impute_hybrid`): per-cell
  MAR (site-KNN) + MNAR (downshifted Gaussian) split.

### Changed

- **`collapse_sites` return type**: previously `(sites_df, loc_per_run_df)`.
  Now returns a single `AnnData` with `.X`, `layers["localization"]`, and
  full `.var` / `.obs` / `.uns` metadata populated.
- **Site key delimiter**: was `PG~Gene_S123_M1` (two delimiters), now
  `Protein|Gene|S123|M1` (single delimiter).
- **Reader responsibility narrowed**: `read_spectronaut` no longer applies
  `top_n_attribution` and no longer picks a quant column. Both moved to
  collapse where they can be tuned via `advanced=` and where a user can
  inspect the raw PSM output first.
- **CI adds `scikit-learn` to runtime deps** — was previously used by
  `impute.py` without being declared, so fresh installs failed on first
  `impute_hybrid` call.

### Removed

- **`PeptideCollapse` class** — replaced by the functional pipeline.
  Users who called `pc = PeptideCollapse(); pc.process_complete_pipeline(...)`
  migrate to `adata = collapse_sites(...)`.
- **Old flat kwargs on `read_spectronaut`**: `quant_level`,
  `top_n_attribution`, `drop_decoys`, `drop_contaminants`,
  `contaminants_fasta`, `contaminant_prefixes`, `eg_qvalue_max`,
  `pg_qvalue_max`. All migrated to the `advanced=` dict.
- **`fasta_path`, `add_kinase_sequences`, `kinase_window_size` from
  `collapse_sites`** — moved out to `add_kinase_windows` as an explicit
  downstream step.

### Fixed

- **QC dashboard rendered blank** due to `p.scatter(x=[None], y=[None])`
  triggering a null-length crash in bokeh's `FactorRange.v_synthetic`
  transform. Replaced dummy legend glyphs with proper
  `Legend`/`LegendItem` layout attached explicitly.

### Known limitations

- Only Spectronaut (`search_engine="SN"`) is fully implemented. Other
  engines (`"Diann"`, `"Fragpipe"`, `"Peaks"`) raise `NotImplementedError`
  by design — the settings key is reserved.
- No streaming reads yet; very large reports (>10 M rows) load in full.
