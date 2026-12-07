# `alphaphos.stats`

Differential testing on a site-level `AnnData`: limma-style moderated t and F tests that
work on the measured values (no imputation needed), repeated-measures designs, adjustment
for the protein level, a detection ("on/off") test for sites that are present in one group
only, and the diagnostics to check that the p-values of *your* design can be trusted.

| Function | Question it answers | Backend |
| --- | --- | --- |
| [`diff_exp`](#diff_exp) | Is site *g* different between treatment and control — for one contrast or several on **one** joint fit; fixed or random block | alphaPhos linear model (complete matrix) / fit on observed values (matrix with `NaN`) |
| [`diff_exp_anova`](#diff_exp_anova) | Does the mean differ *anywhere* across K levels? (moderated F) | same |
| [`anova_hits`](#diff_exp_anova) | Split an F-test table into `(hits, background)` for ORA | -- |
| [`diff_exp_protein_adjusted`](#protein-adjustment) / [`adjust_for_protein`](#protein-adjustment) | Does the site change *beyond* its protein? | combines two fits |
| [`on_off_detection`](#onoff-detection) | Which sites are *present in one group and absent in the other*? | counts + Fisher's exact test |
| [`annotate_imputed_provenance`](#onoff-detection) | Which hits of an imputed analysis rest on imputed values? | counts |
| [`p_value_diagnostics`](#diagnostics) | Does the p-value histogram of a result look healthy? | Storey π₀ |
| [`calibration_check`](#diagnostics) | Does this test, on this design, keep its level when nothing differs? | label permutation by experimental unit |
| [`methods_text`](#methods-paragraph) | The Methods paragraph for a result table | from the table's provenance |
| [`design_matrix`](#design_matrix) | Typed `~ 0 + condition + covariates (+ block)` design with provenance | -- |

Everything runs on numpy / scipy; no optional dependency is needed. (The `[stats]` extra,
inmoose + patsy, is used by [`batch_correct_combat`](../preprocess/batch_correct.md) only.)

**Changed in 0.25.2.** `diff_exp` replaces `diff_exp_limma` (two groups) and
`diff_exp_limma_contrasts` (several contrasts); both old names still work, warn, and are
removed in 0.27. `diff_exp_limma_observed_only` was removed: see
[its replacement](#removed-diff_exp_limma_observed_only). The two-group test on a complete
matrix no longer runs on inmoose; the numbers are the same (see Validation), except `se`,
which is now the standard error of `log2fc` — the old column held inmoose's `lfcSE`, which is
limma's unscaled standard deviation `sqrt(1/n₁ + 1/n₂)`.

## Scientific basis

All tests are **moderated** (Smyth 2004): the per-site residual variance is shrunk toward a
prior estimated from all sites (`s0²`, `df0`), which stabilises inference at the
`n = 3` per condition typical for phospho. By default the prior is **intensity-dependent**
(*limma-trend*, Law 2014): `s0²` follows a natural cubic spline in the site's average
log-intensity. MS residual variance falls steeply with intensity — on the EGF HeLa series the
residual SD drops from 0.33 to 0.16 between the lowest and highest intensity quintile — so a
constant prior over-shrinks bright sites and under-shrinks dim ones.
`advanced={"trend": False}` gives the constant Smyth 2004 prior.

The design is the no-intercept parameterisation `~ 0 + condition + covariate_1 + …`, so
each condition level is one coefficient and a contrast is simply
`condition[treatment] − condition[control]`.

### Missing values: tested on what was measured

Phosphosite matrices are 30-75 % missing. A fit that needs a complete matrix forces
imputation before testing, and imputed values then enter the test as if they had been
measured. Since 0.25.1 every entry point fits each site **on the samples in which it was
observed** (`missing="observed"`, the default), as R limma does for a matrix with `NA`:

- every site has its own residual degrees of freedom (`df_residual`) and its own standard
  error; the empirical-Bayes prior is estimated from variances with unequal df;
- a site is tested for a contrast when it was observed at least `min_obs_per_group` times
  (default 2) in **both** compared groups; otherwise its statistics are `NaN` — it is *not
  tested*, not "not significant". Those sites belong to [`on_off_detection`](#onoff-detection);
- `fdr` is Benjamini-Hochberg over the tested sites;
- `n_observed_treatment` / `n_observed_control` say what each test rests on.

`missing="raise"` restores the behaviour before 0.25.1 (a matrix with `NaN` is refused). A
complete matrix gives the same numbers on both paths.

Where the fit differs from limma, on purpose:

- **Standard errors are exact for every missingness pattern.** limma's `contrasts.fit`
  reuses one correlation matrix for all features and is documented as approximate when
  values are missing and the design is not orthogonal (covariates, blocks). On a 3-group +
  batch design with ~35 % missing values its standard errors were off by more than 5 % for
  36 % of the features.
- **A contrast the observed samples cannot identify is `NaN`.** With a treatment-coded
  design limma still prints a number: when the reference group is entirely missing,
  "groupB" silently becomes the mean of B.
- **The F-test uses each feature's own covariance of the contrasts**, and with
  `partial=True` tests a feature on the levels in which it was observed (limma gives no F
  as soon as one coefficient is missing).

### Validation

*Against R limma 3.66.0.* Estimates, standard errors, residual and prior degrees of freedom,
moderated t and p-values agree to 1e-8 or better on group, covariate and block designs with
missing values, wherever limma's own numbers are exact; the within-block consensus
correlation agrees to 1e-6 (`tests/unit/test_stats_observed.py`). The reference values are stored in
`tests/data/limma_observed/` and regenerated by `docs/benchmark/limma_observed_reference.R`;
the tests need no R. The implementation is clean-room: written from the published methods,
compared with limma as a black box.

*Against inmoose's limma port* (`lmFit → contrasts_fit → eBayes → topTable`, the backend of
the two-group test up to 0.25) on the EGF HeLa series, 3 vs 3 in two batches
(`docs/benchmark/inmoose_parity_egf.py`): two inputs (sites measured in all six samples;
all sites of the imputed matrix), three designs (two groups; two groups + batch; a 4-level
condition × batch factor with two contrasts on one fit), constant and trended prior. Over
all 12 fits the largest relative difference was 0 for `log2fc` and `ave_expr`, 2e-13 for
`se` and `t_stat`, 9e-13 for `p_value`, 5e-13 for `fdr` and 6e-10 for `B`; the sites at FDR
< 5 % were the same in every fit. On the plain two-group design the prior df of this data set
is infinite (the residual variances vary no more than sampling explains); inmoose's `eBayes`
fails there with `KeyError: -2`, and its `squeezeVar` gives the same prior as alphaPhos
(prior variance to 6e-15). The unit tests repeat the comparison on synthetic 2- and 3-group
designs (`tests/unit/test_stats_moderated.py`, `test_stats_review.py`).

*Null calibration with missing values* (simulation,
`docs/benchmark/calibration_benchmark.py de-sim`): 10 × 6,000 sites whose variance falls
with intensity. The level is read from data without any difference between the groups; for
the last two columns 600 sites differ by one log2 unit. Every cell gives three analyses:
**the test on observed values (the default)** / filter, hybrid imputation, test / filter, KNN
imputation, test. "Filter" keeps the sites with at least 70 % valid values in one of the
groups, the common practice before imputation.

| Design; missing values | unchanged sites at p < 0.05 | false among the hits at FDR 5 % | true sites found (of 600) |
| --- | --- | --- | --- |
| 3 vs 3; low values lost, plus 10 % at random (34 % missing) | 4.9 / 6.0 / 6.1 % | 5.7 / 9.4 / 11.0 % | 145 / 126 / 162 |
| 4 vs 4; same | 5.0 / 5.3 / 5.8 % | 4.3 / 5.9 / 8.0 % | 240 / 196 / 232 |
| 6 vs 6; same | 5.1 / 5.5 / 5.2 % | 4.5 / 5.8 / 7.6 % | 337 / 281 / 311 |
| 10 vs 10; same | 5.1 / 5.2 / 5.0 % | 4.5 / 4.8 / 6.7 % | 428 / 349 / 388 |
| 6 vs 6; 30 % at random | 4.9 / 6.0 / 5.4 % | 4.7 / 8.4 / 8.6 % | 375 / 195 / 253 |
| 6 vs 6; 60 % at random | 4.9 / 15.2 / 11.5 % | 3.9 / 44 / 32 % | 94 / 18 / 22 |
| 3 vs 3; detection limit one log2 unit higher in one group (40 % missing) | 4.9 / 6.9 / 6.4 % | 5.4 / 10.3 / 16.9 % | 135 / 114 / 136 |
| 6 vs 6; same | 5.3 / 6.4 / 5.6 % | 4.6 / 7.2 / 11.8 % | 298 / 244 / 258 |
| 40 vs 40; same | 6.5 / 7.7 / 6.9 % | 7.8 / 12.2 / 9.3 % | 496 / 372 / 369 |

Where both groups lose values by the same rule, the test on observed values kept its level
(4.9-5.1 %) and its FDR (3.9-5.7 % at a nominal 5 %), with a third and with 60 % of the values
missing. It found more true sites than hybrid imputation in every scenario, and more than
KNN imputation except at 3 vs 3, where KNN found as many or more with 11-17 % false hits.
Filter, impute, test gave 5.0-6.1 % and 4.8-11 % false hits with a third of the values
missing, and broke down with 60 % missing at random. With `min_obs_per_group` 1 or 3, and
with the constant prior, the level of the test on observed values was 4.7-5.3 %.

When one group loses its low values earlier than the other -- a higher detection limit,
from less material or another batch -- the observed means differ although the true values
do not, and no analysis of observed or imputed values repairs that. For the test on
observed values the excess grew with the group size:
4.9 % (3 vs 3), 5.3 % (6 vs 6) and 6.5 % (40 vs 40)
of the unchanged sites at p < 0.05, and 7.8 % false hits at 40 vs 40. Check that the share
of missing values is similar in the groups before reading small effects near the detection
limit of a large cohort.

`tests/unit/test_stats_observed.py` (`TestCalibration`) pins level and FDR on one such data
set.

*Null calibration on real data* (a patient cohort with several samples per patient; every
split of the patients of one disease group into two halves: 115 comparisons in which
nothing differs):

| Analysis | sites at p < 0.05 | comparisons with FDR hits | most hits in one comparison |
| --- | --- | --- | --- |
| samples treated as independent replicates | 7.6 % | 38 % | 76 |
| one value per patient (mean of its samples) | 5.9 % | 10 % | 5 |
| **random patient block** (`block_model="random"`) | **4.2 %** | 16 % | 2 |
| *only sites observed in at least half of the samples:* | | | |
| samples as independent, observed values | 8.4 % | 43 % | 103 |
| samples as independent, hybrid imputation first | 8.0 % | 29 % | 177 |
| random patient block | 4.1 % | 15 % | 2 |

The within-patient correlation was 0.40-0.46. Counting two samples of one patient as two
replicates is what costs the level here, with or without imputation; the random block keeps
it. Neither remedy is exact in the far tail: a comparison without a difference should show
a hit at FDR 5 % in at most 5 % of the cases, and the block model did in 16 %, the
per-patient mean in 10 % -- with at most 2 and 5 sites. The same check on your own cohort
(it reads local files and sends nothing):

```bash
python docs/benchmark/calibration_benchmark.py null-splits cohort.h5ad out.json \
    --group-column disease --unit-column patient --covariate region --max-splits 1000
```

**Statistical audit** (EGF HeLa, 12,029 complete sites, 3 vs 3, 2026-09-13):

- `fdr` is Benjamini–Hochberg of `p_value` (verified against scipy and statsmodels), per
  contrast, over exactly the tested sites; 3,347 sites at p < 0.05 → 1,782 at FDR < 0.05.
- `t = log2fc / se`, `p = 2·t.sf(|t|, df0 + df_res)` two-sided, `se² = s²_mod·(1/n₁ + 1/n₂)`
  with the pooled variance shrunk toward the prior — all exact.
- Null calibration (parametric bootstrap from the real per-site variances, 10 × 12k sites):
  5.3% of p < 0.05 (Student t 5.0%, Welch 3.5%), KS D = 0.007, 0.1 false FDR-hits per 12k.
- Spike-ins (10% of sites changed): empirical FDR **0.050** at |log2FC| = 1 and 0.023 at 0.6,
  nominal 0.05; power 0.64 vs 0.42 for a Student t at effect 1.
- Impute-everything-then-test produced 1,913 hits of which 30% were imputed-driven, with twice
  the effect size and a 3:1 "up" skew.

One deliberate difference to inmoose: the **F p-value** follows limma,
`pf(F, rank(C), df_prior + df_residual)`. inmoose 0.9.1's `classifyTestsF` returns
`df2 = inf` and therefore reports the chi-square limit, which is anti-conservative
(Δp up to 0.05 on the test data).

## Conventions shared by all functions

- **Input**: `AnnData (n_samples, n_sites)`; the tested `layer` (default
  `"intensity_log2"`, `None` = `.X`) must be **log-scale** (median < 30 is enforced).
  `NaN` marks a value that was not measured; no filtering or imputation is required first.
  A sparse matrix and `±inf` are refused with a message (a sparse 0 is not a measurement).
- **Levels are compared as strings**; `contrasts=("2", "1")` works on an integer-coded
  `obs` column. Special characters (`EGF+`, `1uM`, `KO/WT`, spaces) are fine: levels are
  sanitised to identifiers internally (`x_1uM`, `KO_WT`), your original labels are what you
  get back in `result.attrs`.
- **Sign**: `log2fc = mean(treatment) − mean(control)`; positive = up in treatment.
  `result.attrs["contrast_direction"]` spells it out — cite it in Methods.
- **Covariates** (`covariates=[...]`): string / categorical columns are dummy-coded
  (reference level dropped); **float** columns enter as one continuous term; **integer or
  bool columns raise** — a batch coded `1, 2, 3` would otherwise be fit as a linear trend.
  Cast explicitly: `.astype(str)` for a factor, `.astype(float)` for a continuous covariate.
- **Guards** (all entry points): unique `var_names`; no NaN condition labels; a covariate
  perfectly confounded with the condition raises "rank-deficient"; a level compared with
  itself raises; groups with fewer than 3 samples log a warning; and the
  **double-correction guard** (below).
- **Output**: one `DataFrame` per contrast, indexed by `adata.var_names` in input order.
  Rows of sites that could not be tested are kept, with `NaN` statistics.
- **Provenance**: every table carries `attrs` with the analysis (`moderated_t` /
  `moderated_f`), the engine, design columns, group sizes, the number of features and the
  alphaPhos version; [`methods_text`](#methods-paragraph) turns them into a paragraph.
- **Imputed input is recorded.** When the tested matrix holds values that an alphaPhos
  imputer filled in (marked in `layers["is_imputed"]`, see
  [what imputation leaves behind](../preprocess/imputation.md#what-imputation-leaves-behind)),
  `attrs["imputation"]` gives the methods and the number and share of imputed values among
  the tested ones, a line is logged, and the methods paragraph states it. It is `None` when
  no tested value was imputed.

| Column | `diff_exp` | `diff_exp_anova` |
| --- | --- | --- |
| `log2fc`, `se` (standard error of `log2fc`), `t_stat` | ✓ | -- |
| `p_value`, `fdr` (BH across tested sites) | ✓ | ✓ |
| `B` (log-odds that the site changes, limma's `B`) | complete matrix, fixed or no block | -- |
| `ave_expr` (mean over the samples in the fit) | ✓ | -- |
| `df_moderated`, `prior_variance` | ✓ | ✓ |
| `df_residual` | with `NaN` or a random block | with `NaN` or a random block |
| `n_observed_treatment`, `n_observed_control` | with `NaN` or a random block | -- |
| `F`, `df_between` | -- | ✓ |
| `n_groups_observed` | -- | with `NaN` or a random block |

`df_moderated` is `NaN` on rows that were not tested.

## `diff_exp`

```python
ap.diff_exp(adata, *, condition_column, contrasts, covariates=None,
            block_column=None, block_model="fixed", block_correlation=None,
            layer="intensity_log2", joint=True, missing="observed",
            min_obs_per_group=2, advanced=None) -> pd.DataFrame | dict[str, pd.DataFrame]
```

| Parameter | Default | What it does |
| --- | --- | --- |
| `condition_column` | *required* | `.obs` column with the group label. |
| `contrasts` | *required* | `(treatment, control)` → **one table**; a list of such tuples → `{"trt_vs_ctrl": table, ...}`; a dict `{name: (treatment, control)}` → `{name: table}`. |
| `covariates` | `None` | Extra `.obs` columns for the design (see conventions). |
| `block_column`, `block_model`, `block_correlation` | `None`, `"fixed"`, `None` | Repeated measures; see below. |
| `layer` | `"intensity_log2"` | Layer to test; `"intensity_log2_precombat"` for the batch-as-covariate path after ComBat. |
| `joint` | `True` | `True`: one model over all samples and levels. `False`: each contrast on its own two groups. |
| `missing` | `"observed"` | `"observed"`: fit every site on the samples in which it was observed. `"raise"`: refuse a matrix with `NaN`. |
| `min_obs_per_group` | `2` | With missing values: observations a site needs in **both** levels of a contrast to be tested. 1 is limma's behaviour. |
| `advanced` | `None` | `trend` (bool, default **True**: limma-trend prior; `False` = constant prior); `robust` (**not implemented**; `True` raises `NotImplementedError`). Type-checked. |

```python
res = ap.diff_exp(adata, condition_column="condition", contrasts=("EGF", "ctrl"))
tested = res.dropna(subset=["p_value"])
sig = tested[tested["fdr"] < 0.05].sort_values("log2fc", key=abs, ascending=False)

# with batch adjustment
res = ap.diff_exp(adata, condition_column="condition", contrasts=("EGF", "ctrl"),
                  covariates=["batch"])          # batch must be str/categorical

# several contrasts on one fit
tables = ap.diff_exp(adata, condition_column="dose",
                     contrasts=[("10nM", "0nM"), ("100nM", "0nM")])
tables["100nM_vs_0nM"]
```

**`joint`.** With `joint=True` (default) **one** linear model is fitted over all samples and
all levels of `condition_column` (+ covariates, + block), and the EB prior (trended by
default) is fitted once and shared by every contrast. The samples of levels that are not in
a contrast still inform the residual variance, which is what limma recommends and gives
more residual degrees of freedom — more power at 3 per group. The `log2fc` is the same
either way. With `joint=False` each contrast is fitted on the samples of its two levels only
(what `diff_exp_limma` did); use it when some level is clearly more variable than the others
(another cell line, a failed batch), so that pooling its variance would be wrong. With
missing values a contrast needs `min_obs_per_group` observations in each of its two levels;
in the joint fit the variance is pooled over all levels in which the site passes.

**Old names.** `diff_exp_limma(adata, condition_column=..., comparison=(t, c))` is
`diff_exp(adata, condition_column=..., contrasts=(t, c), joint=False)`;
`diff_exp_limma_contrasts(...)` is `diff_exp(...)` and always returns a dict. Both warn
(`DeprecationWarning`) and are removed in 0.27.

### Repeated measures: `block_model`

`block_column` names the unit that was measured more than once (patient, animal, culture).
How it enters depends on where the condition varies:

| Design | Use | Why |
| --- | --- | --- |
| **Paired**: every block holds all compared conditions (before / after in the same patient) | `block_model="fixed"` (default) | One coefficient per block; the comparison is made within blocks. |
| **Condition varies between blocks**: diseased vs healthy donors, several samples per donor | `block_model="random"` | The block is a random effect. A fixed block would be confounded with the condition (the design is rank-deficient and raises). |
| Unbalanced paired designs | either; `"random"` also recovers between-block information | |

With `"random"` the within-block correlation is estimated once across all features by REML
(limma's `duplicateCorrelation`, Smyth, Michaud & Scott 2005) and every site is fitted by
generalised least squares at that correlation, on its observed samples.
`result.attrs["block_correlation"]` records it. `block_correlation=` fixes it instead (as
the `correlation` argument of limma's `lmFit`): to analyse a subset of the samples with the
correlation of the whole experiment, or to see how much a result depends on it.

Leaving the block out when the condition varies between blocks is the classic
pseudo-replication error — two samples of one patient are not two replicates. On a patient
cohort it nearly doubled the false positives (see Validation).

Two guards protect the random block from designs it cannot handle:

- **The block is determined by the model terms** (every block is its own covariate level, or
  blocks and condition levels coincide): nothing is left to estimate the correlation from.
  REML then drifts to a negative correlation and 88 % of null features came out significant
  in a simulation. This raises.
- **Fewer than 4 block-level degrees of freedom** (for example two blocks per group): the
  correlation is poorly determined and the test is mildly liberal (≈ 9 % at p < 0.05 in
  simulation). This logs a warning.

```python
# paired: before / after in the same patient
res = ap.diff_exp(
    adata, condition_column="condition",
    contrasts={"EGF5_vs_ctrl": ("EGF_5min", "ctrl"), "EGF30_vs_ctrl": ("EGF_30min", "ctrl")},
    block_column="replicate",
)
res["EGF5_vs_ctrl"].attrs["prior_df"]    # shared EB prior

# disease vs healthy, two tissue regions per patient
res = ap.diff_exp(
    adata, condition_column="disease", contrasts=("HCM", "healthy"),
    covariates=["region"], block_column="patient", block_model="random",
)
res.attrs["block_correlation"]
```

## `diff_exp_anova`

```python
ap.diff_exp_anova(adata, *, condition_column, covariates=None, layer="intensity_log2",
                  advanced=None, block_column=None, block_model="fixed",
                  block_correlation=None, missing="observed", min_obs_per_group=2,
                  partial=True) -> pd.DataFrame
```

Moderated F per site for "any level differs" across all `K` levels, adjusted for the
covariates and the block. With missing values a site is tested on the levels in which it was
observed at least `min_obs_per_group` times: with `partial=True` (default) that may be a
subset of the levels — `df_between` is then smaller for that site and `n_groups_observed`
says how many levels took part; `partial=False` tests only sites observed in every level,
which is what limma does.

The output is **unsigned**, so pair it with direction-agnostic downstream tools:

```python
anova = ap.diff_exp_anova(adata, condition_column="dose")
hits, bg = ap.anova_hits(anova, fdr_threshold=0.05)   # NaN-FDR rows dropped from both
ap.enrichment.ora(hits, bg, libraries)
ap.enrichment.pathway_enrichment(anova, direction="any", background=bg)
```

Signed methods (`gsea`, `pathway_gsea`, `kinase_activity`) need a per-site direction —
run `diff_exp` for those.

## Protein adjustment

A phosphosite can change because its protein changes. `diff_exp_protein_adjusted` answers
"does the site change beyond its protein?" from a phospho and a proteome `AnnData`
(following MSstatsPTM, Kohler et al. 2023):

```python
adjusted = ap.stats.diff_exp_protein_adjusted(
    adata_phospho, adata_protein,
    condition_column="condition", contrasts=("EGF", "ctrl"),
)   # one tuple -> one table; a list or dict -> {name: table}, as in diff_exp
adjusted["regulation_class"].value_counts()
```

It fits the same contrasts in both data sets (same covariates, block and missing-value
options) and combines them per site:

- `log2fc = log2fc_phospho − log2fc_protein`;
- `se² = se_phospho² + se_protein²`;
- degrees of freedom by Welch-Satterthwaite from the two moderated df;
- `fdr`: Benjamini-Hochberg over the sites that have a tested protein.

The two objects need the same condition levels — **not** the same samples and no run
pairing, because the two contrasts are estimated separately. (For a per-sample ratio on
matched runs see `ap.proteome.phospho_over_proteome`.)

| Column | Meaning |
| --- | --- |
| `log2fc`, `se`, `t_stat`, `p_value`, `fdr`, `df` | The protein-adjusted contrast (`NaN` where the site or its protein was not tested). |
| `log2fc_phospho`, `se_phospho`, `p_value_phospho`, `fdr_phospho` | The site as measured. |
| `log2fc_protein`, `se_protein`, `p_value_protein`, `fdr_protein`, `matched_protein` | Its protein. |
| `regulation_class` | `site_specific` (adjusted FDR < alpha: the site changes beyond its protein) · `protein_driven` (the site changes, not beyond its protein, and the protein changes in the same direction) · `unresolved` (the site changes, the adjusted change is not significant and neither is the protein: the adjustment costs power and the data do not say which it is) · `not_regulated` · `no_protein` (no tested protein to adjust by; see `fdr_phospho`) · `not_tested`. |

Sites are matched to protein rows by accession; an isoform accession (`P12345-2`) falls back
to the canonical entry when the isoform has no row of its own, and
`site_to_protein={site key: protein row}` overrides the matching. `adjust_for_protein`
combines two result tables you fitted yourself.

Read `unresolved` literally. The adjusted test adds the protein's uncertainty to the
site's, so a site can lose significance without the protein explaining it.

## On/off detection

A site that is measured in every treated sample and in no control has no fold change — and
imputing the missing group and running a t-test yields inflated fold changes and
over-confident FDR. The community convention (MSstats, Perseus present/absent) separates
**detection** from **quantification**:

```python
on_off = ap.on_off_detection(adata, condition_column="condition",
                             comparison=("EGF", "ctrl"), min_observed_per_group=3)
on_off["call"].value_counts()   # both / on_in_treatment / on_in_control / absent
on_off[on_off["detection_fdr"] < 0.05]
```

- `call == "both"` sites are quantified by the moderated t-test;
- `on_in_treatment` / `on_in_control` sites are detection events;
- `detection_p_value` is **Fisher's exact test** on detected / not detected × group, and
  `detection_fdr` its Benjamini-Hochberg adjustment over the sites detected in some but not
  all samples (a site seen in every sample or in none carries no information about
  detection; the test is conditional on the margins, so leaving those out is valid).

Small groups cannot reach significance by detection alone, and the table says so:
`provenance["min_attainable_detection_p"]` is the smallest p-value the design allows (0.1
for 3 vs 3, 0.029 for 4 vs 4, 0.0022 for 6 vs 6). With 3 vs 3 the `call` column is a
description, not a test.

Detection is counted on measured values. Cells that an imputer filled (marked in
`layers["is_imputed"]`) do not count, so the table is the same before and after an in-place
imputation; `provenance["n_imputed_values_not_counted"]` says how many were set aside.

`annotate_imputed_provenance(result, adata_pre_imputation, ...)` flags the hits of an
impute-then-test analysis that rest on imputed values (`imputed_driven`).

Detection and the test go side by side, on the same unimputed matrix:

```python
on_off = ap.on_off_detection(adata, condition_column="condition",
                             comparison=("EGF", "ctrl"), min_observed_per_group=3)
res = ap.diff_exp(adata, condition_column="condition", contrasts=("EGF", "ctrl"),
                  min_obs_per_group=3)
# res keeps every site; the untested ones (NaN p_value) are the on/off sites of `on_off`
```

## Removed: `diff_exp_limma_observed_only`

Removed in 0.25.2. It ran: on/off table → keep `call == "both"` → optionally impute that subset
(`imputer="hybrid"` / `"knn"`; `None` by default since 0.25.1) → two-group test →
`annotate_imputed_provenance`, and returned `(result, on_off)`. Without an imputer that is
the two calls above (with `joint=False` for more than two levels, to test the pair alone).

The imputing variant is not offered any more: since the test runs on the observed values,
the imputation step is not needed, and in simulation `imputer="hybrid"` (the default up to
0.25.0) did harm in both directions (`observed_only_hybrid` against `observed_only_None`,
the same sites without imputation, in the output of the simulation under
[Validation](#validation)):

- where both groups lose values by the same rule, it made the test conservative (2.8-4.8 %
  instead of 4.7-5.1 % of the unchanged sites at p < 0.05) and found 14-34 % fewer true
  sites from 4 vs 4 on, 79 % fewer with 60 % of the values missing at random;
- where one group loses its low values earlier than the other, it turned the missing
  values into a difference: at 40 vs 40, 18.5 % of the unchanged sites at p < 0.05 and 52 % of the hits false,
  against 6.6 % and 7.9 % without imputation.

To reproduce an analysis made with the imputing variant, run its steps explicitly:
`ap.on_off_detection`, keep `call == "both"`, `ap.impute_hybrid`, `ap.diff_exp`.

## Diagnostics

Two checks that cost a line each and answer "can I trust these p-values?" for the design at
hand.

```python
ap.stats.p_value_diagnostics(result)            # dict: pi0, shape, histogram, ...
```

`shape` is `"signal"` (excess of small p-values over a flat remainder — the healthy
picture), `"uniform"` (nothing detectable, no sign of a problem), `"excess_large"`
(p-values pile up towards 1: the test is conservative or mis-specified for part of the
features, and FDR estimates are unreliable) or `"too_few"` (< 100 tested features). `pi0`
is Storey's estimate of the share of true nulls.

```python
check = ap.stats.calibration_check(
    adata, condition_column="disease", comparison=("HCM", "healthy"),
    covariates=["region"], block_column="patient", block_model="random",
    n_permutations=20,
)
check.attrs["summary"]     # mean share of p < 0.05, share of relabelings with FDR hits, ...
```

`calibration_check` repeats the test with the group labels moved between the independent
units of the experiment (`unit_column`, by default `block_column`; without either, the
samples). Every relabeling is a comparison in which nothing differs by construction, so the
share of p < 0.05 should be near 5 % and FDR hits should be rare. It returns one row per
relabeling (`n_tested`, `frac_p_below_0.05`, `frac_p_below_0.01`, `n_fdr_hits`) and the
observed result for comparison. Three schemes are chosen from the data: labels move between
samples, between whole units (the condition is a property of the unit), or within units
(paired designs).

The unit matters. To see pseudo-replication, name the patients as `unit_column` and leave
the block out of the model: relabelling single samples spreads every patient over both
groups and hides the problem.

```python
# Does ignoring the patient cost the level? (yes, if the share is well above 5 %)
ap.stats.calibration_check(adata, condition_column="disease", comparison=("HCM", "healthy"),
                           unit_column="patient").attrs["summary"]["mean_frac_p_below_0.05"]
```

A real difference between the groups does not disappear when labels are permuted — it
becomes extra variance — so strong true effects make the check slightly conservative. It
detects tests that are too liberal; it does not prove that a test is exact.

## Methods paragraph

```python
print(ap.stats.methods_text(result))                    # one table or the dict of contrasts
print(ap.stats.methods_text(result, feature="protein", references=False))
```

Writes the statistical-methods paragraph from the provenance of the table(s): the model and
its covariates, the block model with the estimated within-block correlation, the
missing-value rule with the number of values concerned, the prior (trend or constant, prior
df), the multiple-testing correction, group sizes, software version, and numbered
references. It states what was done — it refuses tables that come from different analyses,
and tables whose provenance was lost (pandas drops `attrs` in some operations; call it on
the table as returned).

## `design_matrix`

```python
ap.stats.design_matrix(adata, *, condition_column, reference_level=None,
                       covariates=None, block_column=None, sample_mask=None) -> DesignMatrix
```

Builds the `~ 0 + condition + covariates + block` frame used by the clean-room path and
returns it with provenance (`condition_levels`, `reference_level`, `condition_coefficients`,
`level_sanitization`, `block_levels`). Rank-deficient designs raise. Useful for
inspecting exactly what will be fit, or for custom contrast matrices with
`alphaphos.stats.linear_model` / `alphaphos.stats.linear_model_observed`.

## Double-correct guard

If the tested layer has been ComBat-corrected on a batch column
(`adata.uns["alphaphos"]["batch_correction"]`) and the same column is passed as a
covariate, the batch effect is removed twice → anti-conservative p-values. Every entry
point raises `ValueError` in that case (also for `layer=None`, since `.X` mirrors the
corrected canonical layer) and points to the two safe options:

- **(A) preferred**: test `layer="intensity_log2_precombat"` with `covariates=[batch]`;
- **(B)**: test the corrected layer without the batch covariate.

See [`batch_correct_combat`](../preprocess/batch_correct.md#double-correct-guard).

## Known caveats

- **Values missing because they are low.** The fit on observed values is unbiased when
  missingness does not depend on the unobserved value given the model. Intensity-dependent
  censoring makes the observed mean of a partly censored group too high. When both groups
  are censored by the same rule the level was kept in simulation; when one group loses its
  low values earlier than the other, the level rises with the group size (see Validation).
  In both cases a fold change between a fully observed and a mostly censored group is
  underestimated. Treat those sites as detection results.
- **Infinite prior df.** When the residual variances vary no more than sampling explains,
  the prior df is infinite and every site is tested with the prior variance (a Gaussian
  moderated t). This happens on real data: the EGF HeLa two-group design does it. limma
  handles it the same way; inmoose 0.9.1's `eBayes` failed on it, which up to 0.25 made the
  two-group test on such data raise.
- **`robust=True` is not available** on any path (the Phipson 2016 robust prior is not
  implemented); it raises rather than silently running the plain estimator.
- **Unequal within-group variances.** limma pools the variance across groups. On the EGF
  data the stimulated group is less variable (median variance ratio 0.36). With balanced
  groups the pooled moderated t remains well calibrated (see the bootstrap above); for
  strongly unbalanced designs with unequal variances, interpret borderline hits with care.
- **One correlation for all sites.** The random block uses a single consensus correlation,
  as limma does. Sites whose own within-block correlation is much higher than the consensus
  are tested somewhat liberally, sites with a lower one conservatively.
- **Results depend on the order of samples only at the level of the optimiser**: reordering
  samples changes random-block results by at most ~3e-8.

## References

- Smyth 2004. *Linear models and empirical Bayes methods for assessing differential
  expression in microarray experiments.* Stat Appl Genet Mol Biol 3:Article3.
- Smyth, Michaud & Scott 2005. *Use of within-array replicate spots for assessing
  differential expression in microarray experiments.* Bioinformatics 21:2067–2075.
  (`duplicateCorrelation`: the consensus within-block correlation.)
- Law et al. 2014. *voom: precision weights unlock linear model analysis tools for RNA-seq
  read counts.* Genome Biol 15:R29. (limma-trend.)
- Ritchie et al. 2015. *limma powers differential expression analyses for RNA-sequencing
  and microarray studies.* Nucleic Acids Res 43:e47.
- Phipson et al. 2016. *Robust hyperparameter estimation protects against hypervariable
  genes and improves power to detect differential expression.* Ann Appl Stat 10:946–963.
- Kohler et al. 2023. *MSstatsPTM: statistical relative quantification of posttranslational
  modifications in bottom-up mass spectrometry-based proteomics.* Mol Cell Proteomics
  22:100477.
- Storey 2002. *A direct approach to false discovery rates.* J R Stat Soc B 64:479–498.
- Benjamini & Hochberg 1995. *Controlling the false discovery rate: a practical and powerful
  approach to multiple testing.* J R Stat Soc B 57:289–300.
- Behdenna et al. 2020 / inmoose — Python port of limma + ComBat; the two-group path on
  complete matrices up to 0.25, and the reference of the parity checks since.
