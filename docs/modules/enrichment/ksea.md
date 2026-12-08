# `alphaphos.enrichment.ksea`

Kinase-activity inference from site-level differential results.

[`kinase_activity`](#kinase_activity) scores a kinase by how consistently its substrate sites
move in a contrast. Positive score = activated, negative = inhibited. It tests the score
against one of two null distributions, chosen with `null=`:

| `null=` | Input | What you get |
| --- | --- | --- |
| `"relabel"` (default for an `AnnData`) | the `AnnData` and the contrast | the score with a p-value that holds: the null spread of every kinase score is measured on your data. |
| `"independent"` (the only choice for a table) | one result table of `ap.diff_exp`, or any table with a signed per-site statistic | the score and its nominal p-value. Fast; **read the scores as a ranking** (see [How far to trust the p-values](#how-far-to-trust-the-p-values)). |

The score is the same with both: `null="independent"` on the samples gives exactly the
result of the result-table route.

## Scientific basis

The score is a linear model of the site statistic on substrate membership (Badia-i-Mompel et
al. 2022), computed by alphaPhos. Two methods are available:

- **ULM** (univariate linear model, default) -- fits
  `statistic_site ~ β₀ + β₁ · is_substrate_of_kinase` over all tested sites, one kinase at a
  time; the score is the t-value of the slope, on `n_sites − 2` degrees of freedom. It is the
  linear-model form of the classical KSEA z-score (Wiredja 2017).
- **MLM** (multivariate linear model) -- fits all kinases as covariates in one regression,
  so a site shared by two kinases is credited to each only for its own part; the score is
  the t-value of a kinase's coefficient, on `n_sites − n_kinases − 1` degrees of freedom.

With `null="independent"`, `p_value` is the two-sided p of that t-value; `fdr` is
Benjamini-Hochberg over the kinases of the call, for both methods.

**Agreement with decoupler.** The ULM and MLM scores are those of `decoupler` 2.3.1
(`dc.mt.ulm`, `dc.mt.mlm`): on the EGF HeLa series with OmniPath (255 kinases) and on
synthetic networks with overlapping, signed and fractional weights, the same kinases are
scored and the scores agree to a relative 1e-12. The p-values agree to 2e-14 (MLM; decoupler floors them at 2.2e-16) and the
Benjamini-Hochberg values to 6e-8 (ULM, for which decoupler returns adjusted p-values only).
`tests/unit/test_enrichment_ksea.py::TestMatchesDecoupler` repeats the comparison where
decoupler is installed. decoupler is no longer a dependency.

### How far to trust the p-values

`null="independent"` treats the sites as independent observations. Substrates of one kinase
are not: they rise and fall together from sample to sample for reasons that have nothing to
do with the comparison, so a kinase score varies more than the model assumes -- the more so
the larger the substrate set. The nominal p-values are therefore too small.

Measured on comparisons where nothing differs (every split of the patients of one disease
group into two halves; 115 comparisons, about 130 kinases each) and in simulation (60
kinases with 5-80 substrates, within-set correlation 0-0.5; 100 relabelings as by default,
60 experiments per design -- at 4 vs 4 only 34 distinct relabelings exist and all are used,
100 experiments). All rows use ULM:

| | kinases at p < 0.05 (nominal 5 %) | comparisons with a kinase at FDR 5 % (nominal ≤ 5 %) |
| --- | --- | --- |
| **Patient cohort**: `null="independent"` | 17 % | 74 % |
| `null="relabel"` | 4.1 % | 1 % (1 of 115) |
| `null="relabel", moderate=True` | 5.4 % | 10 % |
| **Simulation 4 vs 4**: `null="independent"` | 32 % | 100 % |
| `null="relabel"` | 4.8 % | 3 % |
| `null="relabel", moderate=True` | 6.3 % | 16 % |
| **Simulation 6 vs 6**: `null="independent"` | 32 % | 100 % |
| `null="relabel"` | 5.2 % | 7 % (4 of 60) |
| `null="relabel", moderate=True` | 6.3 % | 10 % |
| **Simulation 10 vs 10**: `null="independent"` | 31 % | 100 % |
| `null="relabel"` | 5.1 % | 3 % |
| `null="relabel", moderate=True` | 5.2 % | 8 % |

With five truly responding kinases in the simulation, the share of false kinases among those
called at FDR 5 % was 69-71 % for the independent null, 2.5-4.2 % for the relabelled one and
6.1-9.5 % with `moderate=True`; the relabelled null found 19 % (4 vs 4), 27 % (6 vs 6) and
42 % (10 vs 10) of the true kinases, `moderate=True` 44 %, 41 % and 50 %.

With 50 relabelings (100 experiments per design) the relabelled null gave 5.4 % and 4.9 % of
kinases at p < 0.05 at 6 vs 6 and 10 vs 10, a hit in 5 % and 6 % of the null experiments, and
found 27 % and 39 % of the true kinases: more relabelings bring a little power in larger
designs and no change of the level.

What does not repair the independent null: a random patient block in the differential test
(the kinase level stays at 16 %), and shuffling the statistic between sites (calibrated by
construction, but it destroys exactly the correlation that causes the problem).

Every row of the table is reproduced by `docs/benchmark/calibration_benchmark.py`:
`kinase-sim` for the simulations, `null-splits --network` for a cohort of your own (local
files only). The cohort rows use the site t-statistics and relabel whole patients; with
`stat_col="log2fc"` or a random patient block the independent null gave 16 % and 73-84 %.

## `kinase_activity`

```python
ap.enrichment.kinase_activity(
    data: pd.DataFrame | ad.AnnData,
    *,
    null: Literal["relabel", "independent"] | None = None,   # relabel for AnnData, independent for a table
    method: Literal["ulm", "mlm"] = "ulm",
    stat_col: str = "t_stat",
    network: str | pd.DataFrame = "omnipath",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    cache_path: str | Path | None = None,
    # result table only
    key_column: str | None = None,
    # AnnData only: the differential test, as in ap.diff_exp
    condition_column: str | None = None,
    contrast: tuple[str, str] | None = None,       # (treatment, control)
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    layer: str | None = "intensity_log2",
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    # null="relabel" only
    unit_column: str | None = None,
    n_permutations: int = 100,
    moderate: bool = False,
    seed: int = 0,
) -> pd.DataFrame
```

### Input

**A result table** (`null="independent"`): one table of `ap.diff_exp` (or one table of its
dict output for several contrasts), or any table with a signed per-site statistic (e.g. PCA
loadings), indexed by alphaPhos site keys `Protein|Gene|Site|Mult` or by `Protein_AApos` ids.
Site keys are auto-canonicalised to OmniPath's `Protein_AApos` format. Arguments that need
the samples (`condition_column`, `contrast`, `covariates`, `block_column`, `unit_column`,
`moderate`, `null="relabel"`) raise.

**The samples** (`null="relabel"` by default, or `"independent"`): an `AnnData`, samples x
sites, with log2 intensities in `layer`, plus `condition_column` and one
`contrast=(treatment, control)`. Only the samples of these two levels are used. The
differential test is that of [`diff_exp`](../stats/index.md#diff_exp) with the same
arguments.

If several keys map to one site (multiplicity variants), the one with the largest
`|statistic|` is kept (on an exact tie, the positive one). Rows without a statistic -- sites
that were not tested -- are left out. The universe of the regression is the tested sites;
`provenance["n_sites_tested"]` and `["n_sites_used"]` count them. A table without any finite
statistic raises.

### Parameters

| Parameter | Default | What it does | Alternatives |
| --- | --- | --- | --- |
| `data` | *required* | Result table or `AnnData` (see above). | -- |
| `null` | `None` | `"relabel"` for an `AnnData`, `"independent"` for a table. | See [The relabelled null](#the-relabelled-null). |
| `method` | `"ulm"` | Statistical method. | `"mlm"` (multivariate); works with both nulls. |
| `stat_col` | `"t_stat"` | Site statistic regressed on substrate membership; weighs a site by its precision. | `"log2fc"` (effect size); with a table, any column. |
| `network` | `"omnipath"` | Kinase-substrate network. | `"ptm_db"` (our curated PTM DB) or a `pd.DataFrame` with `source`/`target` columns (BYO). |
| `min_substrates` | `5` | Minimum tested substrates per kinase. | Raise to be stricter. |
| `organism` | `"human"` | For the OmniPath fetch. | `"mouse"`, `"rat"`. Ignored for `ptm_db` / BYO. |
| `cache_path` | `None` | OmniPath fetch cache (parquet). | Any path -- first fetch writes here, later runs read from it. |
| `key_column` | `None` | Table only: column carrying site keys if not the index. | Any column name. |
| `unit_column` | `block_column` | `null="relabel"`: `obs` column of the independent experimental units (patient, animal, culture). Labels move between whole units. Without it every sample is its own unit. | -- |
| `n_permutations` | `100` | `null="relabel"`: relabelings used to measure the null spread; each costs one differential test. Fewer are used when the design has fewer distinct ones. At least 5 distinct relabelings must exist (3 vs 3 units allow 9; 2 vs 2 allow 2 and raise -- use `null="independent"` and read the scores as a ranking). More relabelings bring `df` closer to `df_units` (10 vs 10 samples, `df_units` = 18: 13 with 50, 15 with 100, 17 with 500). | -- |
| `moderate` | `False` | `null="relabel"`: borrow strength between kinases (see below). | `True` |
| `seed` | `0` | `null="relabel"`: seed of the choice of relabelings. | -- |

`fdr_method="bh"` is still accepted with a `DeprecationWarning` (BH is the only method); the
argument goes away in 0.27.

#### Network choices in detail

- **`"omnipath"`** -- Enzsub network via the `omnipath` package (community standard, ~50k
  edges after human/mouse/rat filtering). Fetched from the OmniPath web service on first
  use and cached to parquet; only the organism is sent, none of your data. Needs the
  `[enrichment]` extra for the first fetch.
- **`"ptm_db"`** -- built from the bundled 235k-site PTM DB. Can be filtered by
  `curation_confidence` tier via `load_ptm_ks_network(min_curation_confidence="high")`.
  Higher precision, lower coverage.
- **`pd.DataFrame`** (BYO) -- caller-supplied edge table. Must have `source` (kinase),
  `target` (site ID matching your index format), and optionally `weight` (defaults 1.0).
  Extra columns are preserved.

#### MLM and kinases that cannot be told apart

Kinases whose substrate sets are identical among the tested sites cannot be separated by any
method. ULM gives them the same score. MLM cannot be fitted with both in the model, so one
of them is fitted and its result is reported for each;
`provenance["identical_substrate_sets"]` lists the groups (90 groups on the EGF HeLa series
with OmniPath). A substrate set that is an exact combination of others still makes the
model singular; `kinase_activity` then raises a `RuntimeError` that says so -- use ULM, a
higher `min_substrates` or a sparser network. With `null="relabel"` the groups are decided
on the real contrast and kept for the relabelings.

### Output with `null="independent"`

A `pd.DataFrame`, one row per kinase, sorted by `p_value` ascending:

| Column | Type | Meaning |
| --- | --- | --- |
| `kinase` | str | Kinase symbol (network `source` value; gene symbol for OmniPath). |
| `score` | float | Signed activity -- t-value of the slope (ULM) or coefficient (MLM). Positive = activated, negative = inhibited. |
| `p_value` | float | Nominal two-sided p of the score. Assumes independent sites; too small on real data. |
| `fdr` | float | Benjamini-Hochberg of `p_value` over the kinases of this call. |
| `n_substrates` | int | Tested substrates of this kinase. |
| `direction` | str | `"up"` if `score >= 0` else `"down"`. |

`result.attrs["provenance"]` carries: `method`, `null`, `engine` (`"alphaphos"`), `stat_col`,
`network`, `organism`, `min_substrates`, `n_input_sites`, `n_canonicalised_sites`,
`n_sites_tested`, `n_sites_used`, `n_overlap_with_network`, `n_kinases_tested`,
`identical_substrate_sets`; when the samples were given, also the differential test.

## The relabelled null

`null="relabel"` keeps the score and replaces its reference distribution. It needs the
samples, not only a result table, because it measures how much every kinase score varies
when nothing differs between the groups:

1. run the differential test of `contrast` and score the kinases -- `score` is identical to
   `null="independent"` on that test;
2. take the residuals of the model: the data without the group and covariate effects, with
   the noise of every sample and its correlation between sites intact;
3. relabel the samples -- whole patients / animals together when `unit_column` (or
   `block_column`) names them --, repeat the differential test on the residuals and score
   the kinases again;
4. the mean square of a kinase's score over the relabelings is its null variance;
   `score / null_sd` is read against a t-distribution.

The benchmark above was run with ULM. MLM works the same way; its null spread is measured
for the joint regression.

**Degrees of freedom.** Not as many as there are relabelings. A kinase score is, to a good
approximation, a fixed weighted sum of site statistics, so testing it is a two-group
comparison of one number per sample: its null variance is learnt from the independent units
of the experiment minus the model terms (`df_units`: 10 for 6 vs 6 samples, 6 for 4 vs 4
patients). Relabelling only evaluates that variance. When all distinct relabelings are used
(small designs) the test has exactly `df_units` degrees of freedom; when they are a sample,
a little is lost (`1/df = 1/df_units + (1 − n/N)/n` for `n` of `N` relabelings). This is why
a kinase needs a large score in a small study: `provenance["score_needed_for_fdr_0.05"]` is
the `|score_calibrated|` a single responding kinase needs to reach FDR 5 % (with 60 kinases:
about 6.0 for 4 vs 4 samples, 4.8 for 6 vs 6 and 4.1 for 10 vs 10). Scores below it are a
ranking, not a finding.

**`moderate=True`** shrinks the null variances towards their trend against substrate-set
size with the empirical-Bayes model that moderates site variances, and adds the prior
degrees of freedom. It buys power in small studies and costs the guarantee: it is right when
the kinases resemble each other in how much their scores vary, and too generous to the
kinases that vary more than the rest (see the table above). A small study cannot check that
assumption, so it is off by default.

Why residuals and not the data: relabelled *data* still carry the real group difference,
mixed into both pseudo-groups. That inflates the null spread of exactly the kinases that
respond and caps their significance.

### Output with `null="relabel"`

One row per kinase, sorted by `p_value`:

| Column | Meaning |
| --- | --- |
| `kinase`, `score`, `n_substrates`, `direction` | As with `null="independent"`. |
| `null_sd` | Standard deviation of the score over the relabelings. 1 would mean the independent null is right; `null_sd²` is the factor by which correlated substrates inflate the variance of this kinase's score. |
| `null_sd_moderated` | After shrinkage with `moderate=True`; otherwise equal to `null_sd`. |
| `score_calibrated` | `score / null_sd_moderated`. |
| `df` | Degrees of freedom of the reference t-distribution. |
| `p_value`, `fdr` | From `score_calibrated`; Benjamini-Hochberg over the kinases. |
| `p_value_naive`, `fdr_naive` | What `null="independent"` gives, for comparison. |
| `n_null` | Relabelings in which the kinase could be scored. |

`result.attrs["provenance"]` records `method`, `null`, `engine`, the relabeling scheme
(`samples`, `units` or `within_units`), how many distinct relabelings exist and how many were
used, `df_units`, the within-block correlation of a random block, the prior of the
moderation, the median `null_sd`, `score_needed_for_fdr_0.05`, `identical_substrate_sets` and
the numbers of sites.

### What the relabelled null assumes

The kinase score is approximately normal when nothing differs (it is a regression slope over
many sites); the model terms describe the systematic differences between samples; and the
relabelled units are exchangeable under the null. It does not make the *network* right: a
wrong substrate list gives a well-calibrated answer to the wrong question.

## Examples

```python
import alphaphos as ap

# The samples: p-values that hold.  Two tissue samples per patient; the disease is a
# property of the patient.
kinases = ap.enrichment.kinase_activity(
    adata,
    condition_column="disease",
    contrast=("HCM", "healthy"),
    covariates=["region"],
    block_column="patient", block_model="random",   # patients are also the relabelled units
)
kinases[kinases["fdr"] < 0.05]
kinases.attrs["provenance"]["score_needed_for_fdr_0.05"]

# A result table: a ranking of kinases (ULM on OmniPath)
result = ap.diff_exp(adata, condition_column="condition", contrasts=("EGF", "ctrl"))
ranking = ap.enrichment.kinase_activity(result)
ranking.head(15)

# MLM on the high-confidence curated PTM-DB slice
net = ap.enrichment.load_ptm_ks_network(min_curation_confidence="high")
ranking_mlm = ap.enrichment.kinase_activity(result, method="mlm", network=net)
```

## `kinase_activity_calibrated` (deprecated)

`kinase_activity_calibrated(adata, condition_column=..., comparison=(t, c), ...)` is the
0.25 name of `kinase_activity(adata, null="relabel", contrast=(t, c), ...)` with ULM. It
still works, warns with a `DeprecationWarning` and will be removed in alphaPhos 0.27.

## FDR control

Benjamini-Hochberg **within a single call** across the kinases tested. To control the FDR
across several contrasts jointly, concatenate the `p_value` columns and apply BH once.
Kinases that share substrates have positively dependent scores, under which BH still
controls the FDR.

## References

- Badia-i-Mompel et al. 2022. *decoupler: ensemble of computational methods to infer
  biological activities from omics data.* Bioinformatics Advances 2:vbac016. (ULM and MLM)
- Türei et al. 2021. *Integrated intra- and intercellular signaling knowledge for
  multicellular omics analysis.* Molecular Systems Biology 17:e9923. (OmniPath)
- Wiredja et al. 2017. *The KSEA App: a web-based tool for kinase activity inference from
  quantitative phosphoproteomics.* Bioinformatics 33:3489-3491.
- Wu & Smyth 2012. *Camera: a competitive gene set test accounting for inter-gene
  correlation.* Nucleic Acids Res 40:e133. (Why correlated members invalidate set tests that
  assume independence.)
- Smyth 2004. *Linear models and empirical Bayes methods for assessing differential
  expression in microarray experiments.* Stat Appl Genet Mol Biol 3:Article3. (The variance
  model behind `moderate=True`.)
