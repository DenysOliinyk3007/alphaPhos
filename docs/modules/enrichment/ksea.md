# `alphaphos.enrichment.ksea`

Kinase-activity inference from site-level differential results.

| Function | Input | What you get |
| --- | --- | --- |
| [`kinase_activity`](#kinase_activity) | one result table of `ap.diff_exp_limma*` | a score per kinase and its nominal p-value. Fast; **read the scores as a ranking** (see [How far to trust the p-values](#how-far-to-trust-the-p-values)). |
| [`kinase_activity_calibrated`](#kinase_activity_calibrated) | the `AnnData` and the comparison | the same score with a p-value that holds: the null spread of every kinase score is measured on your data. |

Both score a kinase by how consistently its substrate sites move in a contrast. Positive
score = activated, negative = inhibited.

## Scientific basis

The score comes from [`decoupler-py`](https://github.com/saezlab/decoupler-py)
(Badia-i-Mompel et al. 2022). Two methods are exposed:

- **ULM** (univariate linear model, default) -- fits
  `statistic_site ~ β₀ + β₁ · is_substrate_of_kinase` over all tested sites, one kinase at a
  time; the score is the t-value of the slope. It is the linear-model form of the classical
  KSEA z-score (Wiredja 2017).
- **MLM** (multivariate linear model) -- fits all kinases as covariates in one regression,
  so a site shared by two kinases is credited to each only for its own part.

`p_value` is the nominal two-sided p of that t-value; `fdr` is Benjamini-Hochberg over the
kinases of the call (computed by alphaPhos for both methods -- decoupler adjusts ULM and
returns raw p-values for MLM).

### How far to trust the p-values

ULM and MLM treat the sites as independent observations. Substrates of one kinase are not:
they rise and fall together from sample to sample for reasons that have nothing to do with
the comparison, so a kinase score varies more than the model assumes -- the more so the
larger the substrate set. The nominal p-values are therefore too small.

Measured on comparisons where nothing differs (every split of the patients of one disease
group into two halves; 115 comparisons, about 130 kinases each) and in simulation (60
kinases with 5-80 substrates, within-set correlation 0-0.5; 100 relabelings as by default,
60 experiments per design -- at 4 vs 4 only 34 distinct relabelings exist and all are used,
100 experiments):

| | kinases at p < 0.05 (nominal 5 %) | comparisons with a kinase at FDR 5 % (nominal ≤ 5 %) |
| --- | --- | --- |
| **Patient cohort**: `kinase_activity` (ULM) | 17 % | 74 % |
| `kinase_activity_calibrated` | 4.1 % | 1 % (1 of 115) |
| `kinase_activity_calibrated(moderate=True)` | 5.4 % | 10 % |
| **Simulation 4 vs 4**: `kinase_activity` | 32 % | 100 % |
| `kinase_activity_calibrated` | 4.8 % | 3 % |
| `kinase_activity_calibrated(moderate=True)` | 6.3 % | 16 % |
| **Simulation 6 vs 6**: `kinase_activity` | 32 % | 100 % |
| `kinase_activity_calibrated` | 5.2 % | 7 % (4 of 60) |
| `kinase_activity_calibrated(moderate=True)` | 6.3 % | 10 % |
| **Simulation 10 vs 10**: `kinase_activity` | 31 % | 100 % |
| `kinase_activity_calibrated` | 5.1 % | 3 % |
| `kinase_activity_calibrated(moderate=True)` | 5.2 % | 8 % |

With five truly responding kinases in the simulation, the share of false kinases among those
called at FDR 5 % was 69-71 % for the plain test, 2.5-4.2 % for the calibrated one and
6.1-9.5 % with `moderate=True`; the calibrated test found 19 % (4 vs 4), 27 % (6 vs 6) and
42 % (10 vs 10) of the true kinases, `moderate=True` 44 %, 41 % and 50 %.

With 50 relabelings (100 experiments per design) the calibrated test gave 5.4 % and 4.9 % of
kinases at p < 0.05 at 6 vs 6 and 10 vs 10, a hit in 5 % and 6 % of the null experiments, and
found 27 % and 39 % of the true kinases: more relabelings bring a little power in larger
designs and no change of the level.

What does not repair the plain test: a random patient block in the differential test (the
kinase level stays at 16 %), and shuffling the statistic between sites (calibrated by
construction, but it destroys exactly the correlation that causes the problem).

Every row of the table is reproduced by `docs/benchmark/calibration_benchmark.py`:
`kinase-sim` for the simulations, `null-splits --network` for a cohort of your own (local
files only). The cohort rows use the site t-statistics and relabel whole patients; with
`stat_col="log2fc"` or a random patient block the plain test gave 16 % and 73-84 %.

## `kinase_activity`

```python
ap.enrichment.kinase_activity(
    diff_exp_result: pd.DataFrame,
    *,
    stat_col: str = "log2fc",
    network: str | pd.DataFrame = "omnipath",
    method: Literal["ulm", "mlm"] = "ulm",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    fdr_method: str = "bh",
    seed: int = 42,
    cache_path: str | Path | None = None,
    key_column: str | None = None,
) -> pd.DataFrame
```

### Input

A `diff_exp_result` DataFrame (from `ap.diff_exp_limma` or one table of
`ap.diff_exp_limma_contrasts`) indexed by alphaPhos site keys `Protein|Gene|Site|Mult`. Site
keys are auto-canonicalised to OmniPath's `Protein_AApos` format. If several keys map to one
site (multiplicity variants), the one with the largest `|statistic|` is kept.

Rows without a statistic -- sites that were not tested -- are left out. The universe of the
regression is the tested sites; `provenance["n_sites_tested"]` and `["n_sites_used"]` count
them. A table without any finite statistic raises.

### Parameters

| Parameter | Default | What it does | Alternatives |
| --- | --- | --- | --- |
| `diff_exp_result` | *required* | Per-site result table (indexed by alphaPhos keys). | -- |
| `stat_col` | `"log2fc"` | Column carrying the signed statistic. | `"t_stat"` (moderated t) weighs a site by its precision. |
| `network` | `"omnipath"` | Kinase-substrate network. | `"ptm_db"` (our curated PTM DB) or a `pd.DataFrame` with `source`/`target` columns (BYO). |
| `method` | `"ulm"` | Statistical method. | `"mlm"` (multivariate). |
| `min_substrates` | `5` | Minimum tested substrates per kinase. | Decoupler convention; raise to be stricter. |
| `organism` | `"human"` | For the OmniPath fetch. | `"mouse"`, `"rat"`. Ignored for `ptm_db` / BYO. |
| `fdr_method` | `"bh"` | Only BH is supported. | -- (API forward-compat). |
| `seed` | `42` | Unused -- ULM / MLM are deterministic; kept for backward compatibility. | -- |
| `cache_path` | `None` | OmniPath fetch cache (parquet). | Any path -- first fetch writes here, later runs read from it. |
| `key_column` | `None` | Column carrying site keys if not the index. | Any column name. |

#### Network choices in detail

- **`"omnipath"`** -- Enzsub network via the `omnipath` package (community standard, ~50k
  edges after human/mouse/rat filtering). Fetched from the OmniPath web service on first
  use and cached to parquet; only the organism is sent, none of your data.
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
higher `min_substrates` or a sparser network.

### Output

A `pd.DataFrame`, one row per kinase, sorted by `fdr` ascending:

| Column | Type | Meaning |
| --- | --- | --- |
| `kinase` | str | Kinase symbol (network `source` value; gene symbol for OmniPath). |
| `score` | float | Signed activity -- t-value of the slope. Positive = activated, negative = inhibited. |
| `p_value` | float | Nominal two-sided p of the score. Assumes independent sites; too small on real data. |
| `fdr` | float | Benjamini-Hochberg of `p_value` over the kinases of this call. |
| `n_substrates` | int | Tested substrates of this kinase. |
| `direction` | str | `"up"` if `score >= 0` else `"down"`. |

`result.attrs["provenance"]` carries: `method`, `network`, `organism`, `min_substrates`,
`n_input_sites`, `n_canonicalised_sites`, `n_sites_tested`, `n_sites_used`,
`n_overlap_with_network`, `n_kinases_tested`, `identical_substrate_sets`, `seed`,
`decoupler_version`.

### Example

```python
import alphaphos as ap

result = ap.diff_exp_limma(adata, condition_column="condition", comparison=("EGF", "ctrl"))

# ULM on OmniPath (default): a ranking of kinases
ksea = ap.enrichment.kinase_activity(result, stat_col="t_stat")
ksea.head(15)

# MLM on the high-confidence curated PTM-DB slice
net = ap.enrichment.load_ptm_ks_network(min_curation_confidence="high")
ksea_mlm = ap.enrichment.kinase_activity(result, method="mlm", network=net)
```

## `kinase_activity_calibrated`

```python
ap.enrichment.kinase_activity_calibrated(
    adata,
    *,
    condition_column: str,
    comparison: tuple[str, str],            # (treatment, control)
    network: str | pd.DataFrame = "omnipath",
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    unit_column: str | None = None,
    stat_col: Literal["t_stat", "log2fc"] = "t_stat",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    cache_path: str | Path | None = None,
    layer: str | None = "intensity_log2",
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    n_permutations: int = 100,
    moderate: bool = False,
    seed: int = 0,
) -> pd.DataFrame
```

Keeps the ULM score and replaces its reference distribution. It needs the samples, not only
a result table, because it measures how much every kinase score varies when nothing differs
between the groups:

1. run the differential test of `comparison` (the arguments are those of
   [`diff_exp_limma_contrasts`](../stats/index.md#diff_exp_limma_contrasts)) and score the
   kinases -- `score` is identical to `kinase_activity` on that test;
2. take the residuals of the model: the data without the group and covariate effects, with
   the noise of every sample and its correlation between sites intact;
3. relabel the samples -- whole patients / animals together when `unit_column` (or
   `block_column`) names them --, repeat the differential test on the residuals and score
   the kinases again;
4. the mean square of a kinase's score over the relabelings is its null variance;
   `score / null_sd` is read against a t-distribution.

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

### Parameters specific to this function

| Parameter | Default | What it does |
| --- | --- | --- |
| `unit_column` | `block_column` | `obs` column of the independent experimental units (patient, animal, culture). Labels move between whole units. Without it every sample is its own unit. |
| `stat_col` | `"t_stat"` | Site statistic that is regressed on substrate membership; `"log2fc"` is the alternative. |
| `n_permutations` | `100` | Relabelings used to measure the null spread; each costs one differential test. Fewer are used when the design has fewer distinct ones. At least 5 distinct relabelings must exist (3 vs 3 units allow 9; 2 vs 2 allow 2 and raise). More relabelings bring `df` closer to `df_units` (10 vs 10 samples, `df_units` = 18: 13 with 50, 15 with 100, 17 with 500). |
| `moderate` | `False` | Borrow strength between kinases (see above). |
| `seed` | `0` | Seed of the choice of relabelings. |

### Output

One row per kinase, sorted by `p_value`:

| Column | Meaning |
| --- | --- |
| `kinase`, `score`, `n_substrates`, `direction` | As in `kinase_activity`. |
| `null_sd` | Standard deviation of the score over the relabelings. 1 would mean the plain test is right; `null_sd²` is the factor by which correlated substrates inflate the variance of this kinase's score. |
| `null_sd_moderated` | After shrinkage with `moderate=True`; otherwise equal to `null_sd`. |
| `score_calibrated` | `score / null_sd_moderated`. |
| `df` | Degrees of freedom of the reference t-distribution. |
| `p_value`, `fdr` | From `score_calibrated`; Benjamini-Hochberg over the kinases. |
| `p_value_naive`, `fdr_naive` | What the plain ULM test gives, for comparison. |
| `n_null` | Relabelings in which the kinase could be scored. |

`result.attrs["provenance"]` records the relabeling scheme (`samples`, `units` or
`within_units`), how many distinct relabelings exist and how many were used, `df_units`, the
within-block correlation of a random block, the prior of the moderation, the median
`null_sd`, `score_needed_for_fdr_0.05` and the numbers of sites.

### Example

```python
# Two tissue samples per patient; the disease is a property of the patient.
kinases = ap.enrichment.kinase_activity_calibrated(
    adata,
    condition_column="disease",
    comparison=("HCM", "healthy"),
    covariates=["region"],
    block_column="patient", block_model="random",   # patients are also the relabelled units
)
kinases[kinases["fdr"] < 0.05]
kinases.attrs["provenance"]["score_needed_for_fdr_0.05"]
```

### What the method assumes

The kinase score is approximately normal when nothing differs (it is a regression slope over
many sites); the model terms describe the systematic differences between samples; and the
relabelled units are exchangeable under the null. It does not make the *network* right: a
wrong substrate list gives a well-calibrated answer to the wrong question.

## FDR control

Benjamini-Hochberg **within a single call** across the kinases tested. To control the FDR
across several contrasts jointly, concatenate the `p_value` columns and apply BH once.
Kinases that share substrates have positively dependent scores, under which BH still
controls the FDR.

## References

- Badia-i-Mompel et al. 2022. *decoupler: ensemble of computational methods to infer
  biological activities from omics data.* Bioinformatics Advances 2:vbac016.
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
