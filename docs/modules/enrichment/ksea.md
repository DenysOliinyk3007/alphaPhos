# `alphaphos.enrichment.ksea`

Kinase-activity inference from site-level differential results.

[`kinase_activity`](#kinase_activity) takes one result table of `ap.diff_exp` (or any table
with a signed per-site statistic) and scores every kinase by how consistently its substrate
sites move in the contrast. Positive score = activated, negative = inhibited. **Read the
scores as a ranking** (see [How far to trust the p-values](#how-far-to-trust-the-p-values)).

## Scientific basis

The score is a linear model of the site statistic on substrate membership (Badia-i-Mompel et
al. 2022, decoupler). Two methods are available:

- **ULM** (univariate linear model, default) -- fits
  `statistic_site ~ β₀ + β₁ · is_substrate_of_kinase` over all tested sites, one kinase at a
  time; the score is the t-value of the slope, on `n_sites − 2` degrees of freedom. It is the
  linear-model form of the classical KSEA z-score (Wiredja 2017).
- **MLM** (multivariate linear model) -- fits all kinases as covariates in one regression,
  so a site shared by two kinases is credited to each only for its own part; the score is
  the t-value of a kinase's coefficient, on `n_sites − n_kinases − 1` degrees of freedom.

`p_value` is the two-sided p of that t-value; `fdr` is Benjamini-Hochberg over the kinases of
the call, for both methods.

**Agreement with decoupler.** alphaPhos computes the two models itself (no decoupler
dependency). The scores are those of `decoupler` 2.3.1 (`dc.mt.ulm`, `dc.mt.mlm`): on the EGF
HeLa series with OmniPath (255 kinases) and on synthetic networks with overlapping, signed and
fractional weights, the same kinases are scored and the scores agree to a relative 1e-12. The
p-values agree to 2e-14 (MLM; decoupler floors them at 2.2e-16) and the Benjamini-Hochberg
values to 6e-8 (ULM, for which decoupler returns adjusted p-values only).
`tests/unit/test_enrichment_ksea.py::TestMatchesDecoupler` repeats the comparison where
decoupler is installed. In a methods section: "kinase activities were inferred with the
univariate linear model of decoupler (Badia-i-Mompel et al. 2022) as implemented in alphaPhos".

### How far to trust the p-values

ULM and MLM treat the sites as independent observations. Substrates of one kinase are not:
they rise and fall together from sample to sample for reasons that have nothing to do with
the comparison, so a kinase score varies more than the model assumes -- the more so the
larger the substrate set. The nominal p-values are therefore too small. This is a property of
the model in any implementation, decoupler's included.

Measured on comparisons where nothing differs -- every split of the patients of one disease
group of a tissue cohort into two halves (115 comparisons, about 130 kinases each) -- and in
simulation (60 kinases with 5-80 substrates, within-set correlation 0-0.5; 60 experiments per
design, 100 at 3 vs 3 and 4 vs 4), ULM on the site t-statistics:

| | kinases at p < 0.05 (nominal 5 %) | comparisons with a kinase at FDR 5 % (nominal ≤ 5 %) |
| --- | --- | --- |
| Patient cohort | 17 % | 74 % |
| Simulation 3 vs 3 | 31 % | 100 % |
| Simulation 4 vs 4 | 32 % | 100 % |
| Simulation 6 vs 6 | 32 % | 100 % |
| Simulation 10 vs 10 | 31 % | 100 % |

With five truly responding kinases in the simulation, 69-71 % of the kinases called at FDR 5 %
were false. With `stat_col="log2fc"` or a random patient block in the differential test the
cohort gave 16 % and 73-84 %: neither repairs it. Shuffling the statistic between sites does
give a calibrated p-value, but for a different question ("is this set unlike a random set of
sites?"), because it destroys the very correlation that causes the problem.

How large the excess is depends on the data: between replicate dishes of one cell line the
substrates of a kinase vary together much less than between patients, and the excess is
smaller.

What follows from it:

- Report the scores and their order; do not present "FDR < 0.05" as evidence that a kinase
  differs.
- The excess grows with the size of the substrate set: the scores of very large sets (100+
  substrates, e.g. EGF or GSK3B on OmniPath) are inflated the most.

Every row of the table is reproduced by `docs/benchmark/calibration_benchmark.py`:
`kinase-sim` for the simulations, `null-splits --network` for a cohort of your own (local
files only).

## `kinase_activity`

```python
ap.enrichment.kinase_activity(
    diff_exp_result: pd.DataFrame,
    *,
    method: Literal["ulm", "mlm"] = "ulm",
    stat_col: str = "t_stat",
    network: str | pd.DataFrame = "omnipath",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    cache_path: str | Path | None = None,
    key_column: str | None = None,
) -> pd.DataFrame
```

### Input

A `diff_exp_result` DataFrame (from `ap.diff_exp`, or one table of its dict output for
several contrasts), or any table with a signed per-site statistic (e.g. PCA loadings), indexed
by alphaPhos site keys `Protein|Gene|Site|Mult` or by `Protein_AApos` ids. Site keys are
auto-canonicalised to OmniPath's `Protein_AApos` format. If several keys map to one site
(multiplicity variants), the one with the largest `|statistic|` is kept (on an exact tie, the
positive one). An `AnnData` is refused: run `ap.diff_exp` first.

Rows without a statistic -- sites that were not tested -- are left out. The universe of the
regression is the tested sites; `provenance["n_sites_tested"]` and `["n_sites_used"]` count
them. A table without any finite statistic raises. ANOVA output (an `F` column, no sign) is
refused: score each contrast's table separately.

### Parameters

| Parameter | Default | What it does | Alternatives |
| --- | --- | --- | --- |
| `diff_exp_result` | *required* | Per-site result table (indexed by alphaPhos keys). | -- |
| `method` | `"ulm"` | Statistical method. | `"mlm"` (multivariate). |
| `stat_col` | `"t_stat"` | Column carrying the signed statistic; the t-statistic weighs a site by its precision. | `"log2fc"` (effect size) or any signed column. |
| `network` | `"omnipath"` | Kinase-substrate network. | `"ptm_db"` (our curated PTM DB) or a `pd.DataFrame` with `source`/`target` columns (BYO). |
| `min_substrates` | `5` | Minimum tested substrates per kinase. | Raise to be stricter. |
| `organism` | `"human"` | For the OmniPath fetch. | `"mouse"`, `"rat"`. Ignored for `ptm_db` / BYO. |
| `cache_path` | `None` | OmniPath fetch cache (parquet). | Any path -- first fetch writes here, later runs read from it. |
| `key_column` | `None` | Column carrying site keys if not the index. | Any column name. |

`fdr_method="bh"` is still accepted with a `DeprecationWarning` (BH is the only method); the
argument goes away in 0.27.

#### Network choices in detail

- **`"omnipath"`** -- Enzsub network via the `omnipath` package (community standard, ~50k
  edges after human/mouse/rat filtering). Fetched from the OmniPath web service on first
  use and cached to parquet; only the organism is sent, none of your data. Needs the
  `[enrichment]` extra for the first fetch. OmniPath lists some ligands (EGF, INS, IGF1,
  BDNF) as enzymes; they are scored like kinases and stand for their receptors' signalling.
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

A `pd.DataFrame`, one row per kinase, sorted by `p_value` ascending:

| Column | Type | Meaning |
| --- | --- | --- |
| `kinase` | str | Kinase symbol (network `source` value; gene symbol for OmniPath). |
| `score` | float | Signed activity -- t-value of the slope (ULM) or coefficient (MLM). Positive = activated, negative = inhibited. |
| `p_value` | float | Nominal two-sided p of the score. Assumes independent sites; too small on real data. |
| `fdr` | float | Benjamini-Hochberg of `p_value` over the kinases of this call. |
| `n_substrates` | int | Tested substrates of this kinase. |
| `direction` | str | `"up"` if `score >= 0` else `"down"`. |

`result.attrs["provenance"]` carries: `method`, `engine` (`"alphaphos"`), `stat_col`,
`network`, `organism`, `min_substrates`, `n_input_sites`, `n_canonicalised_sites`,
`n_sites_tested`, `n_sites_used`, `n_overlap_with_network`, `n_kinases_tested`,
`identical_substrate_sets`.

### Example

```python
import alphaphos as ap

result = ap.diff_exp(adata, condition_column="condition", contrasts=("EGF", "ctrl"))

# ULM on OmniPath (default): a ranking of kinases
ksea = ap.enrichment.kinase_activity(result)
ksea.head(15)

# MLM on the high-confidence curated PTM-DB slice
net = ap.enrichment.load_ptm_ks_network(min_curation_confidence="high")
ksea_mlm = ap.enrichment.kinase_activity(result, method="mlm", network=net)
```

## FDR control

Benjamini-Hochberg **within a single call** across the kinases tested. To control the FDR
across several contrasts jointly, concatenate the `p_value` columns and apply BH once.
Kinases that share substrates have positively dependent scores, under which BH still
controls the FDR -- for p-values that are valid, which these are not (see above).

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
