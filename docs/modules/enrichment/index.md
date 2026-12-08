# `alphaphos.enrichment`

Downstream enrichment for phosphoproteomics differential-expression results.

Given a per-site limma output (a `pd.DataFrame` from `ap.diff_exp` indexed by
`Protein|Gene|Site|Mult` keys), this module answers three complementary biological questions:

| Question | Submodule | Function |
| --- | --- | --- |
| Which **kinases** are (in)activated? (ranking) | [`ksea`](ksea.md) | [`kinase_activity`](ksea.md#kinase_activity) on a result table |
| Which kinases differ, **with p-values that hold**? | [`ksea`](ksea.md) | [`kinase_activity`](ksea.md#the-relabelled-null) on the `AnnData` (`null="relabel"`, the default there) |
| Which **pathways** are enriched among the significant hits? | [`pathway`](pathway.md) | [`pathway_enrichment`](pathway.md) |
| Which **pathways** move coherently (no threshold)? | [`pathway_gsea`](pathway_gsea.md) | [`pathway_gsea`](pathway_gsea.md) |

`kinase_activity`, `pathway_enrichment` and `pathway_gsea` share the same input schema
(limma `diff_exp_result`), auto-parse the alphaPhos site keys, and stamp provenance on
`result.attrs["provenance"]`.

## Which one should I use?

They're not alternatives -- they're complementary lenses.

**`kinase_activity`** operates at the **site** level and asks *"which kinases are the
sites moving as substrates of?"*. Directly interpretable as kinase (in)activation.
Best when you care about upstream regulators.

**`pathway_enrichment`** (ORA) operates at the **gene** level and asks *"which pathways
are over-represented in my significant-hit list vs my phospho background?"*. Threshold-based
(FDR + log2FC); throws away sub-threshold sites. Best when you have a clean strong signal.

**`pathway_gsea`** operates at the **gene** level and asks *"reading the full ranked
list, which pathways move coherently (up or down)?"*. Rank-based; no threshold; keeps
subtle-but-consistent motion. Best when your effect is broad rather than concentrated in
a few outliers.

A common workflow runs all three on the same limma output and compares the top hits: if
`kinase_activity` fingers a kinase, `pathway_enrichment` picks up its canonical downstream
pathway among the up-hits, and `pathway_gsea` shows the same pathway as coherently
positive -- that's a triangulated finding worth reporting.

## How far to trust the p-values

Set tests ask whether the members of a set stand out against the other sites or genes. All
the tests wrapped here compute their p-value as if the members were independent
measurements. They are not -- substrates of one kinase and genes of one pathway move
together between samples for reasons unrelated to the comparison -- so the nominal p-values
are too small. How much, measured on comparisons in which nothing differs (random halves of
the patients of one disease group of a tissue cohort; 46-115 comparisons):

| Function | sets at p < 0.05 (nominal 5 %) | comparisons with a set at FDR 5 % |
| --- | --- | --- |
| `kinase_activity(null="independent")` (ULM) | 17 % | 74 % |
| `kinase_activity(null="relabel")` (ULM) | 4 % | 1 % |
| site-set `gsea` on kinase-substrate sets | 14-15 % | not measured (300 permutations cannot reach it) |
| site-set `ora` on kinase-substrate sets | 5-7 % | 20-37 % |
| `pathway_gsea` | 7 % | 67-70 % (gseapy's FDR q-value) |
| Kinase Library `kinase_mea` | 34 % | 94-96 % |
| Kinase Library Fisher enrichment (`kinase_enrichment_from_diffexp`) | 8-14 % | 33-61 % |

The two kinase-activity rows are from 115 comparisons and are reproduced by
`docs/benchmark/calibration_benchmark.py null-splits`; the others are from a one-off audit
on 46 of them, with 200-300 permutations where the method permutes (its scripts are not in
the repository). `ora` and the Fisher enrichment were given
the sites at nominal p < 0.01 as the hit list -- a hit list defined by FDR is almost always
empty when nothing differs, which is the reassuring part: these two only see the false
positives that the differential test lets through.

What follows from it:

- Read the output of every function except `kinase_activity(null="relabel")` as a **ranking** of
  sets, and report it as such. The order is informative; "FDR < 0.05" is not evidence that
  a set differs.
- A hit list defined by a threshold (`pathway_enrichment`, `ora`) is only as good as the
  differential test behind it. With a correct site-level test there are few false hits to
  enrich in; with pseudo-replicated samples there are many (see
  [`alphaphos.stats`](../stats/index.md#repeated-measures-block_model)).
- The same holds for these methods in any other package: it is a property of competitive
  set tests on correlated members (Goeman & Bühlmann 2007; Wu & Smyth 2012), not of this
  implementation.

### Sites that were not tested

A differential table from data with missing values has rows without a statistic: the site
was not observed often enough in one of the groups. These rows are not evidence of "no
change" and are left out of every universe:

- `kinase_activity` and `gsea` drop them and count them in the provenance; a table without
  any tested site raises;
- `pathway_enrichment` builds the phosphoproteome background from the tested rows;
- for `ora`, pass the tested sites as background (`ap.anova_hits` does this for F-tests).

### What leaves your machine

`pathway_enrichment` uploads the foreground and background **gene symbols** to the Enrichr
web service ([details](pathway.md)). Nothing else in this module sends data: `pathway_gsea`
and the OmniPath kinase-substrate network only *download* libraries (and cache them), and
all other functions work on local files.

## Scientific basis (one line each)

- **`ksea.kinase_activity`** computes the ULM / MLM linear models of Badia-i-Mompel et
  al. 2022 (validated against `decoupler` 2.3.1) against OmniPath or the curated PTM
  functional DB, with a null measured on relabelled residuals of your samples
  (`null="relabel"`) or the independent-sites t reference (`null="independent"`).
- **`pathway.pathway_enrichment`** wraps
  [`gseapy.enrichr`](https://gseapy.readthedocs.io/en/latest/introduction.html) (Fang et
  al. 2023) against Enrichr gene-set libraries with client-side custom background.
- **`pathway_gsea.pathway_gsea`** wraps
  [`gseapy.prerank`](https://gseapy.readthedocs.io/en/latest/introduction.html) --
  Subramanian 2005 running-sum ES with permutation-based FDR -- against the same Enrichr
  libraries.

## Also in this module

Lower-level primitives used internally, exposed for advanced use:

- **`load_ptm_db`**, **`site_id`**, **`emit_libraries`**, **`load_gmt`**, **`load_libraries`** --
  the PTM functional database (235k sites; the parquet is *external*, located via
  `alphaphos.resources.external()`) and its GMT emission machinery. The three derived
  site-set libraries (`functional_effect`, `disease_variant`, `functional_score`) ship in
  the wheel at `alphaphos.resources.LIBRARIES_DIR`.
- **`match_sites`**, **`attach_site_ids`**, **`canonicalise_site_ids`**,
  **`parse_alphaphos_key`** -- site-key matching engine
  (`Protein|Gene|Site|Mult` &harr; `Protein_AApos`).
- **`ora`**, **`gsea`**, **`library_redundancy`** -- **site-level** engines for the shipped
  site-set libraries (Fisher ORA with a hit-independent `min_set_size` filter, so two-sided
  tests really test depletion; preranked GSEA validated against `gseapy.prerank`).
  Multiplicity variants canonicalise to one site id: de-duplicate before `gsea`
  (`s.groupby(level=0).agg(lambda v: v.iloc[int(v.abs().to_numpy().argmax())])`); `ora` de-duplicates
  internally. Not the same as `pathway_enrichment`/`pathway_gsea` (gene-level).
- **`build_kinase_substrate_library`**, **`load_ev3`**, **`ev2`**,
  **`score_against_ev3`** -- validation harness against the
  Hernández-Armenta 2017 / Ochoa 2020 EV3 benchmark.

## Install

The enrichment stack is behind the `[enrichment]` optional extra:

```bash
pip install "alphaphos[enrichment]"
```

That pulls `gseapy>=1.1`, `omnipath>=1.0`. Without it, `pathway_enrichment` /
`pathway_gsea` and the first OmniPath fetch raise `ImportError` on call;
`kinase_activity` works with `network="ptm_db"`, your own network or a cached OmniPath
network, and everything else in alphaPhos works.
