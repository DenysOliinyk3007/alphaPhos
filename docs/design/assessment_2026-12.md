# Assessment, literature review and roadmap (December 2026)

What was examined, what was found, what was changed as a result, and what the literature
suggests doing next. Everything listed under "implemented" was released as 0.25.1 and is in
`CHANGELOG.md` under that version.

**Update (0.25.4).** The calibrated kinase test described here (`kinase_activity_calibrated`,
later `kinase_activity(null="relabel")`) was removed in 0.25.4: alphaPhos keeps decoupler's
ULM / MLM test only, and reads its scores as a ranking. The measurements below are kept as a
record.

**How to read the evidence tags.** *Measured* = a number produced here, by a script, on
simulated data or on local data (aggregate numbers only; no data left the machine).
*Literature* = taken from a publication. The literature research used open web search and
page fetches; no PubMed, bioRxiv or other database connector was available. Where a paper
could only be seen as an abstract or a search snippet it is marked *(not read in full)* —
check those before citing them in a manuscript.

---

## 1. Summary

1. **The largest risk to results was statistical, not computational.** The preprocessing
   (collapse, localisation filters, readers) is well tested. The inference layer made three
   assumptions that real phosphoproteomics data break: that a complete matrix exists (so
   values had to be imputed before a test), that samples are independent (several samples
   per patient were counted as replicates), and that sites are independent (kinase and
   pathway set tests). Each of them produces findings where there are none.
2. **All three are now addressed in the package and measured**, on simulated data and on
   null comparisons built from a real patient cohort (sections 3 and 4).
3. **Set tests are the weak link of the field, not only of this package.** On comparisons in
   which nothing differs, the standard kinase-activity test called a kinase "significant at
   FDR 5 %" in three of four comparisons. `kinase_activity_calibrated` is new and, as far as
   the literature search could establish, not available elsewhere for phosphoproteomics.
4. **Several documented claims did not match the code**; the ones that could be checked
   mechanically are corrected. A list of what remains for the maintainer is in section 7.
5. **Next steps with the best ratio of value to effort** (section 6): engine-specific
   localisation thresholds with an error estimate of the retained site list, a curated
   default kinase–substrate network with a benchmark harness, a power calculation from
   pilot data, a time-course module, and a CI job that actually runs the statistics tests.

---

## 2. How the assessment was done

| Track | What | Output |
| --- | --- | --- |
| Claims vs code | Every runnable snippet and documented signature in `README`, `docs/` and docstrings was bound against the real signatures (about 150 calls); references to files, numbers and defaults were checked. | 20 ranked findings, section 7 |
| Statistics edge cases | Designs and inputs that give a wrong answer silently: confounded blocks, a level compared with itself, `inf`, sparse input, one feature, zero variances, isoform accessions. | 14 findings: 13 fixed and pinned by tests, one documented (results change by 3e-8 when samples are reordered) |
| Calibration on real data | Null comparisons: the patients of one disease group split into two halves, so that nothing differs but the real correlation structure is kept. Run through the differential tests and every enrichment function. | Sections 3 and 4; `docs/benchmark/calibration_benchmark.py null-splits` |
| Calibration in simulation | Known truth: missing values (intensity-dependent, at random, and with a detection limit that differs between the groups), true effects in 10 % of the sites, correlated substrate sets. | Sections 3 and 4; `calibration_benchmark.py de-sim`, `kinase-sim` |
| Reference implementation | R limma 3.66.0 run as a black box on designs with missing values; its numbers are stored as test references. | `tests/data/limma_observed/` |
| Literature | Six reviews: differential statistics with missing values; kinase-activity inference; localisation, quantification and preprocessing; functional interpretation; software landscape and trust practices; emerging directions. | Section 5 |
| New tests | The new statistics and the least-covered modules (proteome readers and collapse, QC metric values and panels, signalome modules, dimension-reduction accessors, dose-response orchestration, the imputation contract), and the calibration benchmark itself. | 16 new test files |

---

## 3. What was implemented

### 3.1 Differential tests on the measured values

`diff_exp_limma`, `diff_exp_limma_contrasts` and `diff_exp_anova` fit every site on the
samples in which it was measured (`missing="observed"`, the new default): per-site residual
degrees of freedom, exact standard errors for any pattern of missing values, an
empirical-Bayes prior estimated from variances with unequal degrees of freedom, and `NaN`
(not tested) where a group has fewer than `min_obs_per_group` values or the contrast cannot
be identified. Imputation is no longer a precondition of a test.

*Measured — agreement with R limma 3.66.0:* estimates, standard errors, residual and prior
degrees of freedom, moderated t and p-values to 1e-8 on group, covariate and block designs
with missing values; the consensus within-block correlation to 1e-6.

*Measured — simulation* (`docs/benchmark/calibration_benchmark.py de-sim`; 10 × 6,000 sites
whose variance falls with intensity; the level from data without any difference, the last
two columns from data in which 600 sites differ by one log2 unit). Every cell: test on
observed values / filter, hybrid imputation, test / filter, KNN imputation, test. "Filter"
keeps the sites with at least 70 % valid values in one of the groups, the common practice
before imputation:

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

Where both groups lose values by the same rule, the test on observed values keeps its level
(4.9–5.1 %) and its FDR (3.9–5.7 %). It finds more true sites than hybrid imputation in every
scenario and more than KNN imputation except at 3 vs 3, where KNN finds as many or more
with 11–17 % false hits. Imputing first costs little with ten samples per group and a third
of the values missing; it fails when most values are missing (60 % at random: 15 % and
12 % of the unchanged sites at p < 0.05, a third to a half of the hits false).

A detection limit that differs between the groups is a bias no analysis removes: the
observed means differ although the true values do not. For the test on observed values the
excess grows with the group size (4.9 % (3 vs 3), 5.3 % (6 vs 6) and 6.5 % (40 vs 40) of the
unchanged sites at p < 0.05; 7.8 % false hits at 40 vs 40). Large cohorts whose groups
differ in their share of missing values need this check.

`diff_exp_limma_observed_only` defaulted to `imputer="hybrid"`, which did harm in both
directions: conservative and 14–34 % fewer true sites than `imputer=None` where both groups
lose values by the same rule (79 % fewer with 60 % missing at random), and strongly liberal
where the detection limit differs (40 vs 40: 18.5 % of the unchanged sites at p < 0.05 and 52 % of the hits false, against 6.6 % and 7.9 % without imputation). Since 0.25.1 its default is `imputer=None`.

### 3.2 Repeated measures: a random block

`block_model="random"` estimates one consensus within-block correlation and fits by
generalised least squares (the model of limma's `duplicateCorrelation`). It is the model
for a condition that is a property of the block — the disease of a patient who contributes
several samples — which a fixed block cannot fit at all.

*Measured — patient cohort, 115 null comparisons* (every split of the patients of one
disease group into two halves; `calibration_benchmark.py null-splits`):

| Analysis | sites at p < 0.05 | comparisons with FDR hits | most hits in one comparison |
| --- | --- | --- | --- |
| samples treated as independent replicates | 7.6 % | 38 % | 76 |
| one value per patient | 5.9 % | 10 % | 5 |
| random patient block | 4.2 % | 16 % | 2 |

The within-patient correlation was 0.40–0.46. Counting two samples of one patient as two
replicates is what costs the level, with or without imputation (8.4 % and 8.0 % on the
sites observed in at least half of the samples). Neither remedy is exact in the far tail: a
comparison without a difference should show a hit at FDR 5 % in at most 5 % of the cases;
the block model does in 16 %, the per-patient mean in 10 % — with at most 2 and 5
sites.

### 3.3 Protein adjustment, detection, diagnostics, methods text

- `diff_exp_protein_adjusted`: the site contrast minus the protein contrast, with combined
  standard errors and Welch–Satterthwaite degrees of freedom (the model of MSstatsPTM). It
  needs the same conditions in both data sets, not the same samples. Sites are classified
  as `site_specific`, `protein_driven`, `unresolved`, `not_regulated`, `no_protein`.
- `on_off_detection` now tests detection (Fisher's exact test) and reports the smallest
  p-value the design can reach — 0.1 for 3 vs 3, which no multiple-testing correction
  survives; the table says so instead of leaving it to the reader.
- `calibration_check` runs the user's own analysis on relabelled units and reports how
  often it finds something. `p_value_diagnostics` describes the p-value histogram.
- `methods_text` writes the statistical-methods paragraph from the record of a result
  table, including what was imputed.

### 3.4 Imputation leaves a record

The imputers overwrite the matrix in place; afterwards an imputed number could not be told
from a measurement, and the documentation claimed otherwise. Every imputer now marks the
cells it fills (`layers["is_imputed"]`) and records the method. The differential tests
report imputed input in their result and in the methods paragraph; the detection table
counts measured values only.

### 3.5 Kinase activity with p-values that hold

Section 4.

### 3.6 Enrichment on tables with untested sites

Sites without a test are left out of every universe (`gsea`, `kinase_activity`,
`pathway_enrichment`); a volcano calls them `not_tested`. `kinase_activity(method="mlm")`
returned the unadjusted p-value as `fdr`, and absurd scores for kinases with identical
substrate sets — both fixed.

### 3.7 Defects found on the way

String-typed decoy flags emptied the proteome table (`"False"` is truthy); a tied
covariate broke the variance trend; a progress bar that the Windows console could not
encode made every Kinase Library call fail; accessors returned views of `obsm`.

---

## 4. Set tests: how wrong, why, and what was done

A competitive set test asks whether the members of a set stand out against all other sites.
The usual tests compute their p-value as if the members were independent measurements.
Substrates of one kinase (and genes of one pathway) are not: they move together from sample
to sample for reasons unrelated to the comparison. The variance of a set score is then
larger than the test assumes, by a factor that grows with the size of the set
(Goeman & Bühlmann 2007; Wu & Smyth 2012).

*Measured — patient cohort, null comparisons, nominal level 5 %:*

| Function | sets at p < 0.05 | comparisons with a set at FDR 5 % |
| --- | --- | --- |
| `kinase_activity` (ULM, the default) | 17 % | 74 % |
| site-set `gsea` on kinase–substrate sets | 14–15 % | — |
| site-set `ora` | 5–7 % | 20–37 % |
| `pathway_gsea` | 7 % | 67–70 % |
| Kinase Library `kinase_mea` | 34 % | 94–96 % |
| Kinase Library Fisher enrichment | 8–14 % | 33–61 % |
| **`kinase_activity_calibrated`** | **4 %** | **1 %** (1 of 115) |

The two kinase-activity rows are from all 115 comparisons and are reproduced by
`calibration_benchmark.py null-splits --network` (site t-statistics, whole patients
relabelled); with `stat_col="log2fc"` or a random patient block in the differential test the
plain test gave 16 % and 73–84 %. The other rows are from a one-off audit on 46 of the
comparisons, with 200–300 permutations where the method permutes; its scripts are not in
the repository. `ora` and the Fisher
enrichment were given the sites at nominal p < 0.01 as hit list, because a hit list defined
by FDR is almost always empty when nothing differs; `gsea` cannot produce FDR hits at 300
permutations, so its second column is empty.

Mean residual correlation within the larger substrate sets was 0.03–0.11 — small, and
enough: at 0.05 a set of 50 sites has more than three times the variance the test assumes.
A random patient block in the differential test does not repair the kinase level; shuffling
the statistic between sites gives a calibrated test of a different, uninteresting null.

**The calibrated test.** The ULM score is kept. Its null variance is measured on the data:
the residuals of the model keep each sample's noise and its correlation between sites; the
group labels are moved between the independent units; the differential test and the scoring
are repeated. `score / null_sd` is read against a t-distribution.

**How many degrees of freedom — the result that matters.** A kinase score is, to a good
approximation, a fixed weighted sum of site statistics. Testing it is therefore a two-group
comparison of one number per sample, and its null variance is learnt from the independent
units of the experiment minus the model terms — 6 for 4 vs 4 patients — however many sites
and relabelings go in. (By symmetry, the average over all relabelings is proportional to the
identity on the residual space, so the variance estimate is a scaled chi-square with exactly
those degrees of freedom and is independent of the observed score.) Everything sharper that
was tried was liberal somewhere:

| Variant | Simulation 4 vs 4: null experiments with a hit | False among hits |
| --- | --- | --- |
| plain test | 100 % | 71 % |
| calibrated, t with unit-level df (**default**) | 3 % | 2.5 % |
| calibrated, variances shrunk across kinases (`moderate=True`) | 16 % | 9.5 % |

On the cohort, a reference distribution that treats part of the variance as known gave a
hit in 20–24 % of the null comparisons and was dropped. The consequence is honest and
unwelcome: in a 4 vs 4 study with 60 kinases a single kinase needs `|score_calibrated|`
above 6 to reach FDR 5 %. The function reports that number
(`provenance["score_needed_for_fdr_0.05"]`). Power in the simulation: 19 % (4 vs 4), 27 %
(6 vs 6), 42 % (10 vs 10) of five responding kinases, against 82–93 % for the plain test
with 69–71 % false kinases among its hits.

**What follows for users.** Every set test except the calibrated one returns a ranking; it
should be reported as a ranking. The documentation of the enrichment module now says so,
with the table above.

---

## 5. Literature review

### 5.1 Differential statistics with missing values

- Missing values in label-free data depend on intensity, and a logistic *detection
  probability curve* describes them; missingness unrelated to intensity was below 3 % in
  four data sets (Li & Smyth 2023, *Bioinformatics* 39:btad200). The follow-up, **limpa**
  (Li, Cobbold & Smyth 2025, bioRxiv; Bioconductor), turns the curve into precision weights
  for limma — *preprint, not read in full; no independent benchmark found*. In the 2023
  paper the gain over limma on the observed values was small (true-positive rate 75.0 % →
  76.7 %), and several imputation methods had unacceptable FDR.
- The largest independent benchmark of proteomics workflows (Peng et al. 2024, *Nat Commun*
  15:3922; 24 spike-in data sets, 34,576 workflow runs) ranks limma, ROTS, DEP and proDA at
  the top and finds "no imputation" among the weaker options in four of six settings — but
  its DIA data sets have about 3 % missing values, not the 40–75 % of phosphoproteomics, and
  it is protein-level. Harris et al. 2023 (*J Proteome Res* 22:3427) find that imputation
  often does not help differential testing and that reconstruction error is the wrong
  criterion for choosing an imputer.
- **No independent benchmark of site-level differential phosphorylation under heavy
  missingness was found.** MSstatsPTM (Kohler et al. 2023, *MCP* 22:100477) and msqrob2PTM
  (Demeulemeester et al. 2024, *MCP* 23:100708) are each evaluated by their authors and
  disagree with each other. This is why the package now carries its own calibration harness
  and why `calibration_check` exists.
- Repeated measures: limma's `duplicateCorrelation` (Smyth, Michaud & Scott 2005) assumes
  one correlation for all features; `dream` (Hoffman & Roussos 2021, *Bioinformatics*
  37:192) fits a mixed model per feature with its own degrees of freedom. The random block
  implemented here is the former; the latter is the upgrade path when the consensus
  correlation is a poor fit.
- Robust hyperparameter estimation (Phipson et al. 2016, *Ann Appl Stat* 10:946) protects
  the prior against hypervariable features. Not implemented; `robust=True` raises.
- Power: Ding et al. 2020 (*J Proteome Res* 19:572) compare tests and power for
  phosphoproteomics; FDR-based sample-size calculation follows Liu & Hwang 2007.

### 5.2 Kinase-activity inference

- **benchmarKIN** (Müller-Dott et al. 2025, *Nat Commun*; doi 10.1038/s41467-025-59779-y)
  is the one large independent benchmark: perturbation experiments and tumour data. Three
  results bear on this package: (i) simple scores win — the z-score, ULM, KSEA and PTM-SEA
  are in the top group, MLM is not better than ULM; (ii) **the substrate library matters
  more than the algorithm** — a combination of curated resources performs best, extending
  it with NetworKIN predictions helps coverage, OmniPath is in the middle; (iii) **adding
  Kinase Library or Phosformer predicted substrates reduced performance**. The earlier
  benchmark (Hernández-Armenta et al. 2017, *Bioinformatics* 33:1845) reached a best mean
  AUC of 0.72.
- Calibration of the p-values was not part of those benchmarks (they rank). The set-test
  literature is explicit that independence between members fails (Goeman & Bühlmann 2007,
  *Bioinformatics* 23:980; Wu & Smyth 2012, *NAR* 40:e133). **No phosphoproteomics paper
  was found that measures the false-positive rate of kinase-activity p-values on null
  data**; section 4 appears to be new.
- RoKAI (Yilmaz et al. 2021, *Nat Commun* 12:1177) propagates site quantifications over a
  functional network before scoring; its authors report more robust inference. PhosX
  (2024, *Bioinformatics*; Apache-2.0) and a 2026 preprint make sequence-based priors
  context-aware — *tool-author evidence*.
- Kinase Library (Johnson et al. 2023, *Nature* 613:759; Yaron-Barir et al. 2024, *Nature*)
  scores any site from its motif. Its Python package is licensed CC BY-NC-SA: it can be
  called, not bundled, and derived tables inherit the terms.

### 5.3 Localisation, quantification, preprocessing

- **One localisation cutoff does not fit all engines.** On synthetic phosphopeptides with
  positional isomers (Lou et al. 2023, *Nat Commun* 14:94) the thresholds that gave
  comparable site-level error were 0.75 or 0.99 for Spectronaut and 0.01 or 0.51 on DIA-NN's
  own score; at the "regular" cutoff 6–12 % of the sites were still wrong in the isomeric
  decoy test.
- A cutoff is not an error rate. A decoy-residue estimate (phospho-alanine; Ramsbottom et
  al. 2022, *J Proteome Res* 21:1603) gives an independent false-localisation rate; a
  model-based estimate from the probabilities is valid before collapsing to sites, not
  after. PTMeXchange combines the evidence of several observations with a binomial
  adjustment instead of taking the maximum.
- Summing precursors to a site is the convention (Bekker-Jensen et al. 2020, *Nat Commun*
  11:787; Hogrebe et al. 2018, *Nat Commun* 9:1045). **No ground-truth comparison of sum,
  ratio-based (MaxLFQ, directLFQ) and median-polish aggregation on phosphosites was
  found** — it is a convention, not a result.
- Batch correction on an imputed matrix with 40–75 % missing values is the combination that
  HarmonizR (Voss et al. 2022) and BERT (Schumann et al. 2025) were built to avoid —
  *both not read in full*.
- No phosphoproteomics-specific benchmark of normalisation methods from 2022–2026 was
  found. That is a gap in the literature, not evidence that median centring is safe when a
  treatment shifts a large part of the phosphoproteome.

### 5.4 Functional interpretation

- A functional score per site (Ochoa et al. 2020, *Nat Biotechnol* 38:365) is useful to
  rank *within* the regulated sites; it is biased towards well-studied proteins and is not a
  substitute for the fold change.
- PTM-SEA with PTMsigDB (Krug et al. 2019, *MCP* 18:576) tests site-centric signatures with
  direction; the signatures derive from PhosphoSitePlus, whose terms (non-commercial,
  share-alike) rule out bundling.
- Causal and network methods — CausalPath (Babur et al. 2021, *Patterns*), PHONEMeS
  (Gjerga et al. 2021, *J Proteome Res*), COSMOS (Dugourd et al. 2021, *Mol Syst Biol*),
  CORNETO (Rodriguez-Mier et al. 2025, *Nat Mach Intell*), phuEGO (Giudice et al. 2024,
  *MCP*) — are better served by exporting clean inputs than by re-implementing them.
- Time courses: under heavy missingness a simple per-time-point test can outperform
  dedicated longitudinal methods (Välikangas et al. 2022, *Nat Commun*); a spline-based
  moderated F-test on observed values is the natural fit to the machinery that now exists.
- Dose–response: decryptM (Zecha et al. 2023, *Science* 380:93) and CurveCurator (Bayer et
  al. 2023, *Nat Commun*); a *Matters Arising* contests the latter's FDR — *details not
  read*.
- Co-regulation across large cohorts (CoPheeMap; Jiang et al. 2025, *Nat Commun*) is
  computed without imputation, and protein adjustment reduced its signal — adjustment
  should stay a choice, with both tables reported.

### 5.5 Software landscape and trust practices

- R has MSstatsPTM, msqrob2PTM, PhosR and limpa; Python has decoupler (scoring) and general
  proteomics toolkits. From the registry pages that could be read, **no maintained Python
  package offers protein-adjusted site statistics, missing-value-aware moderated tests with
  a random block, or calibrated kinase tests** — an absence that a registry search cannot
  prove.
- Ground truth that exists and is public: the synthetic phosphopeptide dilution series of
  Lou et al. 2023 (PXD019797, PXD034709; identities, amounts, isomers, a stoichiometry
  series); the perturbation collections behind the kinase benchmarks; spike-in proteome
  sets for differential tests (protein level). No public data set has known kinase-activity
  truth and known ratios in one experiment.
- What reviewers and JOSS ask for and what this round added: automated tests of the
  statistics against an independent implementation; calibration evidence; a state-of-the-
  field comparison; provenance in every result; a methods-text generator. Still open:
  citation file, tagged releases, a docs build in CI, a licence manifest for bundled
  resources, an AI-usage statement.

### 5.6 Emerging directions

- **Occupancy** (the fraction of a protein that is phosphorylated) from label-free data
  needs the unmodified counterpart peptide and the protein; published designs are the
  three-ratio SILAC approach (Olsen et al. 2010; Wu et al. 2011) and the DIA variant of
  Bekker-Jensen et al. 2020, validated on one mixture and least precise at high occupancy.
  Plausible, not established.
- Multiple imputation with Rubin's rules (Chion et al. 2022, *PLoS Comput Biol*
  18:e1010420) reduces false positives at a cost in sensitivity and degrades when missing
  values are of mixed kinds.
- Propagating localisation uncertainty into quantification (expected-site weights instead
  of a threshold) is conceptually clean and unvalidated.
- Design diagnostics before statistics — confounding of batch and condition, sample swaps
  between a phospho and a proteome run — are established practice in proteogenomics and
  cheap to add.

---

## 6. Roadmap

Ranked by value for the trust in results, then by effort (S: about a day, M: days, L:
weeks).

| # | Item | Why | Evidence | Effort | How to validate |
| --- | --- | --- | --- | --- | --- |
| 1 | CI job that installs the extras | Tests that need an optional dependency never run in CI today — about 30 % of all test functions: the comparison with inmoose, ComBat, enrichment, Kinase Library, plots, UMAP, PIMMS, dose–response. | Audit | S | The job itself |
| 2 | Engine-specific localisation defaults and a false-localisation estimate of the retained sites | A single 0.75 is not comparable between engines; a cutoff is not an error rate. | Lou 2023; Ramsbottom 2022 | M | PXD019797 isomer set: realised error at each cutoff within a stated band |
| 3 | Default kinase–substrate network: curated union, predictions optional; benchmark harness | The library matters more than the algorithm; Kinase Library substrates lowered performance. | benchmarKIN 2025 | M | AUROC on the perturbation collection must not fall below a recorded floor; the z-score is the baseline to beat |
| 4 | Power and sample size from pilot data | Section 4 shows what small studies cannot detect; users should learn it before the experiment. | Liu & Hwang 2007; Ding 2020 | M | Simulation: predicted vs realised power for sites and for kinases |
| 5 | Time-course module: spline moderated F on observed values, then early / late / sustained classes | Fits the existing machinery; dedicated longitudinal methods do not beat it under heavy missingness. | Välikangas 2022 | M | Simulated impulse shapes with missing values; a public EGF time course |
| 6 | Per-sample kinase scores | Needed for cohorts (association with phenotype, survival); the calibrated test is for a contrast only. | Practice in CPTAC studies | S–M | Agreement with the contrast-level score; null calibration by relabeling |
| 7 | Site annotation table (functional score, regulatory role, structural context) as optional downloads | Prioritisation within the regulated sites. | Ochoa 2020; Bludau 2022 | S–M | Enrichment of known regulatory sites among top-ranked hits |
| 8 | Missing-value diagnostics: detection probability curve per data set | States how intensity-dependent the missingness is; basis for limpa-style weights later. | Li & Smyth 2023 | M | Recovery of a simulated curve; comparison with limpa as a black box |
| 9 | Design diagnostics: batch–condition confounding, phospho–proteome sample identity | Cheap, prevents the errors no test can repair. | Proteogenomics practice | S–M | Simulated swaps and confounded designs |
| 10 | Export to CausalPath / PHONEMeS / CORNETO / PTMNavigator | Network inference without re-implementing it. | Section 5.4 | S | Round trip on a published example |
| 11 | Robust prior (`robust=True`) | Hypervariable sites inflate the prior and cost power. | Phipson 2016 | M | Against R limma as a black box |
| 12 | Mixed model per site (dream-style) as an alternative to the consensus correlation | Sites whose within-patient correlation differs from the consensus are mis-tested. | Hoffman & Roussos 2021 | L | Nested simulations; null splits of the cohort |
| 13 | Local mode for `pathway_enrichment` | Gene lists of unpublished experiments are uploaded today. | Audit | S | Same result as the web service on a public list |
| 14 | Occupancy module | High scientific value, thin evidence. | Section 5.6 | L | Stoichiometry series of Lou 2023 |

Not recommended: an in-package network-propagation method (use export), more imputation
methods (the tests no longer need them), an LLM-written report (the methods-text generator
covers the part that has to be exact).

---

## 7. Open points for the maintainer

**Behaviour changes that deserve a look before release**

- `missing="observed"` is the default: a matrix with `NaN` used to raise and is now tested.
  Results of existing impute-then-test scripts do not change.
- `diff_exp_anova(partial=True)` is the default; `min_obs_per_group=2`.
- `kinase_activity` has a `p_value` column; with `method="mlm"` the `fdr` column changes
  (it was the unadjusted p-value).
- `gsea` drops `NaN` statistics instead of raising; `pathway_enrichment` uses the tested
  rows as background.
- The imputers add `layers["is_imputed"]` and `uns["alphaphos"]["imputation"]`.
- The proteome long reader: rows without a Q-value are still dropped (an old comment said
  they were kept); they are now counted and reported. Keeping or dropping them is a
  decision.
- `kinase_activity_calibrated` defaults: 100 relabelings, `moderate=False`.
- `diff_exp_limma_observed_only` defaults to `imputer=None`; `imputer="hybrid"` reproduces
  earlier results (evidence in section 3.1).

All of these are listed under "Upgrade notes" of 0.25.1 in `CHANGELOG.md`.

**Found, not changed**

- `proteome/pairing.py`: two runs with the same well overwrite each other silently when
  phospho and proteome runs are paired (the file had uncommitted edits, so it was left
  alone).
- `wilson_lower_bound` computes the Jeffreys interval (5/5 → 0.62, 100/100 → 0.98), not the
  Wilson score interval (0.57, 0.96); thresholds were tuned on the former. The name or the
  computation should change; the docs now state the numbers the code gives.
- A QC panel title shows a flag threshold that precomputed tables ignore.
- The quickstart and the examples read `test_data/`, which is not in the repository.
- Empirical claims in `design-principles.md` cite scripts in a `scratchpad/` directory that
  does not exist in the repository; the orthology validation cites
  `scripts/orthology_audit.py`, which does not exist either. (The calibration numbers added
  with this assessment are reproduced by `docs/benchmark/calibration_benchmark.py`, which a
  unit test keeps runnable; the rows of the set-test table in section 4 other than the two
  kinase-activity rows come from a one-off audit and are not.)
- Dependencies that matter numerically have lower bounds only; `kinase-library` and
  `curve_curator` are in no extra.
- Bundled resources (site-set libraries, contaminant list, proteomes) carry no source,
  version, date or licence note. PhosphoSitePlus-derived content cannot be redistributed
  under a permissive licence; whether any bundled set derives from it should be checked.
- Aggregate numbers of a patient cohort appear in docstrings and docs as calibration
  evidence (no sample-level data); the maintainer decided to keep them.
- Anchors written in GitHub style in `design-principles.md` and two module pages do not
  resolve in the built documentation.

---

## 8. References

Verified against the publication page unless marked.

- Babur Ö et al. 2021. Causal interactions from proteomic profiles: molecular data meet pathway knowledge. *Patterns* 2:100257.
- Bayer FP, Gander M, Kuster B, The M. 2023. CurveCurator: a recalibrated F-statistic to assess, classify, and explore significance of dose–response curves. *Nat Commun*.
- Bekker-Jensen DB et al. 2020. Rapid and site-specific deep phosphoproteome profiling by data-independent acquisition without the need for spectral libraries. *Nat Commun* 11:787.
- Bludau I et al. 2022. The structural context of posttranslational modifications at a proteome-wide scale. *PLoS Biol* 20:e3001636. *(not read in full)*
- Chion M, Carapito C, Bertrand F. 2022. Accounting for multiple imputation-induced variability for differential analysis in mass spectrometry-based label-free quantitative proteomics. *PLoS Comput Biol* 18:e1010420.
- Demeulemeester N et al. 2024. msqrob2PTM: differential abundance and differential usage analysis of MS-based proteomics data at the posttranslational modification and peptidoform level. *Mol Cell Proteomics* 23:100708.
- Ding LJ et al. 2020. Comparison of statistical tests and power analysis for phosphoproteomic data. *J Proteome Res* 19:572–582.
- Dugourd A et al. 2021. Causal integration of multi-omics data with prior knowledge to generate mechanistic hypotheses. *Mol Syst Biol* 17:e9730. *(not read in full)*
- Gjerga E et al. 2021. PHONEMeS: efficient modeling of signaling networks derived from large-scale mass spectrometry data. *J Proteome Res* 20. *(not read in full)*
- Giudice G et al. 2024. phuEGO: a network-based method to reconstruct active signaling pathways from phosphoproteomics datasets. *Mol Cell Proteomics*. *(not read in full)*
- Goeman JJ, Bühlmann P. 2007. Analyzing gene expression data in terms of gene sets: methodological issues. *Bioinformatics* 23:980–987.
- Harris L, Fondrie WE, Oh S, Noble WS. 2023. Evaluating proteomics imputation methods with improved criteria. *J Proteome Res* 22:3427–3438.
- Hernández-Armenta C et al. 2017. Benchmarking substrate-based kinase activity inference using phosphoproteomic data. *Bioinformatics* 33:1845–1851.
- Hoffman GE, Roussos P. 2021. Dream: powerful differential expression analysis for repeated measures designs. *Bioinformatics* 37:192–201.
- Hogrebe A et al. 2018. Benchmarking common quantification strategies for large-scale phosphoproteomics. *Nat Commun* 9:1045.
- Jiang W et al. 2025. Deciphering the dark cancer phosphoproteome using machine-learned co-regulation of phosphosites. *Nat Commun*.
- Johnson JL et al. 2023. An atlas of substrate specificities for the human serine/threonine kinome. *Nature* 613:759–766.
- Kohler D et al. 2023. MSstatsPTM: statistical relative quantification of posttranslational modifications in bottom-up mass spectrometry-based proteomics. *Mol Cell Proteomics* 22:100477.
- Krug K et al. 2019. A curated resource for phosphosite-specific signature analysis. *Mol Cell Proteomics* 18:576–593.
- Li M, Smyth GK. 2023. Neither random nor censored: estimating intensity-dependent probabilities for missing values in label-free proteomics. *Bioinformatics* 39:btad200.
- Li M, Cobbold SA, Smyth GK. 2025. Quantification and differential analysis of mass spectrometry proteomics data with probabilistic recovery of information from missing values. bioRxiv 2025.04.28.651125. *(preprint; not read in full)*
- Liu P, Hwang JTG. 2007. Quick calculation for sample size while controlling false discovery rate with application to microarray analysis. *Bioinformatics* 23:739–746.
- Lou R et al. 2023. Benchmarking commonly used software suites and analysis workflows for DIA proteomics and phosphoproteomics. *Nat Commun* 14:94.
- Müller-Dott S et al. 2025. Comprehensive evaluation of phosphoproteomic-based kinase activity inference. *Nat Commun*. doi:10.1038/s41467-025-59779-y.
- Ochoa D et al. 2020. The functional landscape of the human phosphoproteome. *Nat Biotechnol* 38:365–373.
- Olsen JV et al. 2010. Quantitative phosphoproteomics reveals widespread full phosphorylation site occupancy during mitosis. *Sci Signal* 3:ra3. *(not read in full)*
- Peng H et al. 2024. Optimizing differential expression analysis for proteomics data via high-performing rules and ensemble inference. *Nat Commun* 15:3922.
- Phipson B et al. 2016. Robust hyperparameter estimation protects against hypervariable genes and improves power to detect differential expression. *Ann Appl Stat* 10:946–963.
- Ramsbottom KA et al. 2022. Method for independent estimation of the false localization rate for phosphoproteomics. *J Proteome Res* 21:1603–1615.
- Rodriguez-Mier P et al. 2025. Unifying multi-sample network inference from prior knowledge and omics data with CORNETO. *Nat Mach Intell*. *(not read in full)*
- Schumann Y et al. 2025. BERT. *Nat Commun*. *(not read in full)*
- Smyth GK. 2004. Linear models and empirical Bayes methods for assessing differential expression in microarray experiments. *Stat Appl Genet Mol Biol* 3:Article3.
- Smyth GK, Michaud J, Scott HS. 2005. Use of within-array replicate spots for assessing differential expression in microarray experiments. *Bioinformatics* 21:2067–2075.
- Välikangas T et al. 2022. Benchmarking tools for detecting longitudinal differential expression in proteomics data allows establishing a robust reproducibility optimization regression approach. *Nat Commun*.
- Voss H et al. 2022. HarmonizR enables data harmonization across independent proteomic datasets with appropriate handling of missing values. *Nat Commun* 13:3523. *(not read in full)*
- Wu D, Smyth GK. 2012. Camera: a competitive gene set test accounting for inter-gene correlation. *Nucleic Acids Res* 40:e133.
- Wu R et al. 2011. A large-scale method to measure absolute protein phosphorylation stoichiometries. *Nat Methods* 8:677–683. *(not read in full)*
- Yaron-Barir TM et al. 2024. The intrinsic substrate specificity of the human tyrosine kinome. *Nature*. *(not read in full)*
- Yilmaz S et al. 2021. Robust inference of kinase activity using functional networks. *Nat Commun* 12:1177.
- Zecha J et al. 2023. Decrypting drug actions and protein modifications by dose- and time-resolved proteomics. *Science* 380:93–101.
