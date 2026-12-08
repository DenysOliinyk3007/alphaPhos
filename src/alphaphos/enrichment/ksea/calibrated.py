"""Kinase activity with a null distribution measured on the data (``null="relabel"``).

:func:`alphaphos.enrichment.kinase_activity` scores a kinase by regressing
the site statistics on "is a substrate".  With ``null="independent"`` it
reads the score against a t-distribution, which assumes the sites are
independent.  They
are not: substrates of one kinase move together from sample to sample for
reasons that have nothing to do with the comparison, so the score of a kinase
varies more than the reference allows, and the more so the larger its
substrate set.

``null="relabel"`` (this module) keeps the score and replaces the
reference.  It measures how much every kinase score varies when nothing
differs between the groups:

1. fit the model and keep the residuals -- the data without the group and
   covariate effects, with the noise of every sample and its correlation
   between sites intact;
2. relabel the samples (whole patients / animals together, as
   :func:`alphaphos.stats.calibration_check` does), repeat the differential
   test on the residuals, score the kinases;
3. the mean square of a kinase's score over the relabelings is its null
   variance, and ``score / null_sd`` is read against a t-distribution.

**How many degrees of freedom.**  Not as many as there are relabelings.  A
kinase score is, to a good approximation, a fixed weighted sum of site
statistics, so testing it is a two-group comparison of one number per sample;
however many sites and relabelings go in, its null variance is learnt from
the independent units of the experiment minus the model terms (``df_units``:
10 for 6 vs 6 samples, 6 for 4 vs 4 patients).  Relabelling only evaluates
that variance.  When the relabelings are a sample of the distinct ones they
add a little noise (``1 / df = 1 / df_units + (1 - n / N) / n`` for ``n`` of
``N`` relabelings); when all of them are used they add none.  This is the
honest reason why a kinase needs a large score to be significant in a small
study -- and why the plain test, which counts thousands of sites as its
sample size, is so easily impressed.

**Borrowing strength between kinases** (``moderate=True``, off by default).
The null variances are shrunk towards their trend against substrate-set size
by the empirical-Bayes model that moderates site variances (Smyth 2004), and
the prior degrees of freedom are added.  This buys power in small studies and
costs the guarantee: it is right when the kinases resemble each other in how
much their scores vary, and too generous to the kinases that vary more than
the rest.

**Evidence.**  Measured as the share of kinases below a p-value threshold
when nothing differs, and as the share of such comparisons in which at least
one kinase reaches FDR 5 % (5 % would be nominal for both at p < 0.05):

- *Patient cohort, 115 comparisons between halves of the patients of one
  disease group, about 130 kinases each.*  Plain test: 17 % of kinases at
  p < 0.05, a kinase at FDR 5 % in 74 % of the comparisons.  This function:
  4 %, and one of the 115 comparisons.  With ``moderate=True``: 5 %, and
  10 % of the comparisons.
- *Simulation, 60 kinases with 5-80 substrates and within-set correlations
  between 0 and 0.5; 4 vs 4, 6 vs 6 and 10 vs 10 samples, 60-100 experiments
  per design, with 50 and with 100 relabelings.*  See the table in
  ``docs/modules/enrichment/ksea.md`` for the numbers per design; in short
  the default holds its level in every design (4.8-5.4 % of kinases at
  p < 0.05, false kinases among the hits 2.5-4.2 %), and ``moderate=True``
  is too generous at 4 vs 4 when the kinases differ this much (a hit in 16 %
  of the null experiments, 9.5 % false kinases among the hits).

Both are reproduced by ``docs/benchmark/calibration_benchmark.py``
(``null-splits --network`` and ``kinase-sim``).

Using residuals instead of the data matters: relabelled *data* still carry
the real group difference, mixed into both pseudo-groups, which inflates the
null spread of exactly the kinases that respond and caps their significance.

What the method assumes: the kinase score is approximately normal under the
null (it is a regression slope over many sites); the model terms describe
the systematic differences between samples; and the units that are relabelled
are exchangeable when nothing differs.  It does not make the *network* right:
a wrong substrate list gives a well-calibrated answer to the wrong question.
"""

from __future__ import annotations

import logging
import numbers
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.enrichment.ksea._scores import (
    collapse_variants,
    membership_matrix,
    score_kinases,
)
from alphaphos.enrichment.ksea.activity import (
    _canonicalise_site_ids,
    _network_provenance,
    _resolve_network,
    _score_table,
    independent_table,
)

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

__all__ = ["kinase_activity_calibrated", "kinase_activity_from_samples"]

_NULL_LAYER = "__null_residuals__"
_NULL_COLUMN = "__null_label__"
# Fewer relabelings than this cannot estimate a standard deviation worth using.
_MIN_RELABELINGS = 5
# A kinase needs this many tested substrates in a relabelled data set for its score to count.
_MIN_SUBSTRATES_IN_DRAW = 3


def _unit_level_df(design: np.ndarray, units: np.ndarray | None, scheme: str) -> int:
    """Residual degrees of freedom at the level of the units that are relabelled."""
    n = design.shape[0]
    if scheme == "samples" or units is None:
        return n - int(np.linalg.matrix_rank(design))
    codes = pd.factorize(units)[0]
    indicator = np.zeros((n, int(codes.max()) + 1))
    indicator[np.arange(n), codes] = 1.0
    if scheme == "units":
        # Between units: one row of design means per unit.
        unit_means = (indicator.T @ design) / indicator.sum(axis=0)[:, None]
        return indicator.shape[1] - int(np.linalg.matrix_rank(unit_means))
    # Within units: what is left after the unit means are taken out.
    return n - int(np.linalg.matrix_rank(np.hstack([design, indicator])))


def kinase_activity_from_samples(
    adata: ad.AnnData,
    *,
    null: str,
    method: str,
    stat_col: str,
    network: str | pd.DataFrame,
    min_substrates: int,
    organism: str,
    cache_path: str | Path | None,
    condition_column: str | None,
    contrast: tuple[str, str] | None,
    covariates: list[str] | None,
    block_column: str | None,
    block_model: str,
    unit_column: str | None,
    layer: str | None,
    advanced: dict | None,
    missing: str,
    min_obs_per_group: int,
    n_permutations: int,
    moderate: bool,
    seed: int,
) -> pd.DataFrame:
    """The AnnData path of :func:`alphaphos.enrichment.kinase_activity`.

    Runs the differential test of ``contrast`` on the samples of its two
    levels, scores the kinases, and tests the score against independent sites
    (``null="independent"``) or against its spread over relabelled residuals
    (``null="relabel"``, see the module notes).
    """
    from alphaphos.stats._observed import as_intensity_matrix, check_block_args
    from alphaphos.stats.design import design_matrix
    from alphaphos.stats.diagnostics import _relabelings
    from alphaphos.stats.diff_exp import diff_exp
    from alphaphos.stats.linear_model_observed import residuals_observed

    if condition_column is None or contrast is None:
        raise ValueError(
            "kinase_activity on an AnnData needs condition_column= and contrast=(treatment, "
            "control): it runs the differential test itself."
        )
    if (
        isinstance(contrast, str)
        or not isinstance(contrast, (tuple, list))
        or len(contrast) != 2
        or any(isinstance(level, (tuple, list)) for level in contrast)
    ):
        raise ValueError(
            f"contrast must be one (treatment, control) pair; got {contrast!r}. For several "
            "contrasts, call kinase_activity once per contrast."
        )
    if stat_col not in ("t_stat", "log2fc"):
        raise ValueError(f"stat_col must be 't_stat' or 'log2fc'; got {stat_col!r}")
    if null == "independent" and (unit_column is not None or moderate):
        raise ValueError(
            "unit_column and moderate describe the relabelled null; they need null='relabel'."
        )
    if null == "relabel":
        if isinstance(n_permutations, bool) or not isinstance(n_permutations, numbers.Integral):
            raise ValueError(f"n_permutations must be an integer; got {n_permutations!r}")
        if n_permutations < _MIN_RELABELINGS:
            raise ValueError(f"n_permutations must be >= {_MIN_RELABELINGS}; got {n_permutations}")
    check_block_args(block_column, block_model)
    treatment, control = str(contrast[0]), str(contrast[1])
    if treatment == control:
        raise ValueError("treatment and control must be different levels.")
    for name, column in (
        ("condition_column", condition_column),
        ("block_column", block_column),
        ("unit_column", unit_column),
    ):
        if column is not None and column not in adata.obs.columns:
            raise KeyError(f"{name} {column!r} not in adata.obs")
    if unit_column is None:
        unit_column = block_column
    labels = adata.obs[condition_column].astype(str)
    absent = [lv for lv in (treatment, control) if lv not in set(labels)]
    if absent:
        raise ValueError(
            f"level(s) {absent} not in adata.obs[{condition_column!r}]: {sorted(set(labels))}"
        )

    sub = adata[labels.isin([treatment, control]).to_numpy()].copy()
    is_treatment = (sub.obs[condition_column].astype(str) == treatment).to_numpy()
    units = None if unit_column is None else sub.obs[unit_column].astype(str).to_numpy()
    if null == "relabel":
        rng = np.random.default_rng(seed)
        scheme, n_available, relabelings = _relabelings(is_treatment, units, n_permutations, rng)
        if len(relabelings) < _MIN_RELABELINGS:
            raise ValueError(
                f"null='relabel' needs at least {_MIN_RELABELINGS} distinct relabelings of the "
                f"samples to measure the null spread; this design allows {n_available} "
                f"({int(is_treatment.sum())} vs {int((~is_treatment).sum())} samples"
                f"{'' if unit_column is None else f', units from {unit_column!r}'}). "
                "Use null='independent' and read the scores as a ranking."
            )

    net = _resolve_network(network, organism=organism, cache_path=cache_path)
    test = {
        "covariates": covariates,
        "block_column": block_column,
        "block_model": block_model,
        "advanced": advanced,
        "missing": missing,
        "min_obs_per_group": min_obs_per_group,
    }
    test_provenance = {
        "condition_column": condition_column,
        "treatment": treatment,
        "control": control,
        "covariates": tuple(covariates or ()),
        "block_column": block_column,
        "block_model": block_model if block_column is not None else None,
    }
    package_logger = logging.getLogger("alphaphos")
    previous_level = package_logger.level

    # ---- the real test
    real = diff_exp(
        sub,
        condition_column=condition_column,
        contrasts={"contrast": (treatment, control)},
        layer=layer,
        **test,
    )["contrast"]
    random_block = block_column is not None and block_model == "random"
    rho = real.attrs.get("block_correlation") if random_block else None

    if null == "independent":
        result, provenance = _score_table(
            real,
            stat_col=stat_col,
            key_column=None,
            net=net,
            method=method,
            min_substrates=min_substrates,
        )
        provenance.update(_network_provenance(network, organism))
        provenance.update(test_provenance, block_correlation=rho)
        result.attrs["provenance"] = provenance
        return result

    # ---- site ids and substrate membership
    keys = pd.Series(sub.var_names)
    canonical, n_input, _ = _canonicalise_site_ids(keys)
    if canonical.empty:
        raise ValueError(
            f"No site id of adata.var_names could be read ({n_input} names). Expected "
            "'Protein|Gene|Site|Multiplicity' keys or 'Protein_AApos' ids."
        )
    site_ids, group_of_matched = np.unique(canonical.to_numpy().astype(str), return_inverse=True)
    group = np.full(sub.n_vars, -1, dtype=np.int64)
    group[canonical.index.to_numpy()] = group_of_matched
    membership, kinases = membership_matrix(net, site_ids)
    if membership.nnz == 0:
        raise ValueError(
            f"No overlap between the {len(site_ids)} site ids and the network targets "
            f"({net['target'].nunique()} targets). Check that the network uses the same "
            "site-id format."
        )

    # ---- residuals, each feature back at its own mean intensity (the variance
    # prior follows intensity, and the test refuses data that are not log-scale)
    X = as_intensity_matrix(
        sub.X if layer is None else sub.layers[layer],
        where=f"layer={layer!r}" if layer else "adata.X",
    )
    dm = design_matrix(
        sub,
        condition_column=condition_column,
        covariates=covariates,
        block_column=None if random_block else block_column,
    )
    df_units = _unit_level_df(dm.frame.to_numpy(), units, scheme)
    if df_units < 1:
        raise ValueError(
            "The design leaves no residual degrees of freedom between the units that are "
            "relabelled, so the null spread of a kinase score cannot be estimated."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # features never observed
        feature_mean = np.nanmean(X, axis=0)
    residuals = residuals_observed(X, dm.frame.to_numpy()) + feature_mean[None, :]
    null_data = sub.copy()
    null_data.layers[_NULL_LAYER] = residuals

    # ---- relabelled tests
    site_stats = np.full((1 + len(relabelings), sub.n_vars), np.nan)
    site_stats[0] = real[stat_col].to_numpy(dtype=float)
    used = np.zeros(len(relabelings), dtype=bool)
    package_logger.setLevel(logging.ERROR)
    try:
        for b, flags in enumerate(relabelings):
            null_data.obs[_NULL_COLUMN] = np.where(flags, "treatment", "control")
            try:
                table = diff_exp(
                    null_data,
                    condition_column=_NULL_COLUMN,
                    contrasts={"contrast": ("treatment", "control")},
                    layer=_NULL_LAYER,
                    block_correlation=rho,
                    **test,
                )["contrast"]
            except ValueError:
                continue  # the relabelled design cannot be fitted (label = covariate)
            site_stats[1 + b] = table[stat_col].to_numpy(dtype=float)
            used[b] = True
    finally:
        package_logger.setLevel(previous_level)
    if int(used.sum()) < _MIN_RELABELINGS:
        raise ValueError(
            f"Only {int(used.sum())} of {len(relabelings)} relabelled designs could be fitted; "
            f"at least {_MIN_RELABELINGS} are needed."
        )
    site_stats = site_stats[np.r_[True, used]]

    # ---- kinase scores
    per_site = collapse_variants(site_stats, group, len(site_ids))
    scored = score_kinases(
        per_site, membership, kinases, method=method, min_substrates=min_substrates
    )
    score = scored.scores[0]
    null_scores = np.where(
        scored.n_substrates[1:] >= _MIN_SUBSTRATES_IN_DRAW, scored.scores[1:], np.nan
    )
    n_null = np.isfinite(null_scores).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        null_var = np.nansum(null_scores**2, axis=0) / n_null
        # The variance is learnt from the units.  Relabelings that are a sample
        # of the distinct ones add sampling noise (relative variances add up);
        # all of them add none.
        sampling = np.clip(1.0 - n_null / float(n_available), 0.0, 1.0) / n_null
        df_own = 1.0 / (1.0 / df_units + sampling)
    enough = (n_null >= _MIN_RELABELINGS) & np.isfinite(null_var) & (null_var > 0)
    null_var = np.where(enough, null_var, np.nan)
    df_own = np.where(enough, df_own, 0.0)
    moderated_var, df_total = null_var.copy(), df_own.copy()
    prior_df: float | None = None
    if moderate and int(enough.sum()) >= 3:
        from alphaphos.stats.moderated import fit_f_dist, moderate_variance

        prior = fit_f_dist(
            null_var,
            residual_df=df_own,
            covariate=np.log(scored.n_substrates[0]),
            method="ml",
        )
        moderated_var, df_total = moderate_variance(null_var, residual_df=df_own, prior=prior)
        prior_df = float(prior.prior_df)
    with np.errstate(invalid="ignore", divide="ignore"):
        calibrated = score / np.sqrt(moderated_var)
    enough &= np.isfinite(calibrated)
    p_value = np.full(score.shape, np.nan)
    finite_df = enough & np.isfinite(df_total)
    p_value[finite_df] = 2.0 * stats.t.sf(np.abs(calibrated[finite_df]), df_total[finite_df])
    gaussian = enough & ~np.isfinite(df_total)
    p_value[gaussian] = 2.0 * stats.norm.sf(np.abs(calibrated[gaussian]))
    fdr = np.full(score.shape, np.nan)
    if enough.any():
        fdr[enough] = stats.false_discovery_control(p_value[enough], method="bh")
    # What a single responding kinase needs: BH passes the smallest of n
    # p-values at 0.05 / n.
    n_tested = int(enough.sum())
    typical_df = float(np.median(df_total[enough])) if n_tested else float("nan")
    if n_tested and np.isfinite(typical_df):
        score_needed = float(stats.t.isf(0.05 / n_tested / 2.0, typical_df))
    elif n_tested:
        score_needed = float(stats.norm.isf(0.05 / n_tested / 2.0))
    else:
        score_needed = float("nan")
    naive = independent_table(scored.kinases, score, scored.df[0], scored.n_substrates[0])
    naive = naive.set_index("kinase").reindex(scored.kinases)

    result = pd.DataFrame(
        {
            "kinase": scored.kinases,
            "score": score,
            "null_sd": np.sqrt(null_var),
            "null_sd_moderated": np.where(enough, np.sqrt(moderated_var), np.nan),
            "score_calibrated": np.where(enough, calibrated, np.nan),
            "df": np.where(enough, df_total, np.nan),
            "p_value": p_value,
            "fdr": fdr,
            "p_value_naive": naive["p_value"].to_numpy(),
            "fdr_naive": naive["fdr"].to_numpy(),
            "n_substrates": scored.n_substrates[0].astype(int),
            "n_null": n_null.astype(int),
            "direction": np.where(score >= 0, "up", "down"),
        }
    )
    result = result.sort_values(["p_value", "kinase"], kind="stable").reset_index(drop=True)
    n_sites_used = int(np.isfinite(per_site[0]).sum())
    result.attrs["provenance"] = {
        "method": method,
        "null": "relabel",
        "engine": "alphaphos",
        **_network_provenance(network, organism),
        "stat_col": stat_col,
        "min_substrates": int(min_substrates),
        **test_provenance,
        "block_correlation": rho,
        "unit_column": unit_column,
        "scheme": scheme,
        "n_distinct_relabelings": int(n_available),
        "n_relabelings_used": int(used.sum()),
        "n_relabelings_skipped": int((~used).sum()),
        "df_units": int(df_units),
        "moderate": bool(moderate),
        "prior_df": prior_df,
        "n_input_sites": int(n_input),
        "n_sites_tested": int(np.isfinite(site_stats[0]).sum()),
        "n_sites_used": n_sites_used,
        "n_kinases_tested": len(result),
        "identical_substrate_sets": scored.identical,
        "median_null_sd": float(np.nanmedian(np.sqrt(null_var))),
        "score_needed_for_fdr_0.05": score_needed,
        "seed": int(seed),
    }
    logger.info(
        "kinase_activity(null='relabel'): %d kinases, %d relabelings (%s, %d distinct exist); "
        "median null SD of the score %.2f (1 = the independent-sites reference is right); "
        "p < 0.05: %d relabel vs %d independent. With %.1f degrees of freedom a single kinase "
        "needs |score_calibrated| > %.1f to reach FDR 5 %%; the largest here is %.1f.",
        len(result),
        int(used.sum()),
        scheme,
        n_available,
        result.attrs["provenance"]["median_null_sd"],
        int((result["p_value"] < 0.05).sum()),
        int((result["p_value_naive"] < 0.05).sum()),
        typical_df,
        score_needed,
        float(np.nanmax(np.abs(result["score_calibrated"]))) if n_tested else float("nan"),
    )
    return result


def kinase_activity_calibrated(
    adata: ad.AnnData,
    *,
    condition_column: str,
    comparison: tuple[str, str],
    network: str | pd.DataFrame = "omnipath",
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    unit_column: str | None = None,
    stat_col: Literal["t_stat", "log2fc"] = "t_stat",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    cache_path: str | Path | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    n_permutations: int = 100,
    moderate: bool = False,
    seed: int = 0,
) -> pd.DataFrame:
    """Deprecated: use ``kinase_activity(adata, null="relabel", contrast=...)``.

    Same arguments as before (``comparison`` is the ``contrast``); the result
    is that of :func:`alphaphos.enrichment.kinase_activity` with
    ``null="relabel"``.  Removed in 0.27.
    """
    warnings.warn(
        "kinase_activity_calibrated is deprecated and will be removed in alphaPhos 0.27; "
        "use kinase_activity(adata, null='relabel', contrast=(treatment, control), ...).",
        DeprecationWarning,
        stacklevel=2,
    )
    from alphaphos.enrichment.ksea.activity import kinase_activity

    return kinase_activity(
        adata,
        null="relabel",
        method="ulm",
        stat_col=stat_col,
        network=network,
        min_substrates=min_substrates,
        organism=organism,
        cache_path=cache_path,
        condition_column=condition_column,
        contrast=comparison,
        covariates=covariates,
        block_column=block_column,
        block_model=block_model,
        unit_column=unit_column,
        layer=layer,
        advanced=advanced,
        missing=missing,
        min_obs_per_group=min_obs_per_group,
        n_permutations=n_permutations,
        moderate=moderate,
        seed=seed,
    )
