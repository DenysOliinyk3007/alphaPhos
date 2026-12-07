"""Kinase activity with a null distribution measured on the data.

:func:`alphaphos.enrichment.kinase_activity` scores a kinase by regressing
the site statistics on "is a substrate" and reads the slope's t-value against
a t-distribution.  That reference assumes the sites are independent.  They
are not: substrates of one kinase move together from sample to sample for
reasons that have nothing to do with the comparison, so the score of a kinase
varies more than the reference allows, and the more so the larger its
substrate set.

:func:`kinase_activity_calibrated` keeps the score and replaces the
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
from scipy import sparse, stats

from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.enrichment.ksea.activity import _canonicalise_site_ids, _resolve_network

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

__all__ = ["kinase_activity_calibrated"]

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


def _collapse_variants(values: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """Per site id, the statistic of largest magnitude among its key variants.

    ``values`` is (n_draws, n_keys) with ``NaN`` for untested keys; ``group``
    maps every key to its site id (``-1``: no usable id).  Mirrors
    :func:`alphaphos.enrichment.kinase_activity`, which keeps the strongest of
    the multiplicity variants of a site.
    """
    keep = group >= 0
    order = np.argsort(group[keep], kind="stable")
    sorted_group = group[keep][order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    present = sorted_group[starts]
    block = values[:, keep][:, order]
    positive = np.where(block > 0, block, -np.inf)
    negative = np.where(block < 0, -block, -np.inf)
    zero = np.where(block == 0, 0.0, -np.inf)
    pos = np.maximum.reduceat(positive, starts, axis=1)
    neg = np.maximum.reduceat(negative, starts, axis=1)
    has_zero = np.maximum.reduceat(zero, starts, axis=1) == 0.0
    best = np.where(pos >= neg, pos, -neg)
    best = np.where(np.isfinite(best), best, np.where(has_zero, 0.0, np.nan))
    out = np.full((values.shape[0], n_groups), np.nan)
    out[:, present] = best
    return out


def _ulm_scores(values: np.ndarray, membership: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """ULM score of every kinase in every row of ``values``.

    The score is the t-value of the slope of ``statistic ~ weight`` over the
    tested sites of a row (weight 0 for non-substrates), as decoupler's ULM.
    Returns ``(scores, n_substrates)``, both (n_rows, n_kinases).
    """
    tested = np.isfinite(values)
    y = np.where(tested, values, 0.0)
    mask = tested.astype(np.float64)
    n = mask.sum(axis=1, keepdims=True)
    sum_y = y.sum(axis=1, keepdims=True)
    sum_yy = (y * y).sum(axis=1, keepdims=True)
    sum_x = np.asarray((membership.T @ mask.T).T)
    sum_xx = np.asarray((membership.multiply(membership).T @ mask.T).T)
    sum_xy = np.asarray((membership.T @ y.T).T)
    n_substrates = np.asarray(((membership != 0).astype(np.float64).T @ mask.T).T)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sum_xy - sum_x * sum_y / n
        var_x = sum_xx - sum_x**2 / n
        var_y = sum_yy - sum_y**2 / n
        r = cov / np.sqrt(var_x * var_y)
        r = np.clip(r, -1.0, 1.0)
        scores = r * np.sqrt((n - 2.0) / ((1.0 - r) * (1.0 + r)))
    scores[~np.isfinite(scores)] = np.nan
    return scores, n_substrates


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
    """Kinase activity (ULM score) with p-values calibrated on the data.

    Runs the differential test of ``comparison`` itself -- it needs the
    samples, not only a result table -- then scores every kinase and measures
    the null spread of that score on relabelled residuals (see the module
    notes).

    Parameters
    ----------
    adata
        Samples x sites, log2 intensities in ``layer``, ``NaN`` = not measured.
    condition_column, comparison, covariates, block_column, block_model, layer,
    advanced, missing, min_obs_per_group
        The differential test, as in :func:`alphaphos.diff_exp_limma_contrasts`;
        ``comparison`` is ``(treatment, control)`` and only the samples of
        these two levels are used.
    unit_column
        ``obs`` column of the independent experimental units (patient,
        animal, culture).  Labels are moved between whole units.  Defaults to
        ``block_column``; without either, every sample is its own unit.
    network
        As in :func:`alphaphos.enrichment.kinase_activity`.
    stat_col
        Site statistic that is regressed on substrate membership:
        ``"t_stat"`` (default) or ``"log2fc"``.
    min_substrates
        Minimum number of tested substrates of a kinase.
    n_permutations
        Relabelings used to measure the null spread (default 100).  Fewer are
        used when the design has fewer distinct ones; at least 5 are needed
        (3 vs 3 units allow 9).  Each one costs one differential test.  More
        relabelings bring ``df`` closer to ``df_units`` (10 vs 10 samples,
        ``df_units`` 18: 13 with 50, 15 with 100, 17 with 500); in
        simulation 100 instead of 50 changed the power by 0-3 percentage
        points.
    moderate
        ``False`` (default) tests every kinase on its own null variance.
        ``True`` shrinks the null variances towards their trend against the
        number of substrates and adds the prior degrees of freedom: more
        power in small studies, at the price of an assumption (the kinases
        resemble each other in how much their scores vary) that the data of
        a small study cannot check.  See the module notes for what it cost
        on null data.
    seed
        Seed of the choice of relabelings.

    Returns
    -------
    pandas.DataFrame, one row per kinase, sorted by ``p_value``:

    - ``kinase``
    - ``score`` -- the ULM score, identical to
      :func:`~alphaphos.enrichment.kinase_activity` on the same test
    - ``null_sd`` -- standard deviation of that score over the relabelings.
      1 would mean the plain test is right; ``null_sd ** 2`` is the factor by
      which correlated substrates inflate the variance of this kinase's score
    - ``null_sd_moderated`` -- after shrinkage towards the trend with
      ``moderate=True``; otherwise equal to ``null_sd``
    - ``score_calibrated`` -- ``score / null_sd_moderated``
    - ``df`` -- degrees of freedom of the reference t-distribution: those of
      the units (``df_units`` in the provenance), a little fewer when the
      relabelings are a sample of the distinct ones, plus the prior's with
      ``moderate=True``
    - ``p_value``, ``fdr`` -- from ``score_calibrated``; Benjamini-Hochberg
    - ``p_value_naive``, ``fdr_naive`` -- what the plain ULM test gives
    - ``n_substrates`` -- tested substrates
    - ``n_null`` -- relabelings in which the kinase could be scored
    - ``direction`` -- ``"up"`` / ``"down"``

    ``.attrs["provenance"]`` records the relabeling scheme, how many distinct
    relabelings exist, how many were used or skipped, ``df_units``, the prior
    of the moderation, the within-block correlation, the median ``null_sd``,
    the number of sites, and ``score_needed_for_fdr_0.05``: the
    ``|score_calibrated|`` a kinase needs to reach FDR 5 % when it is the
    only one that responds.  In a small study that number is large; scores
    below it are a ranking, not a finding.

    Raises
    ------
    ValueError
        If the design allows fewer than 5 distinct relabelings, or the
        arguments do not describe a two-level comparison.
    """
    from alphaphos.stats._observed import as_intensity_matrix, check_block_args
    from alphaphos.stats.design import design_matrix
    from alphaphos.stats.diagnostics import _relabelings
    from alphaphos.stats.diff_exp import diff_exp_limma_contrasts
    from alphaphos.stats.linear_model_observed import residuals_observed

    if stat_col not in ("t_stat", "log2fc"):
        raise ValueError(f"stat_col must be 't_stat' or 'log2fc'; got {stat_col!r}")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, numbers.Integral):
        raise ValueError(f"n_permutations must be an integer; got {n_permutations!r}")
    if n_permutations < _MIN_RELABELINGS:
        raise ValueError(f"n_permutations must be >= {_MIN_RELABELINGS}; got {n_permutations}")
    check_block_args(block_column, block_model)
    treatment, control = str(comparison[0]), str(comparison[1])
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
    rng = np.random.default_rng(seed)
    scheme, n_available, relabelings = _relabelings(is_treatment, units, n_permutations, rng)
    if len(relabelings) < _MIN_RELABELINGS:
        raise ValueError(
            f"kinase_activity_calibrated needs at least {_MIN_RELABELINGS} distinct relabelings "
            f"of the samples to measure the null spread; this design allows {n_available} "
            f"({int(is_treatment.sum())} vs {int((~is_treatment).sum())} samples"
            f"{'' if unit_column is None else f', units from {unit_column!r}'}). "
            "Use kinase_activity and read its scores as a ranking."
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
    package_logger = logging.getLogger("alphaphos")
    previous_level = package_logger.level

    # ---- the real test
    real = diff_exp_limma_contrasts(
        sub,
        condition_column=condition_column,
        contrasts={"contrast": (treatment, control)},
        layer=layer,
        **test,
    )["contrast"]
    random_block = block_column is not None and block_model == "random"
    rho = real.attrs.get("block_correlation") if random_block else None

    # ---- site ids and substrate membership
    keys = pd.Series(sub.var_names, index=sub.var_names)
    canonical, n_input, _ = _canonicalise_site_ids(keys)
    if canonical.empty:
        raise ValueError(
            f"No site id of adata.var_names could be read ({n_input} names). Expected "
            "'Protein|Gene|Site|Multiplicity' keys or 'Protein_AApos' ids."
        )
    site_ids, group_of_matched = np.unique(canonical.to_numpy().astype(str), return_inverse=True)
    group = np.full(sub.n_vars, -1, dtype=np.int64)
    group[sub.var_names.get_indexer(canonical.index)] = group_of_matched
    position = {site: i for i, site in enumerate(site_ids)}
    edges = net.loc[net["target"].isin(position)].drop_duplicates(["source", "target"])
    if edges.empty:
        raise ValueError(
            f"No overlap between the {len(site_ids)} site ids and the network targets "
            f"({net['target'].nunique()} targets). Check that the network uses the same "
            "site-id format."
        )
    kinases = np.array(sorted(edges["source"].astype(str).unique()))
    column = {kinase: j for j, kinase in enumerate(kinases)}
    weights = edges["weight"].to_numpy(dtype=float) if "weight" in edges.columns else 1.0
    membership = sparse.csr_matrix(
        (
            np.broadcast_to(weights, (len(edges),)).astype(float),
            (
                [position[t] for t in edges["target"]],
                [column[str(s)] for s in edges["source"]],
            ),
        ),
        shape=(len(site_ids), len(kinases)),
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
    null = sub.copy()
    null.layers[_NULL_LAYER] = residuals

    # ---- relabelled tests
    site_stats = np.full((1 + len(relabelings), sub.n_vars), np.nan)
    site_stats[0] = real[stat_col].to_numpy(dtype=float)
    used = np.zeros(len(relabelings), dtype=bool)
    package_logger.setLevel(logging.ERROR)
    try:
        for b, flags in enumerate(relabelings):
            null.obs[_NULL_COLUMN] = np.where(flags, "treatment", "control")
            try:
                table = diff_exp_limma_contrasts(
                    null,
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
    per_site = _collapse_variants(site_stats, group, len(site_ids))
    scores, n_substrates = _ulm_scores(per_site, membership)
    keep = n_substrates[0] >= min_substrates
    if not keep.any():
        raise ValueError(
            f"No kinase has {min_substrates} tested substrates "
            f"(most: {int(n_substrates[0].max())})."
        )
    score = scores[0, keep]
    null_scores = np.where(
        n_substrates[1:, keep] >= _MIN_SUBSTRATES_IN_DRAW, scores[1:, keep], np.nan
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
            covariate=np.log(n_substrates[0, keep]),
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
    n_sites_used = int(np.isfinite(per_site[0]).sum())
    p_naive = 2.0 * stats.t.sf(np.abs(score), n_sites_used - 2)
    finite_naive = np.isfinite(p_naive)
    fdr_naive = np.full(score.shape, np.nan)
    if finite_naive.any():
        fdr_naive[finite_naive] = stats.false_discovery_control(p_naive[finite_naive], method="bh")

    result = pd.DataFrame(
        {
            "kinase": kinases[keep],
            "score": score,
            "null_sd": np.sqrt(null_var),
            "null_sd_moderated": np.where(enough, np.sqrt(moderated_var), np.nan),
            "score_calibrated": np.where(enough, calibrated, np.nan),
            "df": np.where(enough, df_total, np.nan),
            "p_value": p_value,
            "fdr": fdr,
            "p_value_naive": p_naive,
            "fdr_naive": fdr_naive,
            "n_substrates": n_substrates[0, keep].astype(int),
            "n_null": n_null.astype(int),
            "direction": np.where(score >= 0, "up", "down"),
        }
    )
    result = result.sort_values(["p_value", "kinase"], kind="stable").reset_index(drop=True)
    network_label = network if isinstance(network, str) else "user_supplied"
    result.attrs["provenance"] = {
        "method": "ulm_calibrated",
        "network": network_label,
        "organism": organism if network_label == "omnipath" else None,
        "stat_col": stat_col,
        "min_substrates": int(min_substrates),
        "condition_column": condition_column,
        "treatment": treatment,
        "control": control,
        "covariates": tuple(covariates or ()),
        "block_column": block_column,
        "block_model": block_model if block_column is not None else None,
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
        "median_null_sd": float(np.nanmedian(np.sqrt(null_var))),
        "score_needed_for_fdr_0.05": score_needed,
        "seed": int(seed),
    }
    logger.info(
        "kinase_activity_calibrated: %d kinases, %d relabelings (%s, %d distinct exist); median "
        "null SD of the score %.2f (1 = plain ULM is right); p < 0.05: %d calibrated vs %d plain. "
        "With %.1f degrees of freedom a single kinase needs |score_calibrated| > %.1f to reach "
        "FDR 5 %%; the largest here is %.1f.",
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
