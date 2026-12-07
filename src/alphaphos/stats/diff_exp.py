"""Differential testing entry points.

* :func:`diff_exp` -- moderated t-tests for one or several contrasts
  ``(treatment, control)``.  One contrast returns one table; a list or dict
  of contrasts returns ``{name: table}``.
* :func:`diff_exp_anova` -- moderated F-test across all levels.
* :func:`anova_hits` -- split an F-test table into ORA hits / background.
* :func:`diff_exp_limma` / :func:`diff_exp_limma_contrasts` -- old names,
  deprecated in 0.25.2 and removed in 0.27.  They call :func:`diff_exp`.

Everything runs on alphaPhos's own implementation of limma's moderated
statistics (Smyth 2004; :mod:`alphaphos.stats.linear_model` for complete
matrices, :mod:`alphaphos.stats.linear_model_observed` for missing values).
No optional dependency is needed.  On complete matrices the moderated t,
p-values, prior and ``B`` agree with inmoose's limma port to ~1e-9
(``tests/unit/test_stats_moderated.py``,
``docs/benchmark/inmoose_parity_egf.py``).  The F p-value follows limma
(``pf(F, rank, df_prior + df_residual)``); inmoose 0.9.1 reports the
chi-square limit there (``df2 = inf``), which is anti-conservative.

Missing values
--------------
A matrix with ``NaN`` is tested as it is (``missing="observed"``, the
default): every feature is fitted on the samples in which it was observed,
with its own residual df, and a contrast the observed samples cannot identify
comes back as ``NaN`` -- nothing is imputed
(:mod:`alphaphos.stats.linear_model_observed`, validated against R limma).
Values of a condition level in which a feature was seen fewer than
``min_obs_per_group`` times are set aside.  Such tables carry
``df_residual``, ``n_observed_treatment`` and ``n_observed_control`` and no
``B``.  ``missing="raise"`` refuses a matrix with ``NaN``.

Repeated measures
-----------------
``block_column`` with ``block_model="random"`` treats the block (patient,
donor, animal) as a random effect: the within-block correlation is estimated
across features (limma's ``duplicateCorrelation``) and enters the fit.  This
is the only valid model when the condition varies BETWEEN blocks -- e.g.
diseased vs healthy donors with several samples per donor; ``"fixed"`` is not
estimable there, and leaving the block out counts the samples of one donor as
independent replicates.

Result columns (per-contrast tables):

* ``log2fc``   -- ``mean(treatment) - mean(control)`` on the input layer's scale.
* ``se``       -- moderated standard error of ``log2fc`` (``log2fc / t_stat``).
* ``t_stat``   -- moderated t-statistic.
* ``p_value``  -- p-value from the moderated t-test.
* ``fdr``      -- Benjamini-Hochberg adjusted p-value across all sites.
* ``B``        -- log-odds that the site changes (limma's ``B``); complete
  matrices only.
* ``ave_expr`` -- mean of the values across the samples in the fit.
* ``df_moderated``, ``prior_variance`` -- moderated df and the site's
  empirical-Bayes prior variance.

The returned DataFrame is indexed by ``adata.var_names`` (input order
preserved).  ``.attrs`` carries a ``contrast_direction`` note stating
the sign convention.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from alphaphos.constants import (
    LAYER_INTENSITY_LOG2,
    LAYER_INTENSITY_LOG2_PRECOMBAT,
    LAYER_IS_IMPUTED,
    LOG_SCALE_MEDIAN_CEILING,
    MIN_REPLICATES_WARNING,
    UNS_ALPHAPHOS,
    UNS_BATCH_CORRECTION,
    UNS_IMPUTATION,
)

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)


DEFAULT_STATS_SETTINGS: dict = {
    # limma-trend: prior variance follows a spline in average log-intensity.
    # MS residual variance falls steeply with intensity (EGF HeLa: residual SD
    # 0.33 -> 0.16 from the lowest to the highest quintile), so the constant
    # prior is misspecified; on by default since 0.24.
    "trend": True,
    # Phipson 2016 robust prior: not implemented.  Kept so that robust=True
    # fails fast with a clear message.
    "robust": False,
}

# The version in which the deprecated names stop working.
_ALIAS_REMOVAL_VERSION = "0.27"


def diff_exp(
    adata: ad.AnnData,
    *,
    condition_column: str,
    contrasts: tuple[str, str] | list[tuple[str, str]] | dict[str, tuple[str, str]],
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    block_correlation: float | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    joint: bool = True,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    advanced: dict | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Moderated t-tests (limma) for one or several contrasts.

    Parameters
    ----------
    adata : AnnData
        Shape ``(n_samples, n_sites)``.  Values must be log-scale; ``NaN``
        marks a missing value (see ``missing``).
    condition_column : str
        Column in ``adata.obs`` that holds the group label.
    contrasts : (treatment, control), list of them, or {name: (treatment, control)}
        What to compare.  ``log2fc = mean(treatment) - mean(control)``;
        positive means higher in ``treatment``.

        - One tuple ``("EGF", "ctrl")`` returns one DataFrame.
        - A list of tuples returns ``{"EGF_vs_ctrl": DataFrame, ...}``.
        - A dict ``{name: (treatment, control)}`` returns ``{name: DataFrame}``.
    covariates : list of str, optional
        Further ``adata.obs`` columns as additive fixed effects (batch, run,
        plate): ``~ 0 + condition + covariate_1 + ...``.  Text columns are
        dummy-coded; float columns enter as one numeric column.
    block_column : str, optional
        Block factor (patient, donor, animal); see ``block_model``.
    block_model : {"fixed", "random"}
        - ``"fixed"`` (default): one coefficient per block level.  Right for
          paired designs, where every block holds all compared conditions
          (before/after in the same patient).  A contrast between conditions
          that never share a block is not estimable; the design is then
          rank-deficient and raises.
        - ``"random"``: the block is a random effect.  The within-block
          correlation is estimated across features by REML (limma's
          ``duplicateCorrelation``) and the fit is generalised least squares
          at that correlation.  Required when the condition varies between
          blocks (diseased vs healthy donors, several samples per donor).
          ``.attrs["block_correlation"]`` records the estimate.
    block_correlation : float, optional
        Use this within-block correlation instead of estimating it (as the
        ``correlation`` argument of limma's ``lmFit``).  For
        ``block_model="random"`` only.
    layer : str, optional
        Which ``adata.layers`` slot to test.  Default ``"intensity_log2"``;
        ``None`` tests ``adata.X``.
    joint : bool
        - ``True`` (default): ONE linear model on all samples, with every
          level of ``condition_column``; each contrast is tested on that fit.
          Samples of levels outside a contrast still inform the residual
          variance, which is what limma recommends and gives more power with
          small groups.
        - ``False``: each contrast is fitted on the samples of its own two
          levels only.  This is what :func:`diff_exp_limma` did.  Use it
          when the levels differ clearly in their variance (e.g. one level is
          a much noisier cell line), so that pooling would be wrong.
    missing : {"observed", "raise"}
        What to do when the tested matrix has ``NaN``.  ``"observed"``
        (default) fits every site on the samples in which it was observed --
        no imputation; a site whose compared levels are not both observed
        often enough gets ``NaN`` statistics (see
        :func:`alphaphos.on_off_detection` for those).  ``"raise"`` refuses
        the matrix.  A complete matrix is unaffected.
    min_obs_per_group : int
        Only with missing values: a contrast is tested for a site when the
        site was observed at least this many times in BOTH of its levels;
        the variance is pooled over all levels in which the site passes.
        Default 2; 1 is limma's behaviour.
    advanced : dict, optional
        Overrides for ``DEFAULT_STATS_SETTINGS``:

        - ``trend`` (bool, default True): limma-trend -- the prior variance
          follows a natural cubic spline in average log-intensity (Law 2014).
          ``False`` uses the constant prior of Smyth 2004.
        - ``robust`` (bool): the Phipson 2016 robust prior.  Not implemented;
          ``True`` raises ``NotImplementedError``.

    Returns
    -------
    pandas.DataFrame or dict[str, pandas.DataFrame]
        One row per site, indexed by ``adata.var_names`` (input order
        preserved).  Columns on a complete matrix::

            log2fc  se  t_stat  p_value  fdr  B  ave_expr  df_moderated  prior_variance

        With missing values or ``block_model="random"`` there is no ``B``;
        instead ``df_residual``, ``n_observed_treatment`` and
        ``n_observed_control`` are added, and sites that cannot be tested
        are ``NaN``.  ``.attrs`` records the contrast
        (``contrast_direction``, ``treatment``, ``control``), the prior
        (``prior_df``, ``trend``) and what was run (``engine``,
        ``group_sizes``, ``joint`` ...); :func:`alphaphos.methods_text`
        writes a methods paragraph from it.

    Raises
    ------
    ValueError
        Bad levels, duplicate var names, non-log data, unknown ``advanced``
        keys, ``NaN`` with ``missing="raise"``, a rank-deficient design.
    KeyError
        If ``condition_column`` / ``covariates`` / ``block_column`` /
        ``layer`` are absent.

    Examples
    --------
    >>> res = ap.diff_exp(adata, condition_column="treatment", contrasts=("EGF", "ctrl"))
    >>> tables = ap.diff_exp(
    ...     adata, condition_column="dose", contrasts=[("10nM", "0nM"), ("100nM", "0nM")]
    ... )
    >>> tables["10nM_vs_0nM"]
    """
    from alphaphos.stats._observed import check_block_args, check_missing_args

    check_missing_args(missing, min_obs_per_group)
    check_block_args(block_column, block_model, block_correlation)
    pairs, single = _normalise_contrasts(contrasts)
    settings = _resolve_stats_settings(advanced)
    _validate_frame(adata, condition_column=condition_column, covariates=covariates, layer=layer)
    if block_column is not None and block_column not in adata.obs.columns:
        raise KeyError(f"block_column {block_column!r} not in adata.obs")
    _validate_contrast_levels(adata, condition_column, pairs)
    _refuse_double_batch_correction(adata, covariates=covariates, layer=layer)

    options = {
        "condition_column": condition_column,
        "covariates": covariates,
        "block_column": block_column,
        "block_model": block_model,
        "block_correlation": block_correlation,
        "layer": layer,
        "trend": settings["trend"],
        "missing": missing,
        "min_obs_per_group": min_obs_per_group,
    }
    if joint:
        tables = _test_contrasts(adata, pairs, **options)
    else:
        labels = adata.obs[condition_column].astype(str)
        tables = {}
        for name, (trt, ctrl) in pairs.items():
            in_pair = labels.isin([trt, ctrl]).to_numpy()
            tables.update(
                _test_contrasts(
                    adata[in_pair, :], {name: (trt, ctrl)}, reference_level=ctrl, **options
                )
            )
    for table in tables.values():
        table.attrs["joint"] = bool(joint)
    return next(iter(tables.values())) if single else tables


def _normalise_contrasts(
    contrasts: tuple | list | dict,
) -> tuple[dict[str, tuple[str, str]], bool]:
    """``({name: (treatment, control)}, single)``; levels as strings.

    ``single`` is True when one bare ``(treatment, control)`` tuple was given.
    """

    def pair_of(name: str, value) -> tuple[str, str]:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(
                f"contrasts[{name!r}] must be a (treatment, control) tuple; got {value!r}"
            )
        return str(value[0]), str(value[1])

    if isinstance(contrasts, tuple) and len(contrasts) == 2:
        if not any(isinstance(x, (tuple, list)) for x in contrasts):
            trt, ctrl = pair_of("contrast", contrasts)
            return {f"{trt}_vs_{ctrl}": (trt, ctrl)}, True
    if isinstance(contrasts, dict):
        pairs = {str(name): pair_of(str(name), value) for name, value in contrasts.items()}
    elif isinstance(contrasts, (list, tuple)):
        pairs = {}
        for value in contrasts:
            trt, ctrl = pair_of(str(value), value)
            name = f"{trt}_vs_{ctrl}"
            if name in pairs:
                raise ValueError(f"contrast {name!r} is listed twice")
            pairs[name] = (trt, ctrl)
    else:
        raise ValueError(
            "contrasts must be a (treatment, control) tuple, a list of them or a dict "
            f"{{name: (treatment, control)}}; got {type(contrasts).__name__}"
        )
    if not pairs:
        raise ValueError("contrasts must be non-empty")
    return pairs, False


def _validate_contrast_levels(
    adata: ad.AnnData, condition_column: str, pairs: dict[str, tuple[str, str]]
) -> None:
    levels_present = set(adata.obs[condition_column].astype(str).unique())
    for name, (trt, ctrl) in pairs.items():
        for role, level in (("treatment", trt), ("control", ctrl)):
            if level not in levels_present:
                raise ValueError(
                    f"contrasts[{name!r}]: {role}={level!r} not in "
                    f"adata.obs[{condition_column!r}]. Available: {sorted(levels_present)}"
                )
        if trt == ctrl:
            raise ValueError(
                f"contrasts[{name!r}] compares level {trt!r} with itself; treatment and "
                "control must be different levels."
            )


def _test_contrasts(
    adata: ad.AnnData,
    pairs: dict[str, tuple[str, str]],
    *,
    condition_column: str,
    covariates: list[str] | None,
    block_column: str | None,
    block_model: str,
    block_correlation: float | None,
    layer: str | None,
    trend: bool,
    missing: str,
    min_obs_per_group: int,
    reference_level: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Fit one linear model on ``adata`` and test every contrast in ``pairs`` on it."""
    from alphaphos.stats.design import design_matrix

    levels_used = sorted({lv for pair in pairs.values() for lv in pair})
    _warn_on_small_groups(adata, condition_column, levels_used)

    X = _get_matrix(adata, layer=layer)
    has_missing = _has_missing(X, layer=layer, missing=missing)
    _validate_log_scale(X, layer=layer)

    random_block = block_column is not None and block_model == "random"
    dm = design_matrix(
        adata,
        condition_column=condition_column,
        reference_level=reference_level,
        covariates=covariates,
        block_column=None if random_block else block_column,
    )
    C = _pairwise_contrast_matrix(dm, condition_column, pairs)

    stamp = {
        "analysis": "moderated_t",
        "adata": adata,
        "imputation": _imputed_input(adata, layer, caller="diff_exp"),
        "condition_column": condition_column,
        "levels": list(dm.condition_levels),
        "covariates": covariates,
        "block_column": block_column,
        "block_model": block_model,
        "layer": layer,
        "trend": trend,
    }
    # A single feature leaves nothing to estimate a variance prior from; the
    # observed-value path handles that case (no moderation).
    if has_missing or random_block or adata.n_vars < 2:
        from alphaphos.stats._observed import check_group_sizes, contrast_tables, run_observed

        labels = adata.obs[condition_column].astype(str).to_numpy()
        check_group_sizes(labels, levels_used, min_obs_per_group)
        run = run_observed(
            X,
            dm,
            labels,
            C,
            list(pairs),
            trend=trend,
            min_obs_per_group=min_obs_per_group,
            block=_block_labels(adata, block_column) if random_block else None,
            block_correlation=block_correlation,
        )
        tables = contrast_tables(run, adata.var_names, pairs, condition_column=condition_column)
        for table in tables.values():
            _stamp(table, engine="observed", **stamp)
        return tables

    from alphaphos.stats.linear_model import contrasts_fit, fit_prior, lm_fit, moderated_t_test

    fit = lm_fit(X, dm.frame.to_numpy(), coefficient_labels=dm.coefficient_labels)
    # The EB prior is fitted once (constant or intensity trend) and used for every contrast.
    prior = fit_prior(fit, trend=trend)
    cf = contrasts_fit(fit, C, contrast_labels=list(pairs))
    raw = moderated_t_test(cf, var_names=list(adata.var_names), prior=prior)

    ave_expr = X.mean(axis=0)
    tables = {}
    for name, table in raw.items():
        trt, ctrl = pairs[name]
        table = table.rename(columns={"estimate": "log2fc"})
        table.insert(table.columns.get_loc("B") + 1, "ave_expr", ave_expr)
        table.attrs["contrast_name"] = name
        table.attrs["contrast_string"] = f"{condition_column}[{trt}]-{condition_column}[{ctrl}]"
        table.attrs["contrast_direction"] = (
            f"log2fc = mean({trt}) - mean({ctrl}); positive = up in {trt!r}"
        )
        table.attrs["treatment"] = trt
        table.attrs["control"] = ctrl
        table.attrs["prior_df"] = prior.prior_df
        table.attrs["trend"] = prior.trend
        tables[name] = _stamp(table, engine="complete", **stamp)
    logger.info(
        "diff_exp: %d contrast(s) on %d samples x %d sites (design %s)",
        len(pairs),
        adata.n_obs,
        adata.n_vars,
        dm.frame.shape,
    )
    return tables


def _deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"{old} is deprecated since alphaPhos 0.25.2 and will be removed in "
        f"{_ALIAS_REMOVAL_VERSION}; use {new}.",
        DeprecationWarning,
        stacklevel=3,
    )


def diff_exp_limma(
    adata: ad.AnnData,
    *,
    condition_column: str,
    comparison: tuple[str, str],
    covariates: list[str] | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
) -> pd.DataFrame:
    """Deprecated: use ``diff_exp(adata, contrasts=comparison, joint=False)``.

    Tests one ``(treatment, control)`` pair on the samples of those two levels,
    as before.  Removed in 0.27.

    Since 0.25.2 the test runs on alphaPhos's own engine instead of inmoose:
    the statistics are the same, the table gains ``df_moderated`` and
    ``prior_variance``, and ``se`` is now the standard error of ``log2fc``
    (inmoose's ``lfcSE`` that it used to report is the unscaled standard
    deviation, ``sqrt(1/n_treatment + 1/n_control)``).
    """
    _deprecated(
        "diff_exp_limma", "diff_exp(adata, condition_column=..., contrasts=comparison, joint=False)"
    )
    if not isinstance(comparison, (tuple, list)) or len(comparison) != 2:
        raise ValueError(f"comparison must be a (treatment, control) tuple; got {comparison!r}")
    return diff_exp(
        adata,
        condition_column=condition_column,
        contrasts=(comparison[0], comparison[1]),
        covariates=covariates,
        layer=layer,
        joint=False,
        missing=missing,
        min_obs_per_group=min_obs_per_group,
        advanced=advanced,
    )


def diff_exp_limma_contrasts(
    adata: ad.AnnData,
    *,
    condition_column: str,
    contrasts: list[tuple[str, str]] | dict[str, tuple[str, str]],
    covariates: list[str] | None = None,
    block_column: str | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    joint: bool = True,
    advanced: dict | None = None,
    block_model: str = "fixed",
    missing: str = "observed",
    min_obs_per_group: int = 2,
    block_correlation: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Deprecated: use :func:`diff_exp` with a list or dict of contrasts.

    Same arguments as :func:`diff_exp`; always returns ``{name: table}``.
    Removed in 0.27.
    """
    _deprecated("diff_exp_limma_contrasts", "diff_exp(adata, condition_column=..., contrasts=...)")
    result = diff_exp(
        adata,
        condition_column=condition_column,
        contrasts=contrasts,
        covariates=covariates,
        block_column=block_column,
        block_model=block_model,
        block_correlation=block_correlation,
        layer=layer,
        joint=joint,
        missing=missing,
        min_obs_per_group=min_obs_per_group,
        advanced=advanced,
    )
    if isinstance(result, pd.DataFrame):
        return {result.attrs["contrast_name"]: result}
    return result


def _stamp(
    result: pd.DataFrame,
    *,
    analysis: str,
    engine: str,
    adata: ad.AnnData,
    condition_column: str,
    levels: list[str],
    covariates: list[str] | None,
    block_column: str | None,
    block_model: str | None,
    layer: str | None,
    trend: bool,
    imputation: dict | None = None,
) -> pd.DataFrame:
    """Record what was run in ``result.attrs``, the same keys on every path.

    :func:`alphaphos.stats.methods_text` writes its paragraph from these.
    ``engine`` is ``"observed"`` (per-feature fit on measured values) or
    ``"complete"`` (one linear model for all features of a complete matrix).
    Tables written before 0.25.2 may carry ``"inmoose"`` (two-group test
    through inmoose's limma port).
    ``imputation`` is what :func:`_imputed_input` found in the tested matrix.
    """
    from alphaphos._version import __version__

    labels = adata.obs[condition_column].astype(str)
    result.attrs.update(
        {
            "analysis": analysis,
            "engine": engine,
            "condition_column": condition_column,
            "covariates": tuple(covariates or ()),
            "block_column": block_column,
            "block_model": block_model if block_column is not None else None,
            "layer": layer,
            "group_sizes": {str(lv): int((labels == str(lv)).sum()) for lv in levels},
            "n_features": len(result),
            "imputation": imputation,
            "alphaphos_version": __version__,
        }
    )
    result.attrs.setdefault("trend", bool(trend))
    return result


def _imputed_input(adata: ad.AnnData, layer: str | None, *, caller: str) -> dict | None:
    """What an alphaPhos imputer put into the tested matrix, or ``None``.

    The imputers mark the cells they fill in ``layers["is_imputed"]``.  A
    cell counts here when it is marked **and** the tested matrix holds a
    value there, so a layer kept from before the imputation is reported as
    measured, and a layer derived from the imputed one as imputed.  The
    test itself is not changed: imputed values enter it like measurements,
    which is why the result has to say so.
    """
    if LAYER_IS_IMPUTED not in adata.layers:
        return None
    X = adata.X if layer is None else adata.layers[layer]
    if not isinstance(X, np.ndarray):
        return None  # sparse and other containers are refused later, with a message
    with np.errstate(invalid="ignore"):
        imputed = np.asarray(adata.layers[LAYER_IS_IMPUTED], dtype=bool) & np.isfinite(
            X.astype(float, copy=False)
        )
    n_imputed = int(imputed.sum())
    if n_imputed == 0:
        return None
    record = adata.uns.get(UNS_ALPHAPHOS, {}).get(UNS_IMPUTATION) or {}
    methods = tuple(str(m) for m in record.get("methods", ())) or ("unknown",)
    found = {
        "methods": methods,
        "n_imputed_values": n_imputed,
        "fraction_imputed": n_imputed / imputed.size,
    }
    logger.info(
        "%s: %d of the %d tested values (%.1f %%) were imputed (%s). They enter the test like "
        "measurements; the result records this in attrs['imputation'].",
        caller,
        n_imputed,
        imputed.size,
        100.0 * found["fraction_imputed"],
        ", ".join(methods),
    )
    return found


def _refuse_double_batch_correction(
    adata: ad.AnnData,
    *,
    covariates: list[str] | None,
    layer: str | None,
) -> None:
    # If ComBat has already been applied to the layer we're testing and the
    # caller adds the same batch column as a covariate, the batch effect
    # gets subtracted twice: once from the data, once from the model.
    # Result is anti-conservative p-values (inflated false positives).
    bc = adata.uns.get(UNS_ALPHAPHOS, {}).get(UNS_BATCH_CORRECTION)
    if not bc:
        return
    corrected_layer = bc.get("layer")
    # ``layer=None`` tests ``.X``, which by the collapse contract mirrors the
    # canonical log2 layer -- so a correction of that layer applies to it too.
    tested_layer = layer if layer is not None else LAYER_INTENSITY_LOG2
    if corrected_layer != tested_layer:
        # Different layer -- e.g. testing the untouched precombat slot -- is fine.
        return
    prior_batch_col = bc.get("batch_column")
    if prior_batch_col not in (covariates or ()):
        return
    raise ValueError(
        f"Double batch correction detected. adata.layers[{layer!r}] has "
        f"already been ComBat-corrected on batch column "
        f"{prior_batch_col!r} (see adata.uns[{UNS_ALPHAPHOS!r}]"
        f"[{UNS_BATCH_CORRECTION!r}]), and you passed "
        f"covariates=[{prior_batch_col!r}] to the differential test. Subtracting "
        "the same batch effect twice (once from the data, once in the "
        "linear model) gives anti-conservative p-values.\n\n"
        "Community convention: use ComBat for visualisation only, and "
        "run stats on the raw data with batch as a limma covariate.\n\n"
        "Fix -- pick ONE of:\n"
        f"  A) Statistically preferred: test the pre-correction layer\n"
        f"     with the batch covariate:\n"
        f"        diff_exp(..., covariates=[{prior_batch_col!r}], "
        f"layer={LAYER_INTENSITY_LOG2_PRECOMBAT!r})\n"
        f"  B) Test the ComBat-corrected layer WITHOUT the batch covariate:\n"
        f"        diff_exp(..., covariates=None)  # (or drop "
        f"{prior_batch_col!r} from covariates)"
    )


def _resolve_stats_settings(advanced: dict | None) -> dict:
    """Merge ``advanced`` on top of ``DEFAULT_STATS_SETTINGS``, rejecting unknown keys."""
    out = dict(DEFAULT_STATS_SETTINGS)
    if not advanced:
        return out
    advanced = dict(advanced)
    if "winsor_tail_p" in advanced:
        # Only ever passed on to inmoose's eBayes, where it acts on the robust
        # prior alone, and that prior was never available.
        warnings.warn(
            "advanced['winsor_tail_p'] has no effect and is ignored since alphaPhos 0.25.2 "
            "(it only applied to the robust prior, which is not implemented); leave it out.",
            DeprecationWarning,
            stacklevel=4,
        )
        advanced.pop("winsor_tail_p")
    unknown = set(advanced) - set(DEFAULT_STATS_SETTINGS)
    if unknown:
        raise ValueError(
            f"Unknown advanced keys: {sorted(unknown)}. Allowed: {sorted(DEFAULT_STATS_SETTINGS)}"
        )
    out.update(advanced)
    for key in ("trend", "robust"):
        if not isinstance(out[key], bool):
            raise ValueError(f"{key} must be bool, got {type(out[key]).__name__}")
    if out["robust"]:
        raise NotImplementedError(
            "advanced={'robust': True}: the Phipson 2016 robust prior is not implemented. "
            "Use the default (trend=True) or trend=False."
        )
    return out


def _validate_frame(
    adata: ad.AnnData,
    *,
    condition_column: str,
    covariates: list[str] | None,
    layer: str | None,
) -> None:
    """Checks shared by all differential-testing entry points."""
    if not adata.var_names.is_unique:
        raise ValueError(
            "adata.var_names must be unique; duplicates would silently break "
            "row alignment of the result table."
        )
    if condition_column not in adata.obs.columns:
        raise KeyError(
            f"condition_column={condition_column!r} not in adata.obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    n_nan = int(adata.obs[condition_column].isna().sum())
    if n_nan:
        raise ValueError(
            f"adata.obs[{condition_column!r}] has {n_nan} missing value(s); "
            "drop those samples or fill the label first."
        )
    for cov in covariates or ():
        if cov not in adata.obs.columns:
            raise KeyError(
                f"covariate={cov!r} not in adata.obs. Available: {list(adata.obs.columns)}"
            )
        if cov == condition_column:
            raise ValueError(f"covariate={cov!r} is the condition column; cannot self-adjust.")
    if layer is not None and layer not in adata.layers:
        raise KeyError(
            f"layer={layer!r} not in adata.layers. Available: {list(adata.layers.keys())}"
        )


def _get_matrix(adata: ad.AnnData, *, layer: str | None) -> np.ndarray:
    from alphaphos.stats._observed import as_intensity_matrix

    X = adata.X if layer is None else adata.layers[layer]
    return as_intensity_matrix(X, where=f"layer={layer!r}" if layer else "adata.X")


def _validate_no_nan(X: np.ndarray, *, layer: str | None) -> None:
    if np.isnan(X).any():
        n_nan = int(np.isnan(X).sum())
        where = f"layer={layer!r}" if layer else "adata.X"
        raise ValueError(
            f"{n_nan} NaN values in {where} and missing='raise'. Pass missing='observed' "
            "to test every feature on its observed values, or run "
            "alphaphos.filter_by_completeness and alphaphos.impute_hybrid first."
        )


def _has_missing(X: np.ndarray, *, layer: str | None, missing: str) -> bool:
    """Whether ``X`` has missing values; raises for them when ``missing="raise"``."""
    if not np.isnan(X).any():
        return False
    if missing == "raise":
        _validate_no_nan(X, layer=layer)
    return True


def _pairwise_contrast_matrix(
    dm, condition_column: str, pairs: dict[str, tuple[str, str]]
) -> np.ndarray:
    """One column per ``(treatment, control)`` pair: +1 / -1 on the two level coefficients."""
    coef_index = {label: i for i, label in enumerate(dm.coefficient_labels)}
    C = np.zeros((len(dm.coefficient_labels), len(pairs)), dtype=np.float64)
    for j, (name, (trt, ctrl)) in enumerate(pairs.items()):
        if str(trt) == str(ctrl):
            # +1 and -1 would land on one coefficient and leave "-mean(level)".
            raise ValueError(
                f"contrasts[{name!r}] compares level {str(trt)!r} with itself; treatment and "
                "control must be different levels."
            )
        C[coef_index[f"{condition_column}[{dm.level_sanitization[str(trt)]}]"], j] = 1.0
        C[coef_index[f"{condition_column}[{dm.level_sanitization[str(ctrl)]}]"], j] = -1.0
    return C


def _validate_log_scale(X: np.ndarray, *, layer: str | None) -> None:
    # Linear-scale MS intensities have medians in the millions; log2-scale
    # values sit in the 10-30 range. If we see medians well above the log2
    # ceiling, the caller almost certainly passed raw intensities.
    med = float(np.nanmedian(X))
    if med > LOG_SCALE_MEDIAN_CEILING:
        where = f"layer={layer!r}" if layer else "adata.X"
        raise ValueError(
            f"Data in {where} looks linear-scale (median={med:.3g}). "
            "limma expects log2-scale input. Pass "
            f"layer='{LAYER_INTENSITY_LOG2}' or log2-transform first."
        )


def _warn_on_small_groups(adata: ad.AnnData, condition_column: str, levels: list[str]) -> None:
    """Warn when any of ``levels`` has fewer than ``MIN_REPLICATES_WARNING`` samples."""
    counts = adata.obs[condition_column].astype(str).value_counts()
    small = {
        lv: int(counts.get(lv, 0)) for lv in levels if counts.get(lv, 0) < MIN_REPLICATES_WARNING
    }
    if small:
        logger.warning(
            "Small groups: %s. limma is designed for small n but n<%d gives unstable "
            "moderated statistics -- interpret with caution.",
            ", ".join(f"{lv}={n}" for lv, n in small.items()),
            MIN_REPLICATES_WARNING,
        )


def _block_labels(adata: ad.AnnData, block_column: str) -> np.ndarray:
    """Block label of every sample, for the random-block model."""
    column = adata.obs[block_column]
    if column.isna().any():
        raise ValueError(
            f"adata.obs[{block_column!r}] contains NaN; the block factor must be complete."
        )
    labels = column.astype(str).to_numpy()
    if len(set(labels)) == len(labels):
        raise ValueError(
            f"block_column {block_column!r} has one sample per level, so there is no "
            "within-block correlation to model; drop block_column."
        )
    return labels


def diff_exp_anova(
    adata: ad.AnnData,
    *,
    condition_column: str,
    covariates: list[str] | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    advanced: dict | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    missing: str = "observed",
    min_obs_per_group: int = 2,
    partial: bool = True,
    block_correlation: float | None = None,
) -> pd.DataFrame:
    """Moderated F-test per feature across all condition levels (ANOVA-style).

    ``advanced={"trend": bool}`` selects the limma-trend (default) or the
    constant prior, as in :func:`diff_exp`.

    ``block_column`` / ``block_model`` add a block factor as in
    :func:`diff_exp` (``"random"`` for repeated measures).

    Missing values (``missing="observed"``, the default) are not imputed: a
    feature is tested on the condition levels in which it was observed at
    least ``min_obs_per_group`` times.  With ``partial=True`` (default) that
    may be a subset of the levels -- the numerator df ``df_between`` is then
    smaller for that feature and ``n_groups_observed`` says how many levels
    took part; ``partial=False`` tests only features observed in every level,
    which is what limma does.  ``missing="raise"`` refuses a matrix with NaN.

    Answers **"does the mean differ anywhere across the K levels of
    ``condition_column``?"** as a single moderated F-statistic per
    feature.  Complements :func:`diff_exp` (named pairwise contrasts).

    Uses alphaPhos's own limma-style empirical-Bayes moderation
    (Smyth 2004 fitFDist / moderated F-statistic; see
    :mod:`alphaphos.stats.linear_model`).

    See :func:`alphaphos.stats.linear_model.moderated_f_test` for the
    full docstring; this function is a thin wrapper that builds the
    design + contrast matrices from an ``AnnData`` + ``condition_column``.

    Downstream compatibility
    ------------------------
    ANOVA output is **unsigned** (F ≥ 0, no direction).  So the
    downstream analyses that make sense on it are ORA-style
    (direction-agnostic), not signed:

    - **Site ORA** (:func:`alphaphos.enrichment.ora`): supported
      natively via :func:`alphaphos.anova_hits` -- ``hits, bg =
      ap.anova_hits(anova); ap.enrichment.ora(hits, bg, libraries)``.
    - **Gene pathway ORA** (:func:`alphaphos.enrichment.pathway_enrichment`):
      pass ``direction="any"`` -- ``ap.enrichment.pathway_enrichment(anova,
      direction="any", background=[...])``.  Works identically for
      phospho (default key parser) and proteome (with ``gene_column=``).

    Signed methods (:func:`alphaphos.enrichment.gsea`,
    :func:`alphaphos.enrichment.pathway_gsea`,
    :func:`alphaphos.enrichment.kinase_activity`) **cannot run on ANOVA
    output** -- they need a per-feature direction (up vs down).  Re-run
    per-contrast with :func:`diff_exp` and hand each
    resulting DataFrame to those consumers.
    """
    # Deferred to avoid a circular import at module load.
    from alphaphos.stats._observed import check_block_args, check_missing_args
    from alphaphos.stats.design import design_matrix
    from alphaphos.stats.linear_model import lm_fit, moderated_f_test

    check_missing_args(missing, min_obs_per_group)
    check_block_args(block_column, block_model, block_correlation)
    settings = _resolve_stats_settings(advanced)
    _validate_frame(adata, condition_column=condition_column, covariates=covariates, layer=layer)
    if block_column is not None and block_column not in adata.obs.columns:
        raise KeyError(f"block_column {block_column!r} not in adata.obs")
    _refuse_double_batch_correction(adata, covariates=covariates, layer=layer)
    obs = adata.obs
    levels = sorted(obs[condition_column].astype(str).unique())
    if len(levels) < 2:
        raise ValueError(f"condition_column {condition_column!r} needs >=2 levels; got {levels}")
    _warn_on_small_groups(adata, condition_column, levels)

    X = _get_matrix(adata, layer=layer)
    has_missing = _has_missing(X, layer=layer, missing=missing)
    _validate_log_scale(X, layer=layer)

    random_block = block_column is not None and block_model == "random"
    dm = design_matrix(
        adata,
        condition_column=condition_column,
        covariates=covariates,
        block_column=None if random_block else block_column,
    )

    # Contrast matrix: every non-reference condition minus the reference.
    # Joint F across these K-1 contrasts is the ANOVA "any differs" test.
    ref_coef = dm.condition_coefficients[0]
    other_coefs = dm.condition_coefficients[1:]
    C = np.zeros((len(dm.coefficient_labels), len(other_coefs)))
    ref_idx = dm.coefficient_labels.index(ref_coef)
    for j, other in enumerate(other_coefs):
        idx = dm.coefficient_labels.index(other)
        C[idx, j] = 1.0
        C[ref_idx, j] = -1.0

    if has_missing or random_block:
        from alphaphos.stats._observed import anova_table, check_group_sizes, run_observed

        labels = obs[condition_column].astype(str).to_numpy()
        check_group_sizes(labels, levels, min_obs_per_group)
        run = run_observed(
            X,
            dm,
            labels,
            C,
            [f"{other}-{ref_coef}" for other in other_coefs],
            trend=settings["trend"],
            min_obs_per_group=min_obs_per_group,
            block=_block_labels(adata, block_column) if random_block else None,
            joint_test=True,
            block_correlation=block_correlation,
        )
        result = anova_table(run, adata.var_names, partial=partial)
        result.attrs["partial"] = bool(partial)
        engine = "observed"
    else:
        fit = lm_fit(X, dm.frame.to_numpy(), coefficient_labels=dm.coefficient_labels)
        result = moderated_f_test(
            fit, contrasts=C, var_names=list(adata.var_names), trend=settings["trend"]
        )
        engine = "complete"
    result.attrs["condition_levels"] = tuple(levels)
    result.attrs["reference_level"] = dm.reference_level
    return _stamp(
        result,
        analysis="moderated_f",
        engine=engine,
        adata=adata,
        condition_column=condition_column,
        levels=levels,
        covariates=covariates,
        block_column=block_column,
        block_model=block_model,
        layer=layer,
        trend=settings["trend"],
        imputation=_imputed_input(adata, layer, caller="diff_exp_anova"),
    )


def anova_hits(
    anova_result: pd.DataFrame,
    *,
    fdr_threshold: float = 0.05,
    fdr_col: str = "fdr",
) -> tuple[list[str], list[str]]:
    """Split an ANOVA / F-test result into ``(hits, background)`` for ORA.

    Two-line convenience over :func:`alphaphos.enrichment.ora` for the
    common "which pathways / site-sets are enriched among ANOVA hits?"
    question:

    >>> anova = ap.diff_exp_anova(adata, condition_column="disease")
    >>> hits, bg = ap.anova_hits(anova, fdr_threshold=0.05)
    >>> ap.enrichment.ora(hits, bg, libraries)

    Parameters
    ----------
    anova_result
        Output of :func:`diff_exp_anova` -- any DataFrame with an
        ``fdr`` column also works.
    fdr_threshold
        Rows with FDR strictly less than this are hits.  Default 0.05.
    fdr_col
        Name of the FDR column.  Default ``"fdr"``.

    Returns
    -------
    hits, background : list[str], list[str]
        Row labels for the two ORA arms.  Both suitable as direct inputs
        to :func:`alphaphos.enrichment.ora`.  Rows with NaN FDR are
        dropped from **both** lists -- they were not tested and do not
        belong in either arm of the Fisher table.
    """
    if fdr_col not in anova_result.columns:
        raise KeyError(
            f"fdr_col {fdr_col!r} not in anova_result columns; "
            f"available: {list(anova_result.columns)}"
        )
    fdr = anova_result[fdr_col]
    tested = fdr.notna()
    tested_index = anova_result.index[tested]
    hits_index = anova_result.index[tested & (fdr < fdr_threshold)]
    return [str(x) for x in hits_index], [str(x) for x in tested_index]
