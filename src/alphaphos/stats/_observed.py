"""AnnData-level glue of the missing-value-aware tests.

The numerics live in :mod:`alphaphos.stats.linear_model_observed`; the entry
points in :mod:`alphaphos.stats.diff_exp` validate their arguments and call
:func:`run_observed`, then one of the table builders below.

Two rules are applied here, on top of estimability:

* **Sparse groups are set aside.**  A feature's values in a condition level
  with fewer than ``min_obs_per_group`` observations are not used: one or two
  detections in a group are the ones that happened to clear the detection
  limit, so their mean overstates the group, and a contrast that rests on
  them is a detection result (:func:`alphaphos.on_off_detection`), not a
  quantitative one.
* **A feature needs residual df of its own.**  With none, the test would run
  on the prior variance alone.
"""

from __future__ import annotations

import logging
import numbers
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaphos.stats.design import DesignMatrix
from alphaphos.stats.linear_model_observed import (
    ObservedContrastFit,
    consensus_correlation,
    fit_contrasts_observed,
    fit_prior_observed,
    moderated_f_test_observed,
    moderated_t_test_observed,
)
from alphaphos.stats.moderated import EmpiricalBayesPrior

logger = logging.getLogger(__name__)

MISSING_MODES = ("observed", "raise")
BLOCK_MODELS = ("fixed", "random")

# A feature is tested only with at least this many residual df of its own.
MIN_DF_RESIDUAL = 1.0

CONTRAST_COLUMNS = (
    "log2fc",
    "se",
    "t_stat",
    "p_value",
    "fdr",
    "df_moderated",
    "prior_variance",
    "ave_expr",
    "df_residual",
    "n_observed_treatment",
    "n_observed_control",
)
ANOVA_COLUMNS = (
    "F",
    "p_value",
    "fdr",
    "df_between",
    "df_moderated",
    "prior_variance",
    "df_residual",
    "n_groups_observed",
)


def as_intensity_matrix(X: object, *, where: str) -> np.ndarray:
    """Dense float matrix of a layer; refuses what cannot be an intensity matrix.

    - A sparse matrix cannot hold missing values: its empty cells read as 0.
    - An infinite value (log2 of 0) is not a measurement.  Whether it counted
      as missing used to depend on whether another cell was NaN.
    """
    from scipy import sparse

    if sparse.issparse(X):
        raise ValueError(
            f"{where} is a sparse matrix. A sparse matrix cannot represent missing values "
            "(its empty cells read as 0, not as NaN); pass a dense array with NaN where a "
            "value was not measured."
        )
    out = np.asarray(X, dtype=float)
    n_inf = int(np.isinf(out).sum())
    if n_inf:
        raise ValueError(
            f"{n_inf} infinite value(s) in {where} (log2 of 0?). An infinite intensity is not "
            "a measurement: set these cells to NaN (not measured) before testing."
        )
    return out


def check_block_identifiable(design: np.ndarray, block: np.ndarray) -> int:
    """Block-level residual degrees of freedom of a random-block model.

    That is the number of directions between blocks the model terms do not
    explain.  With none -- one block per group, or the block column equal to
    the condition column -- "samples of one block resemble each other" cannot
    be separated from "the groups differ": the likelihood then favours a
    *negative* within-block correlation and nearly every feature comes out
    significant on pure noise.  Raises in that case; warns when there are too
    few blocks to estimate the correlation well.
    """
    codes = pd.factorize(block)[0]
    indicator = np.zeros((len(codes), int(codes.max()) + 1))
    indicator[np.arange(len(codes)), codes] = 1.0
    rank_design = int(np.linalg.matrix_rank(design))
    block_df = int(np.linalg.matrix_rank(np.hstack([design, indicator]))) - rank_design
    if block_df == 0:
        raise ValueError(
            "block_model='random': the blocks are fully determined by the model terms (one "
            "block per group, or the block column repeats the condition). Samples of one "
            "block then cannot be told apart from samples of one group, and the group "
            "difference has no replication to be tested against. You need at least two "
            "blocks in a group; if the samples of a block are in fact independent units, "
            "drop block_column."
        )
    if block_df < 4:
        logger.warning(
            "block_model='random': only %d block-level degree(s) of freedom. With so few "
            "blocks the within-block correlation is poorly determined and p-values tend to be "
            "too small (about 9 %% below 0.05 on null data with two blocks per group). Safer "
            "for such a design: average the samples of each block and test the block means.",
            block_df,
        )
    return block_df


def check_missing_args(missing: str, min_obs_per_group: int) -> None:
    if missing not in MISSING_MODES:
        raise ValueError(f"missing must be one of {MISSING_MODES}; got {missing!r}")
    if (
        isinstance(min_obs_per_group, bool)
        or not isinstance(min_obs_per_group, numbers.Integral)
        or min_obs_per_group < 1
    ):
        raise ValueError(f"min_obs_per_group must be an integer >= 1; got {min_obs_per_group!r}")


def check_block_args(
    block_column: str | None, block_model: str, block_correlation: float | None = None
) -> None:
    if block_model not in BLOCK_MODELS:
        raise ValueError(f"block_model must be one of {BLOCK_MODELS}; got {block_model!r}")
    if block_model == "random" and block_column is None:
        raise ValueError("block_model='random' needs block_column")
    if block_correlation is not None:
        if block_model != "random":
            raise ValueError("block_correlation applies to block_model='random' only")
        if (
            isinstance(block_correlation, bool)
            or not isinstance(block_correlation, numbers.Real)
            or not -1.0 < float(block_correlation) < 1.0
        ):
            raise ValueError(
                f"block_correlation must be a number in (-1, 1); got {block_correlation!r}"
            )


def check_group_sizes(labels: np.ndarray, levels: list[str], min_obs_per_group: int) -> None:
    """A level with fewer samples than ``min_obs_per_group`` can never be tested."""
    sizes = {lv: int((labels == lv).sum()) for lv in levels}
    small = {lv: n for lv, n in sizes.items() if n < min_obs_per_group}
    if small:
        raise ValueError(
            f"condition level(s) {small} have fewer samples than min_obs_per_group="
            f"{min_obs_per_group}, so nothing could be tested for them. Lower "
            "min_obs_per_group (1 = no minimum) or leave these levels out."
        )


def observed_counts(X: np.ndarray, labels: np.ndarray, levels: tuple[str, ...]) -> np.ndarray:
    """Observed values per feature and condition level, shape ``(n_features, n_levels)``."""
    observed = np.isfinite(X)
    return np.stack([observed[labels == lv].sum(axis=0) for lv in levels], axis=1).astype(np.int64)


def mask_sparse_groups(
    X: np.ndarray,
    labels: np.ndarray,
    levels: tuple[str, ...],
    counts: np.ndarray,
    min_obs: int,
) -> tuple[np.ndarray, int]:
    """Set aside the values of (feature, level) cells observed fewer than ``min_obs`` times.

    Returns the matrix (a copy only if something was masked) and the number of
    observed values that were set aside.
    """
    out = X
    n_values = 0
    for k, level in enumerate(levels):
        sparse = (counts[:, k] > 0) & (counts[:, k] < min_obs)
        if not sparse.any():
            continue
        if out is X:
            out = X.copy()
        out[np.ix_(np.flatnonzero(labels == level), np.flatnonzero(sparse))] = np.nan
        n_values += int(counts[sparse, k].sum())
    return out, n_values


@dataclass
class ObservedRun:
    """One fit on observed values with its prior and the per-level counts."""

    fit: ObservedContrastFit
    prior: EmpiricalBayesPrior
    counts: np.ndarray  # (n_features, n_levels), before sparse groups were set aside
    levels: tuple[str, ...]
    min_obs_per_group: int
    n_values_set_aside: int
    block_correlation: float | None
    n_missing_values: int = 0  # NaN in the matrix as given, before any were set aside

    def provenance(self) -> dict:
        return {
            "missing": "observed",
            "min_obs_per_group": int(self.min_obs_per_group),
            "n_missing_values": int(self.n_missing_values),
            "n_values_set_aside": int(self.n_values_set_aside),
            "prior_df": self.prior.prior_df,
            "trend": self.prior.trend,
            "prior_method": self.prior.method,
            "block_correlation": self.block_correlation,
        }


def run_observed(
    X: np.ndarray,
    dm: DesignMatrix,
    labels: np.ndarray,
    contrasts: np.ndarray,
    contrast_names: list[str],
    *,
    trend: bool,
    min_obs_per_group: int,
    block: np.ndarray | None = None,
    joint_test: bool = False,
    block_correlation: float | None = None,
) -> ObservedRun:
    """Fit all features on their observed values and estimate the variance prior.

    ``block`` (one label per sample) switches to the random-block model: the
    consensus within-block correlation is estimated first (or taken from
    ``block_correlation``) and the fit is generalised least squares at that
    correlation.
    """
    levels = dm.condition_levels
    counts = observed_counts(X, labels, levels)
    Xm, n_set_aside = mask_sparse_groups(X, labels, levels, counts, min_obs_per_group)
    design = dm.frame.to_numpy()

    correlation: float | None = None
    if block is not None:
        check_block_identifiable(design, block)
        if block_correlation is not None:
            correlation = float(block_correlation)
        else:
            correlation, _ = consensus_correlation(Xm, design, block)
        if correlation < 0 and block_correlation is None:
            logger.warning(
                "consensus within-block correlation is negative (%.3f): samples of one block "
                "resemble each other LESS than samples of different blocks. Check that the "
                "block column is the right one.",
                correlation,
            )
    fit = fit_contrasts_observed(
        Xm,
        design,
        contrasts,
        contrast_labels=contrast_names,
        block=block,
        correlation=correlation or 0.0,
        joint_test=joint_test,
    )
    prior = fit_prior_observed(fit, trend=trend)
    return ObservedRun(
        fit=fit,
        prior=prior,
        counts=counts,
        levels=levels,
        min_obs_per_group=min_obs_per_group,
        n_values_set_aside=n_set_aside,
        block_correlation=correlation,
        n_missing_values=int(np.isnan(X).sum()),
    )


def contrast_tables(
    run: ObservedRun,
    var_names: pd.Index,
    pairs: dict[str, tuple[str, str]],
    *,
    condition_column: str,
) -> dict[str, pd.DataFrame]:
    """One table per ``name -> (treatment, control)`` contrast of ``run.fit``."""
    raw = moderated_t_test_observed(
        run.fit, var_names=list(var_names), prior=run.prior, min_df_residual=MIN_DF_RESIDUAL
    )
    level_index = {level: i for i, level in enumerate(run.levels)}
    tables: dict[str, pd.DataFrame] = {}
    for name, (trt, ctrl) in pairs.items():
        table = raw[name].rename(columns={"estimate": "log2fc"})
        table["ave_expr"] = run.fit.amean
        table["n_observed_treatment"] = run.counts[:, level_index[str(trt)]]
        table["n_observed_control"] = run.counts[:, level_index[str(ctrl)]]
        table = table[list(CONTRAST_COLUMNS)].copy()
        n_tested = int(table["p_value"].notna().sum())
        table.attrs.update(run.provenance())
        table.attrs["contrast_name"] = name
        table.attrs["contrast_string"] = f"{condition_column}[{trt}]-{condition_column}[{ctrl}]"
        table.attrs["contrast_direction"] = (
            f"log2fc = mean({trt}) - mean({ctrl}); positive = up in {trt!r}"
        )
        table.attrs["treatment"] = trt
        table.attrs["control"] = ctrl
        table.attrs["n_tested"] = n_tested
        table.attrs["n_not_tested"] = int(len(table) - n_tested)
        logger.info(
            "%s: %d of %d features tested on observed values (%d not testable: a compared "
            "group below %d observations, or no residual df); prior df %.2f%s",
            name,
            n_tested,
            len(table),
            len(table) - n_tested,
            run.min_obs_per_group,
            run.prior.prior_df,
            ""
            if run.block_correlation is None
            else f"; within-block correlation {run.block_correlation:.3f}",
        )
        tables[name] = table
    return tables


def anova_table(run: ObservedRun, var_names: pd.Index, *, partial: bool) -> pd.DataFrame:
    """Moderated F-test table of ``run.fit`` (made with ``joint_test=True``)."""
    table = moderated_f_test_observed(
        run.fit,
        var_names=list(var_names),
        prior=run.prior,
        partial=partial,
        min_df_residual=MIN_DF_RESIDUAL,
    )
    attrs = dict(table.attrs)
    table["n_groups_observed"] = (run.counts >= run.min_obs_per_group).sum(axis=1)
    table = table[list(ANOVA_COLUMNS)].copy()
    n_tested = int(table["p_value"].notna().sum())
    table.attrs.update(attrs)
    table.attrs.update(run.provenance())
    table.attrs["n_tested"] = n_tested
    table.attrs["n_not_tested"] = int(len(table) - n_tested)
    logger.info(
        "moderated F on observed values: %d of %d features tested (partial=%s); prior df %.2f",
        n_tested,
        len(table),
        partial,
        run.prior.prior_df,
    )
    return table
