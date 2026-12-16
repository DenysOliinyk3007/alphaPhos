"""Helpers shared by the two public collapse entry points.

:func:`alphaphos.collapse_sites` and :func:`alphaphos.collapse_precursors`
both need to (1) pick the quantification column through the schema fallback
chain and (2) optionally attach a stderr handler for ``verbose=True``.  One
implementation here keeps the two entry points from drifting apart.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from alphaphos.constants import COL_CANONICAL_QUANT, COL_R_FILENAME
from alphaphos.io.schemas import (
    DEFAULT_QUANT_LEVEL,
    QUANT_COLUMN_CANDIDATES,
    quant_column_kind,
    raw_normalized_pair,
    resolve_quant_column,
)

# Two columns count as equal when no row differs by more than this (log2).
_EQUAL_LOG2_TOLERANCE = 1e-6


def compare_raw_normalized(df: pd.DataFrame, raw_col: str, normalized_col: str) -> dict:
    """Compare the raw and the normalised quantity column of one level.

    Uses the rows where both values are above 1.0: Spectronaut floors
    normalised quantities at 1.0 ("Minimum Log2 Precursor Quantity" = 0), so
    floored rows would show a difference that is not the normalisation.

    Returns the ``stats`` entries:

    - ``raw_normalized_differ``: False when the two columns are equal
      (normalisation was off in the search).
    - ``normalization_factor_min`` / ``_max``: range over runs of the median
      ratio normalised / raw (the per-run factor).
    - ``normalization_within_run_iqr_log2_max``: the largest interquartile
      range of log2(normalised / raw) within one run.  Near 0 when the search
      engine applied one factor per run; larger with retention-time-dependent
      normalisation (Spectronaut "local", DIA-NN).
    - ``normalization_floored_fraction``: fraction of rows whose normalised
      value is exactly 1.0 while the raw value is not.
    """
    raw = pd.to_numeric(df[raw_col], errors="coerce").to_numpy(dtype=float)
    norm = pd.to_numeric(df[normalized_col], errors="coerce").to_numpy(dtype=float)
    floored = float(np.mean((norm == 1.0) & (raw != 1.0))) if len(raw) else 0.0
    usable = np.isfinite(raw) & np.isfinite(norm) & (raw > 1.0) & (norm > 1.0)
    out: dict = {
        "raw_normalized_columns": [raw_col, normalized_col],
        "raw_normalized_differ": None,
        "normalization_floored_fraction": floored,
    }
    if not usable.any():
        return out
    log_ratio = np.log2(norm[usable] / raw[usable])
    out["raw_normalized_differ"] = bool(np.max(np.abs(log_ratio)) > _EQUAL_LOG2_TOLERANCE)
    if not out["raw_normalized_differ"]:
        return out
    runs = (
        df[COL_R_FILENAME].to_numpy()[usable]
        if COL_R_FILENAME in df.columns
        else np.zeros(usable.sum())
    )
    per_run = pd.Series(log_ratio).groupby(runs)
    factors = np.exp2(per_run.median())
    iqr = per_run.quantile(0.75) - per_run.quantile(0.25)
    out["normalization_factor_min"] = float(factors.min())
    out["normalization_factor_max"] = float(factors.max())
    out["normalization_within_run_iqr_log2_max"] = float(iqr.max())
    return out


def select_quantification_column(
    df: pd.DataFrame,
    *,
    engine: str,
    requested_level: str | None,
    logger: logging.Logger,
    normalization: str | None = None,
) -> tuple[pd.DataFrame, str, str, dict]:
    """Pick the quant column and copy its values into the canonical slot.

    ``requested_level=None`` means the engine's default
    (:data:`alphaphos.io.schemas.DEFAULT_QUANT_LEVEL`: MS2 for Spectronaut,
    MS1 for DIA-NN).  Walks the ``MS2 -> MS1 -> auto`` fallback chain via
    :func:`alphaphos.io.schemas.resolve_quant_column`. If a fallback was
    needed, emits a ``UserWarning`` (attributed to the caller of the public
    entry point) AND logs a warning.

    ``normalization`` (``quantification_normalization``): ``None`` prefers the
    normalised column; ``"raw"`` / ``"normalized"`` use only columns of that
    kind and raise when the report has none.  When the report has both the
    raw and the normalised column of the level used, the two are compared
    (:func:`compare_raw_normalized`).  With ``normalization=None`` one
    ``UserWarning`` names the column used when the two differ, or when the
    level has no normalised column and a raw one was used.

    Returns
    -------
    (df, chosen_col, level_used, quant_stats)
        DataFrame (a copy, only if the source column was NOT already the
        canonical slot), the actual source column name, the level the source
        column belongs to, and the ``stats`` entries on the kind of the column
        and on the comparison of the raw and the normalised column.
    """
    if requested_level is None:
        requested_level = DEFAULT_QUANT_LEVEL[engine]
        logger.info("quantification_level=None -> engine default %r", requested_level)
    chosen_col, level_used = resolve_quant_column(
        set(df.columns), engine=engine, requested_level=requested_level, normalization=normalization
    )
    if level_used != requested_level:
        msg = (
            f"quantification_level={requested_level!r} unavailable in the input; "
            f"falling back to level={level_used!r} via column {chosen_col!r}."
        )
        # stacklevel: 1 = here, 2 = the public entry point, 3 = the user's call.
        warnings.warn(msg, UserWarning, stacklevel=3)
        logger.warning(msg)

    kind = quant_column_kind(engine, chosen_col)
    quant_stats: dict = {
        "quantification_normalization_requested": normalization,
        "quantification_column_kind": kind,
    }
    pair = raw_normalized_pair(set(df.columns), engine=engine, level=level_used)
    if pair is not None and kind is not None:
        quant_stats.update(compare_raw_normalized(df, *pair))
    else:
        quant_stats["raw_normalized_differ"] = None

    if normalization is None:
        msg = None
        if quant_stats.get("raw_normalized_differ"):
            raw_col, normalized_col = pair
            msg = (
                f"The report has a raw ({raw_col}) and a normalised ({normalized_col}) quantity column, "
                f"and their values differ (per-run factor "
                f"{quant_stats['normalization_factor_min']:.2f} to {quant_stats['normalization_factor_max']:.2f}). "
                f"alphaPhos used {chosen_col} ({kind}). For the other column, set "
                f"advanced={{'quantification_normalization': "
                f"{'raw' if kind == 'normalized' else 'normalized'!r}}}."
            )
        elif kind == "raw":
            has_normalized = any(
                quant_column_kind(engine, c) == "normalized"
                for c in QUANT_COLUMN_CANDIDATES[engine][level_used]
            )
            if has_normalized:
                msg = (
                    f"The report has no normalised quantity column at level {level_used!r}. "
                    f"alphaPhos used the raw column {chosen_col}. Set "
                    f"advanced={{'quantification_normalization': 'raw'}} to request it explicitly."
                )
        if msg:
            warnings.warn(msg, UserWarning, stacklevel=3)
            logger.warning(msg)

    if chosen_col != COL_CANONICAL_QUANT:
        df = df.copy()
        df[COL_CANONICAL_QUANT] = df[chosen_col]

    logger.info("Using quantification column: %r (level=%s, kind=%s)", chosen_col, level_used, kind)
    return df, chosen_col, level_used, quant_stats


def enable_verbose_logging(logger: logging.Logger) -> None:
    """Make ``logger`` emit INFO to stderr for the ``verbose=True`` convenience path.

    Attaches a ``StreamHandler`` once and lowers the level to INFO only when
    the logger is unconfigured or *less* permissive -- a user who already set
    DEBUG keeps DEBUG.  ``verbose=False`` callers must NOT touch the logger at
    all (library code should never raise a level the user configured).
    """
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
