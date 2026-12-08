"""Kinase-activity inference from a site-level result table.

:func:`kinase_activity` scores a kinase by how consistently its substrate
sites move in a contrast.  ULM (default) regresses the site statistic on
substrate membership one kinase at a time; the score is the t-value of the
slope.  MLM fits all kinases in one regression, so a site shared by two
kinases is credited to each only for its own part.  Both are the linear
models of Badia-i-Mompel et al. 2022 (decoupler); alphaPhos computes them
(:mod:`alphaphos.enrichment.ksea._scores`); the scores match decoupler 2.3.1
to 1e-12.  ULM is the linear-model form of the KSEA z-score (Wiredja
et al. 2017).

**How far to trust the p-values.**  The t-test of the score treats the sites
as independent observations.  Substrates of one kinase are not: they rise and
fall together between samples for reasons unrelated to the comparison (mean
residual correlation 0.03-0.11 within the larger substrate sets of a patient
tissue cohort), so the kinase score varies more than the model assumes.  On
comparisons between randomly split patients of one disease group of that
cohort -- where no kinase differs -- it gave p < 0.05 for 16-17 % of the
kinases and at least one kinase at FDR < 0.05 in three of four comparisons.
Read the scores as a ranking.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.enrichment.db import site_id
from alphaphos.enrichment.ksea._scores import (
    collapse_variants,
    membership_matrix,
    score_kinases,
)
from alphaphos.enrichment.ksea.network import (
    fetch_omnipath_ks_network,
    load_ptm_ks_network,
    validate_network,
)
from alphaphos.enrichment.matching import parse_alphaphos_key

logger = logging.getLogger(__name__)

METHODS = ("ulm", "mlm")


def kinase_activity(
    diff_exp_result: pd.DataFrame,
    *,
    method: Literal["ulm", "mlm"] = "ulm",
    stat_col: str = "t_stat",
    network: str | pd.DataFrame = "omnipath",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    cache_path: str | Path | None = None,
    key_column: str | None = None,
    fdr_method: str | None = None,
) -> pd.DataFrame:
    """Score kinase activity in one contrast of a site-level result table.

    Parameters
    ----------
    diff_exp_result
        One table of :func:`alphaphos.diff_exp`, or any table with a signed
        per-site statistic (e.g. PCA loadings), indexed by
        ``Protein|Gene|Site|Mult`` keys or ``Protein_AApos`` ids.  Rows
        without a statistic (sites that were not tested) are left out.
    method
        ``"ulm"`` (default): one regression per kinase.  ``"mlm"``: all
        kinases in one regression (kinases with identical substrate sets are
        fitted as one; a set that is a combination of others raises).
    stat_col
        Site statistic regressed on substrate membership.  ``"t_stat"``
        (default) weighs a site by its precision; ``"log2fc"`` is the effect
        size; any signed column works.
    network
        ``"omnipath"`` (default; fetched on first use and cached -- only the
        organism is sent), ``"ptm_db"``, or a DataFrame with ``source`` and
        ``target`` columns (``weight`` defaults to 1).
    min_substrates
        Minimum number of tested substrates of a kinase (default 5).
    organism, cache_path
        For the OmniPath fetch.
    key_column
        The column with the site keys, if they are not the index.
    fdr_method
        Deprecated; Benjamini-Hochberg is always used.

    Returns
    -------
    pandas.DataFrame, one row per kinase, sorted by ``p_value``: ``kinase``,
    ``score`` (the ULM / MLM t-value; positive = activated), ``p_value``
    (two-sided, independent sites), ``fdr`` (Benjamini-Hochberg over the
    kinases of the call), ``n_substrates`` (tested substrates), ``direction``
    (``"up"`` / ``"down"``).

    ``.attrs["provenance"]`` records the method, the statistic, the network,
    the numbers of sites and kinases and the groups of kinases MLM fitted as
    one (``identical_substrate_sets``).

    Raises
    ------
    TypeError
        For anything but a DataFrame (run :func:`alphaphos.diff_exp` first).
    ValueError
        For a missing or unsigned statistic, no overlap with the network, or
        no kinase with ``min_substrates`` tested substrates.
    RuntimeError
        ``method="mlm"`` when a substrate set is a combination of others.
    """
    if not isinstance(diff_exp_result, pd.DataFrame):
        hint = (
            " For samples, run ap.diff_exp(adata, condition_column=..., contrasts=(treatment, "
            "control)) first and pass its table."
            if hasattr(diff_exp_result, "obs") and hasattr(diff_exp_result, "var_names")
            else ""
        )
        raise TypeError(
            "kinase_activity takes a site-level result table (a pandas DataFrame); got "
            f"{type(diff_exp_result).__name__}.{hint}"
        )
    if method not in METHODS:
        raise ValueError(f"method must be 'ulm' or 'mlm', got {method!r}")
    if fdr_method is not None:
        if fdr_method != "bh":
            raise ValueError(
                f"fdr_method must be 'bh' (the only one supported); got {fdr_method!r}"
            )
        warnings.warn(
            "kinase_activity(fdr_method=...) is deprecated and has no effect: Benjamini-Hochberg "
            "is always used. The argument will be removed in alphaPhos 0.27.",
            DeprecationWarning,
            stacklevel=2,
        )
    if isinstance(min_substrates, bool) or not isinstance(min_substrates, (int, np.integer)):
        raise ValueError(f"min_substrates must be an integer >= 1; got {min_substrates!r}")
    if min_substrates < 1:
        raise ValueError(f"min_substrates must be an integer >= 1; got {min_substrates!r}")

    net = _resolve_network(network, organism=organism, cache_path=cache_path)
    result, provenance = _score_table(
        diff_exp_result,
        stat_col=stat_col,
        key_column=key_column,
        net=net,
        method=method,
        min_substrates=min_substrates,
    )
    provenance.update(_network_provenance(network, organism))
    result.attrs["provenance"] = provenance
    return result


# ---------------------------------------------------------------------------
# Scoring one table
# ---------------------------------------------------------------------------


def _score_table(
    table: pd.DataFrame,
    *,
    stat_col: str,
    key_column: str | None,
    net: pd.DataFrame,
    method: str,
    min_substrates: int,
) -> tuple[pd.DataFrame, dict]:
    """Score the kinases on one table and test the scores (t-test, independent sites)."""
    if stat_col not in table.columns:
        if "F" in table.columns:
            raise ValueError(
                f"stat_col={stat_col!r} not in diff_exp_result columns, but "
                "an 'F' column is present -- this looks like diff_exp_anova "
                "output.  Kinase activity inference (ULM/MLM) requires a "
                "**signed** per-site statistic to infer activation vs "
                "inhibition, which ANOVA does not produce.  Re-run "
                "per-contrast with diff_exp(...) and pass "
                "each contrast's DataFrame to kinase_activity separately."
            )
        raise ValueError(
            f"stat_col={stat_col!r} not in diff_exp_result columns "
            f"(available: {list(table.columns)})"
        )
    # Positional index: the table's own index may repeat a label.
    keys = (table[key_column] if key_column is not None else pd.Series(table.index)).reset_index(
        drop=True
    )
    canonical, n_input, n_matched = _canonicalise_site_ids(keys)
    if canonical.empty:
        raise ValueError(
            "No site IDs could be canonicalised to OmniPath format "
            f"({n_input} inputs). Are these alphaPhos keys or "
            "Protein_AApos IDs?"
        )
    statistic = pd.to_numeric(table[stat_col], errors="coerce").to_numpy(dtype=float)
    position = np.full(len(table), -1, dtype=np.int64)
    site_ids, matched = np.unique(canonical.to_numpy().astype(str), return_inverse=True)
    position[canonical.index.to_numpy()] = matched
    tested_keys = np.isfinite(statistic) & (position >= 0)
    n_tested = int(tested_keys.sum())
    if n_tested == 0:
        raise ValueError(
            f"Column {stat_col!r} holds no finite value for any site with a usable id: "
            "nothing was tested."
        )
    values = collapse_variants(
        np.where(tested_keys, statistic, np.nan)[None, :], position, len(site_ids)
    )
    used = np.isfinite(values[0])
    site_ids, values = site_ids[used], values[:, used]
    membership, kinases = membership_matrix(net, site_ids)
    if membership.nnz == 0:
        raise ValueError(
            f"No overlap between {n_matched} matched site IDs and "
            f"network targets ({net['target'].nunique()} targets in "
            f"the network). Check that the network uses the same site-ID format."
        )
    result = score_kinases(
        values, membership, kinases, method=method, min_substrates=min_substrates
    )
    table_out = _result_table(
        result.kinases, result.scores[0], result.df[0], result.n_substrates[0]
    )
    n_overlap = int(np.asarray((membership != 0).sum(axis=1)).ravel().astype(bool).sum())
    logger.info(
        "kinase_activity(%s): %d/%d input sites canonical, %d tested, %d in the network, "
        "%d kinases scored",
        method,
        n_matched,
        n_input,
        int(used.sum()),
        n_overlap,
        len(table_out),
    )
    provenance = {
        "method": method,
        "engine": "alphaphos",
        "stat_col": stat_col,
        "min_substrates": int(min_substrates),
        "n_input_sites": int(n_input),
        "n_canonicalised_sites": int(n_matched),
        "n_sites_tested": n_tested,
        "n_sites_used": int(used.sum()),
        "n_overlap_with_network": n_overlap,
        "n_kinases_tested": len(table_out),
        "identical_substrate_sets": result.identical,
    }
    return table_out, provenance


def _result_table(
    kinases: np.ndarray, score: np.ndarray, df: float, n_substrates: np.ndarray
) -> pd.DataFrame:
    """Kinase table: two-sided t p-value of every score, BH over the kinases."""
    with np.errstate(invalid="ignore"):
        p_value = 2.0 * stats.t.sf(np.abs(score), df) if df > 0 else np.full(score.shape, np.nan)
    fdr = np.full(score.shape, np.nan)
    finite = np.isfinite(p_value)
    if finite.any():
        fdr[finite] = stats.false_discovery_control(p_value[finite], method="bh")
    result = pd.DataFrame(
        {
            "kinase": np.asarray(kinases, dtype=object),
            "score": score,
            "p_value": p_value,
            "fdr": fdr,
            "n_substrates": np.asarray(n_substrates).astype(int),
            "direction": np.where(score >= 0, "up", "down"),
        }
    )
    return result.sort_values(["p_value", "kinase"], kind="stable").reset_index(drop=True)


def _network_provenance(network: str | pd.DataFrame, organism: str) -> dict:
    label = network if isinstance(network, str) else "user_supplied"
    return {"network": label, "organism": organism if label == "omnipath" else None}


# ---------------------------------------------------------------------------
# Network and site ids
# ---------------------------------------------------------------------------


def _resolve_network(
    network: str | pd.DataFrame,
    *,
    organism: str,
    cache_path: str | Path | None,
) -> pd.DataFrame:
    if isinstance(network, pd.DataFrame):
        return validate_network(network)
    if network == "omnipath":
        return fetch_omnipath_ks_network(organism=organism, cache_path=cache_path)
    if network == "ptm_db":
        try:
            return load_ptm_ks_network()
        except FileNotFoundError as exc:
            # The PTM functional-DB parquet is a planned Zenodo release
            # (v0.20.x era) but is not shipped with the package.  Surface
            # that clearly so users don't guess it's a broken install.
            raise FileNotFoundError(
                "network='ptm_db' requires the PTM functional-database parquet, "
                "which is not shipped with alphaPhos (planned Zenodo release). "
                "Options:\n"
                "  A) Use the OmniPath-backed network: "
                "network='omnipath' (requires internet on first call, then cached).\n"
                "  B) Build the DB locally from the source xlsx via "
                "``scripts/build_ptm_db.py``, then pass its output path to "
                "``load_ptm_ks_network(db_path=...)``.\n"
                "  C) Supply your own K-S DataFrame with 'source'/'target' "
                "columns to ``kinase_activity(network=<df>)``."
            ) from exc
    raise ValueError(f"network must be 'omnipath', 'ptm_db', or a DataFrame; got {network!r}")


def _canonicalise_site_ids(
    site_series: pd.Series,
) -> tuple[pd.Series, int, int]:
    """Convert alphaPhos ``Protein|Gene|Site|Mult`` to ``Protein_AApos``.

    Auto-detects: if the first non-null looks like an alphaPhos key,
    apply :func:`parse_alphaphos_key`; otherwise assume the IDs are
    already canonical.  Returns (canonical_series_indexed_like_input,
    n_input, n_matched).
    """
    n_input = len(site_series)
    if n_input == 0 or site_series.notna().sum() == 0:
        return pd.Series(dtype=str), n_input, 0

    sample = str(site_series.dropna().iloc[0])
    if "|" in sample:
        # alphaphos format
        def _convert(k):
            parsed = parse_alphaphos_key(str(k))
            if parsed is None:
                return None
            return site_id(parsed.protein, parsed.residue, parsed.position)

        canonical = site_series.map(_convert).dropna()
    else:
        # Assume already Protein_AApos
        canonical = site_series.astype(str).where(site_series.notna()).dropna()

    n_matched = len(canonical)
    return canonical, n_input, n_matched
