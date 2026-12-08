"""Kinase-activity inference: one function, two references for the score.

:func:`kinase_activity` scores a kinase by how consistently its substrate
sites move in a contrast and tests the score against one of two null
distributions, chosen with ``null=``:

* ``null="relabel"`` (default when the samples are given) measures the null
  spread of every kinase score on the data: the differential test is
  repeated on relabelled model residuals, and the score is read against that
  spread (see :mod:`alphaphos.enrichment.ksea.calibrated`).  Its p-values
  hold when the substrates of a kinase are correlated, which they are.
* ``null="independent"`` (the only choice for a result table) reads the score
  against the t-distribution of a regression over independent sites.

**The score.**  ULM (default) regresses the site statistic on substrate
membership one kinase at a time; the score is the t-value of the slope.  MLM
fits all kinases in one regression, so a site shared by two kinases is
credited to each only for its own part.  Both are the linear models of
Badia-i-Mompel et al. 2022 (decoupler), computed by alphaPhos
(:mod:`alphaphos.enrichment.ksea._scores`); ULM is the linear-model form of
the KSEA z-score (Wiredja et al. 2017).

**How far to trust ``null="independent"``.**  It treats the sites as
independent observations.  Substrates of one kinase are not: they rise and
fall together between samples for reasons unrelated to the comparison (mean
residual correlation 0.03-0.11 within the larger substrate sets of a patient
tissue cohort), so the kinase score varies more than the model assumes.  On
comparisons between randomly split patients of one disease group of that
cohort -- where no kinase differs -- it gave p < 0.05 for 16 % of the
kinases and at least one kinase at FDR < 0.05 in three of four comparisons.
Read its scores as a ranking.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.constants import LAYER_INTENSITY_LOG2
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

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

METHODS = ("ulm", "mlm")
NULLS = ("relabel", "independent")
# Arguments that describe the differential test or the relabelling: they need
# the samples (an AnnData), not a result table.
_SAMPLE_ONLY = ("condition_column", "contrast", "covariates", "block_column", "unit_column")


def kinase_activity(
    data: pd.DataFrame | ad.AnnData,
    *,
    null: Literal["relabel", "independent"] | None = None,
    method: Literal["ulm", "mlm"] = "ulm",
    stat_col: str = "t_stat",
    network: str | pd.DataFrame = "omnipath",
    min_substrates: int = 5,
    organism: Literal["human", "mouse", "rat"] = "human",
    cache_path: str | Path | None = None,
    key_column: str | None = None,
    condition_column: str | None = None,
    contrast: tuple[str, str] | None = None,
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    unit_column: str | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    n_permutations: int = 100,
    moderate: bool = False,
    seed: int = 0,
    fdr_method: str | None = None,
) -> pd.DataFrame:
    """Score kinase activity in a contrast and test it.

    Parameters
    ----------
    data
        Either the samples -- an AnnData (samples x sites, log2 intensities in
        ``layer``), with ``condition_column`` and ``contrast`` -- or a result
        table: one table of :func:`alphaphos.diff_exp`, or any table with a
        signed per-site statistic (e.g. PCA loadings), indexed by
        ``Protein|Gene|Site|Mult`` keys or ``Protein_AApos`` ids.
    null
        Reference distribution of the score.  ``"relabel"`` measures the null
        spread of every kinase score on relabelled residuals of the samples;
        ``"independent"`` assumes independent sites (too optimistic on real
        data: read it as a ranking).  Default: ``"relabel"`` for an AnnData,
        ``"independent"`` for a table (the only possible choice).
    method
        ``"ulm"`` (default): one regression per kinase.  ``"mlm"``: all
        kinases in one regression (kinases with identical substrate sets are
        fitted as one; a set that is a combination of others raises).
    stat_col
        Site statistic regressed on substrate membership.  ``"t_stat"``
        (default) weighs a site by its precision; ``"log2fc"`` is the effect
        size.  Any column of a table.
    network
        ``"omnipath"`` (default; fetched on first use and cached -- only the
        organism is sent), ``"ptm_db"``, or a DataFrame with ``source`` and
        ``target`` columns (``weight`` defaults to 1).
    min_substrates
        Minimum number of tested substrates of a kinase (default 5).
    organism, cache_path
        For the OmniPath fetch.
    key_column
        Table only: the column with the site keys, if they are not the index.
    condition_column, contrast, covariates, block_column, block_model, layer, advanced, missing, min_obs_per_group
        AnnData only: the differential test, as in :func:`alphaphos.diff_exp`;
        ``contrast`` is one ``(treatment, control)`` pair and only the samples
        of these two levels are used.
    unit_column, n_permutations, moderate, seed
        ``null="relabel"`` only; see
        :mod:`alphaphos.enrichment.ksea.calibrated`.  ``unit_column`` names
        the independent units (patients, animals) whose labels move together
        (default: ``block_column``); ``n_permutations`` relabelings (default
        100); ``moderate=True`` shrinks the null variances towards their trend
        against substrate-set size; ``seed`` chooses the relabelings.
    fdr_method
        Deprecated; Benjamini-Hochberg is always used.

    Returns
    -------
    pandas.DataFrame, one row per kinase, sorted by ``p_value``:

    - ``kinase``, ``score`` (the ULM / MLM t-value; positive = activated),
      ``p_value``, ``fdr`` (Benjamini-Hochberg over the kinases of the call),
      ``n_substrates`` (tested substrates), ``direction`` (``"up"`` /
      ``"down"``);
    - with ``null="relabel"`` also ``null_sd``, ``null_sd_moderated``,
      ``score_calibrated``, ``df``, ``p_value_naive``, ``fdr_naive`` and
      ``n_null`` (see :mod:`alphaphos.enrichment.ksea.calibrated`).

    ``.attrs["provenance"]`` records the method, the null, the network, the
    numbers of sites and kinases, the groups of kinases MLM fitted as one
    (``identical_substrate_sets``) and, for an AnnData, the test.

    Raises
    ------
    ValueError
        For arguments that do not fit the input (sample arguments with a
        table, ``null="relabel"`` with a table), no overlap with the network,
        or no kinase with ``min_substrates`` tested substrates.
    RuntimeError
        ``method="mlm"`` when a substrate set is a combination of others.
    """
    if method not in METHODS:
        raise ValueError(f"method must be 'ulm' or 'mlm', got {method!r}")
    if null is not None and null not in NULLS:
        raise ValueError(f"null must be 'relabel', 'independent' or None; got {null!r}")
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

    if isinstance(data, pd.DataFrame):
        given = [
            name
            for name, value in zip(
                _SAMPLE_ONLY,
                (condition_column, contrast, covariates, block_column, unit_column),
                strict=True,
            )
            if value is not None
        ]
        if moderate:
            given.append("moderate")
        if given or null == "relabel":
            reason = (
                "null='relabel' measures the null spread on the samples"
                if null == "relabel"
                else f"{', '.join(given)} describe(s) the differential test"
            )
            raise ValueError(
                f"kinase_activity got a result table, but {reason}: pass the AnnData with "
                "condition_column= and contrast=, or leave these arguments out (a table "
                "allows null='independent' only)."
            )
        net = _resolve_network(network, organism=organism, cache_path=cache_path)
        result, provenance = _score_table(
            data,
            stat_col=stat_col,
            key_column=key_column,
            net=net,
            method=method,
            min_substrates=min_substrates,
        )
        provenance.update(_network_provenance(network, organism))
        result.attrs["provenance"] = provenance
        return result

    if not (hasattr(data, "obs") and hasattr(data, "var_names")):
        raise TypeError(
            f"data must be an AnnData (the samples) or a pandas DataFrame (a result table); "
            f"got {type(data).__name__}"
        )
    if key_column is not None:
        raise ValueError("key_column applies to a result table; an AnnData uses its var_names.")
    from alphaphos.enrichment.ksea.calibrated import kinase_activity_from_samples

    return kinase_activity_from_samples(
        data,
        null=null or "relabel",
        method=method,
        stat_col=stat_col,
        network=network,
        min_substrates=min_substrates,
        organism=organism,
        cache_path=cache_path,
        condition_column=condition_column,
        contrast=contrast,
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


# ---------------------------------------------------------------------------
# A result table (null="independent")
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
    """Score the kinases on one table and test them against independent sites."""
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
    table_out = independent_table(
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
        "null": "independent",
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


def independent_table(
    kinases: np.ndarray, score: np.ndarray, df: float, n_substrates: np.ndarray
) -> pd.DataFrame:
    """Kinase table of the score read against independent sites."""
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
# Internals shared with the calibrated null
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
