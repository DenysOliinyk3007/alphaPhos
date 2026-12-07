"""Phosphosite changes adjusted for the change of the parent protein.

A phosphosite can go up because the site is phosphorylated more, or because
there is more of the protein.  With a matched (non-enriched) proteome
measurement the two can be separated at the level of the fitted contrasts
(Kohler et al. 2023, MSstatsPTM)::

    log2fc_adjusted = log2fc_site - log2fc_protein
    se_adjusted     = sqrt(se_site^2 + se_protein^2)
    df_adjusted     = (se_site^2 + se_protein^2)^2
                      / (se_site^4 / df_site + se_protein^4 / df_protein)

(the last line is the Welch-Satterthwaite approximation), and the adjusted
t-statistic is referred to a t-distribution with ``df_adjusted``.  Here the
standard errors and degrees of freedom are the *moderated* ones of the two
limma-style fits.

Compared with dividing every sample's site intensity by its protein
intensity (:func:`alphaphos.proteome.phospho_over_proteome`) this

* needs no one-to-one pairing of phospho and proteome runs, only the same
  conditions in both;
* does not multiply the missing values (a per-sample ratio is missing as soon
  as either measurement is);
* reports the unadjusted site change, the protein change and the adjusted
  change side by side, so the reader sees what the adjustment did.

Two cautions.  The formula treats the two estimates as independent.  When
both come from the same biological samples they usually share sample-to-sample
variation, the true variance of the difference is then smaller, and the
adjusted test is conservative.  And adjustment is not always the question
asked: a site that follows its protein is still more phosphorylated per cell,
which is what a kinase-activity analysis responds to -- so both views are
kept in the output.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.constants import LAYER_INTENSITY_LOG2

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

REGULATION_CLASSES = (
    "site_specific",
    "protein_driven",
    "unresolved",
    "not_regulated",
    "no_protein",
    "not_tested",
)
_REQUIRED = ("log2fc", "se", "df_moderated")
# UniProt isoform suffix: P12345-2.
_ISOFORM_SUFFIX = re.compile(r"-\d+$")


def _require_columns(table: pd.DataFrame, what: str) -> None:
    missing = [c for c in _REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(
            f"{what} lacks column(s) {missing}. Protein adjustment needs the standard error "
            "and the moderated degrees of freedom of each contrast: make the table with "
            "alphaphos.diff_exp."
        )


def match_sites_to_proteins(
    site_keys: pd.Index,
    protein_names: pd.Index,
    *,
    site_to_protein: Mapping[str, str] | None = None,
) -> pd.Series:
    """Protein-table row of every site, or ``None``.

    By default the protein part of the site key (``"P1;P2|GENE|S100|M1"`` ->
    ``P1``, ``P2``) is matched to the protein-table row names, which may
    themselves be groups (``"P1;P9"``): the first site accession found in any
    group wins, an exact match of the whole group first.  A site on an
    isoform (``P1-2``) whose isoform has no row of its own falls back to the
    row of the canonical accession (``P1``): protein tables are usually
    quantified per gene product, not per isoform.  ``site_to_protein``
    overrides all of this with an explicit ``{site key: protein row name}``
    mapping.
    """
    names = [str(n) for n in protein_names]
    if site_to_protein is not None:
        known = set(names)
        matched = [site_to_protein.get(str(k)) for k in site_keys]
        return pd.Series(
            [m if m in known else None for m in matched], index=site_keys, dtype="object"
        )
    lookup: dict[str, str] = {}
    for name in names:
        lookup.setdefault(name, name)
    for name in names:
        for accession in name.split(";"):
            accession = accession.strip()
            if accession:
                lookup.setdefault(accession, name)
    # Canonical accessions of isoform-only rows, lowest priority.
    canonical: dict[str, str] = {}
    for accession, name in lookup.items():
        canonical.setdefault(_ISOFORM_SUFFIX.sub("", accession), name)

    matched = []
    for key in site_keys:
        group = str(key).split("|", 1)[0]
        accessions = [a.strip() for a in group.split(";") if a.strip()]
        hit = lookup.get(group)
        if hit is None:
            hit = next((lookup[a] for a in accessions if a in lookup), None)
        if hit is None:
            bases = [_ISOFORM_SUFFIX.sub("", a) for a in accessions]
            hit = next((lookup[b] for b in bases if b in lookup), None)
            if hit is None:
                hit = next((canonical[b] for b in bases if b in canonical), None)
        matched.append(hit)
    return pd.Series(matched, index=site_keys, dtype="object")


def adjust_for_protein(
    phospho_result: pd.DataFrame,
    protein_result: pd.DataFrame,
    *,
    alpha: float = 0.05,
    site_to_protein: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Adjust one contrast's phosphosite table for the parent-protein change.

    Parameters
    ----------
    phospho_result : pandas.DataFrame
        Site-level table of ONE contrast with ``log2fc``, ``se`` and
        ``df_moderated`` (from :func:`alphaphos.diff_exp`),
        indexed by site key.
    protein_result : pandas.DataFrame
        Protein-level table of the SAME contrast, with the same columns,
        indexed by protein (group) name.
    alpha : float
        FDR threshold of the ``regulation_class`` column.
    site_to_protein : mapping, optional
        Explicit ``{site key: protein row name}``; see
        :func:`match_sites_to_proteins` for the default.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``phospho_result``, with

        - ``log2fc``, ``se``, ``t_stat``, ``p_value``, ``fdr``, ``df`` -- the
          protein-adjusted contrast (``NaN`` where the site or its protein
          was not tested);
        - ``log2fc_phospho``, ``se_phospho``, ``p_value_phospho``,
          ``fdr_phospho`` -- the site as measured;
        - ``log2fc_protein``, ``se_protein``, ``p_value_protein``,
          ``fdr_protein``, ``matched_protein`` -- its protein;
        - ``regulation_class``:

          * ``site_specific``  -- adjusted FDR < alpha: the site changes
            beyond its protein;
          * ``protein_driven`` -- the site changes (FDR < alpha) but not
            beyond its protein, and the protein changes in the same
            direction (FDR < alpha);
          * ``unresolved``     -- the site changes, the adjusted change is
            not significant and neither is the protein: the data do not say
            which of the two it is (the adjustment costs power);
          * ``not_regulated``  -- the site does not change, adjusted or not;
          * ``no_protein``     -- the site was tested but there is no tested
            protein to adjust by (see ``fdr_phospho`` for the site itself);
          * ``not_tested``     -- the site's own contrast was not testable.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    _require_columns(phospho_result, "phospho_result")
    _require_columns(protein_result, "protein_result")
    if not protein_result.index.is_unique:
        raise ValueError("protein_result index must be unique")

    matched = match_sites_to_proteins(
        phospho_result.index, protein_result.index, site_to_protein=site_to_protein
    )
    protein = protein_result.reindex(matched.to_numpy())

    def column(table: pd.DataFrame, name: str) -> np.ndarray:
        if name not in table.columns:
            return np.full(len(table), np.nan)
        return table[name].to_numpy(dtype=np.float64)

    fc_site, se_site = column(phospho_result, "log2fc"), column(phospho_result, "se")
    df_site = column(phospho_result, "df_moderated")
    fc_prot, se_prot = column(protein, "log2fc"), column(protein, "se")
    df_prot = column(protein, "df_moderated")

    ok = (
        np.isfinite(fc_site)
        & np.isfinite(fc_prot)
        & np.isfinite(se_site)
        & np.isfinite(se_prot)
        & (se_site > 0)
        & (se_prot > 0)
        & ~np.isnan(df_site)
        & ~np.isnan(df_prot)
        & (df_site > 0)
        & (df_prot > 0)
    )
    var_site = np.where(ok, se_site**2, np.nan)
    var_prot = np.where(ok, se_prot**2, np.nan)
    log2fc = np.where(ok, fc_site - fc_prot, np.nan)
    se = np.sqrt(var_site + var_prot)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Welch-Satterthwaite; an infinite df contributes no uncertainty.
        denominator = var_site**2 / df_site + var_prot**2 / df_prot
        df = np.where(denominator > 0, (var_site + var_prot) ** 2 / denominator, np.inf)
        df = np.where(ok, df, np.nan)
        t = log2fc / se
    p = np.full(len(phospho_result), np.nan)
    finite_df = ok & np.isfinite(df)
    p[finite_df] = 2.0 * stats.t.sf(np.abs(t[finite_df]), df[finite_df])
    gaussian = ok & ~np.isfinite(df)
    p[gaussian] = 2.0 * stats.norm.sf(np.abs(t[gaussian]))
    fdr = np.full(len(p), np.nan)
    if ok.any():
        fdr[ok] = stats.false_discovery_control(p[ok], method="bh")

    fdr_site, fdr_prot = column(phospho_result, "fdr"), column(protein, "fdr")
    site_changes = fdr_site < alpha
    adjusted_changes = fdr < alpha
    protein_follows = (fdr_prot < alpha) & (np.sign(fc_prot) == np.sign(fc_site))
    regulation = np.full(len(p), "not_regulated", dtype=object)
    regulation[site_changes & ~adjusted_changes & ~protein_follows] = "unresolved"
    regulation[site_changes & ~adjusted_changes & protein_follows] = "protein_driven"
    regulation[adjusted_changes] = "site_specific"
    regulation[~ok] = "no_protein"
    site_tested = (
        np.isfinite(fc_site) & np.isfinite(se_site) & (se_site > 0) & (df_site > 0)
    )  # NaN df compares False
    regulation[~site_tested] = "not_tested"

    out = pd.DataFrame(
        {
            "log2fc": log2fc,
            "se": np.where(ok, se, np.nan),
            "t_stat": np.where(ok, t, np.nan),
            "p_value": p,
            "fdr": fdr,
            "df": df,
            "log2fc_phospho": fc_site,
            "se_phospho": se_site,
            "p_value_phospho": column(phospho_result, "p_value"),
            "fdr_phospho": fdr_site,
            "log2fc_protein": fc_prot,
            "se_protein": se_prot,
            "p_value_protein": column(protein, "p_value"),
            "fdr_protein": fdr_prot,
            "matched_protein": matched.to_numpy(),
            "regulation_class": pd.Categorical(regulation, categories=list(REGULATION_CLASSES)),
        },
        index=phospho_result.index,
    )
    # The analysis record of the site table; its own counts of tested rows
    # do not describe the adjusted table.
    out.attrs.update(
        {k: v for k, v in phospho_result.attrs.items() if k not in ("n_tested", "n_not_tested")}
    )
    counts = out["regulation_class"].value_counts()
    out.attrs["protein_adjusted"] = True
    # Imputed values in the protein matrix are as much part of the result as
    # imputed values in the site matrix (which the copied record names).
    out.attrs["imputation_protein"] = protein_result.attrs.get("imputation")
    out.attrs["alpha"] = float(alpha)
    out.attrs["n_sites_with_protein"] = int(matched.notna().sum())
    out.attrs["n_adjusted"] = int(ok.sum())
    out.attrs["regulation_class_counts"] = {str(k): int(v) for k, v in counts.items()}
    logger.info(
        "adjust_for_protein: %d of %d sites adjusted; classes: %s",
        int(ok.sum()),
        len(out),
        out.attrs["regulation_class_counts"],
    )
    return out


def diff_exp_protein_adjusted(
    adata_phospho: ad.AnnData,
    adata_protein: ad.AnnData,
    *,
    condition_column: str,
    contrasts: tuple[str, str] | list[tuple[str, str]] | dict[str, tuple[str, str]],
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    layer: str | None = LAYER_INTENSITY_LOG2,
    protein_layer: str | None = LAYER_INTENSITY_LOG2,
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    alpha: float = 0.05,
    site_to_protein: Mapping[str, str] | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Protein-adjusted phosphosite contrasts from a phospho and a proteome ``AnnData``.

    Fits the same contrasts in both data sets with :func:`alphaphos.diff_exp`
    (same ``covariates``, block and missing-value options) and combines every
    contrast with :func:`adjust_for_protein`.  The two objects need the same
    ``condition_column`` levels -- not the same samples, and no run pairing.

    Returns
    -------
    pandas.DataFrame or dict[str, pandas.DataFrame]
        One table per contrast as described in :func:`adjust_for_protein`:
        a single table for one ``(treatment, control)`` tuple, else
        ``{name: table}`` as in :func:`alphaphos.diff_exp`.
        ``.attrs["phospho_table"]`` / ``["protein_table"]`` are not kept;
        call :func:`alphaphos.diff_exp` yourself if you need the two fits.
    """
    from alphaphos.stats.diff_exp import _normalise_contrasts, diff_exp

    for name, adata in (("adata_phospho", adata_phospho), ("adata_protein", adata_protein)):
        if condition_column not in adata.obs.columns:
            raise KeyError(f"condition_column {condition_column!r} not in {name}.obs")
    pairs, single = _normalise_contrasts(contrasts)
    shared = {
        "condition_column": condition_column,
        "contrasts": pairs,
        "covariates": covariates,
        "block_column": block_column,
        "block_model": block_model,
        "advanced": advanced,
        "missing": missing,
        "min_obs_per_group": min_obs_per_group,
    }
    site_tables = diff_exp(adata_phospho, layer=layer, **shared)
    protein_tables = diff_exp(adata_protein, layer=protein_layer, **shared)
    adjusted = {
        name: adjust_for_protein(
            site_tables[name], protein_tables[name], alpha=alpha, site_to_protein=site_to_protein
        )
        for name in site_tables
    }
    return next(iter(adjusted.values())) if single else adjusted
