"""On/off detection and provenance of imputed values.

Guards against a well-known failure mode of impute-then-limma on small
groups: when hybrid imputation fills a whole comparison group with the
MNAR down-shift (a near-constant, tiny-variance value), the moderated
t-test reports an inflated fold-change and over-confident FDR for
every one of those "on/off" features -- entirely driven by invented
numbers.

Two tools:

- :func:`on_off_detection` -- report per-feature detection call
  (``on_in_treatment``, ``on_in_control``, ``both``, ``absent``) with the
  raw counts.  The call is a count rule; next to it, Fisher's exact test of
  "detected / not detected" by group says whether the pattern could be
  chance (``detection_p_value``, ``detection_fdr``).  With 3 vs 3 samples it
  cannot be significant -- the smallest attainable p-value is 0.1 -- which
  is the honest answer for such a design.
- :func:`annotate_imputed_provenance` -- add per-hit observation counts
  and an ``imputed_driven`` flag to a :func:`alphaphos.diff_exp` result
  computed on an imputed matrix.  Users then either filter or clearly mark
  those rows.

Without imputation, :func:`alphaphos.diff_exp` tests every site on its
measured values, and the sites it cannot test (seen in one group only) are
the ones :func:`on_off_detection` reports::

    on_off = ap.on_off_detection(adata, condition_column="cond", comparison=("EGF", "ctrl"))
    result = ap.diff_exp(adata, condition_column="cond", contrasts=("EGF", "ctrl"))

``diff_exp_limma_observed_only``, which combined the two, was removed in 0.25.2.

The pattern matches the community convention (MSstats, Perseus's
present/absent call, DEqMS) of separating **detection** (feature seen
in one group, not the other) from **quantification** (fold-change and
p-value between two well-observed groups).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.constants import LAYER_INTENSITY_LOG2, LAYER_IS_IMPUTED

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)


DetectionCall = Literal["on_in_treatment", "on_in_control", "both", "absent"]


def on_off_detection(
    adata: ad.AnnData,
    *,
    condition_column: str,
    comparison: tuple[str, str],
    min_observed_per_group: int = 3,
    layer: str | None = LAYER_INTENSITY_LOG2,
) -> pd.DataFrame:
    """Per-feature detection call for a two-group contrast.

    A feature is:

    - ``both``            -- observed in >= ``min_observed_per_group`` samples
                            of BOTH groups.  Eligible for limma.
    - ``on_in_treatment`` -- observed in >= threshold of ``treatment`` and
                            < threshold in ``control``.  "Up" detection.
    - ``on_in_control``   -- observed in >= threshold of ``control`` and
                            < threshold in ``treatment``.  "Down" detection.
    - ``absent``          -- fails threshold in both groups.  Neither
                            testable nor detected reliably in either arm.

    Parameters
    ----------
    adata
        AnnData ``(n_samples, n_sites)``.  Uses ``layer`` (default
        ``"intensity_log2"``) to determine missingness; pass ``None`` to
        use ``adata.X``.  **Must be pre-imputation** -- the whole point
        is to count observed vs missing before any imputation fills in.
    condition_column
        Column in ``adata.obs`` that carries the group labels.
    comparison
        ``(treatment, control)`` tuple.  Same convention as
        :func:`alphaphos.diff_exp`; positive log2FC / "on_in_treatment"
        means up in ``treatment``.
    min_observed_per_group
        Threshold count for calling a feature "present" in a group.
        Default 3 (matches the reviewer feedback that motivated this
        module).
    layer
        Which layer's missingness to use.  Default ``"intensity_log2"``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``adata.var_names``, with columns:

        - ``n_observed_treatment`` : int
        - ``n_observed_control`` : int
        - ``call`` : one of ``{"both", "on_in_treatment", "on_in_control", "absent"}``
        - ``detection_p_value`` : two-sided Fisher exact test that the
          detection rate differs between the groups
        - ``detection_fdr`` : Benjamini-Hochberg over the features that are
          detected in some but not all samples.  A feature seen in every
          sample or in none cannot differ in detection (p = 1); leaving it
          out of the correction is valid because the test is conditional on
          the number of detections, and it keeps thousands of complete
          features from hiding the few informative ones.

        ``.attrs["provenance"]`` records the contrast and threshold used,
        ``n_detection_tests`` (size of the corrected family) and
        ``min_attainable_detection_p``: the p-value of "detected in every
        treatment sample, in no control sample".  If that is above your
        threshold, the design cannot support any detection call.

    Notes
    -----
    Detection is counted on measured values.  Values that an alphaPhos
    imputer filled in (marked in ``layers["is_imputed"]``) are not counted,
    so the table is the same before and after an in-place imputation;
    ``provenance["n_imputed_values_not_counted"]`` says how many there were.

    Fisher's test treats the samples as independent.  With several samples
    per patient / animal it overstates the evidence; keep one sample per unit
    or read the calls as descriptive.

    The test is about detection, not abundance: it says a site is seen more
    often in one group.  If one group was measured less deeply as a whole
    (less input, a worse run), many sites differ in detection for that reason
    alone -- compare the number of identified sites per sample first.
    """
    # Levels are compared as strings, as in diff_exp.
    treatment, control = str(comparison[0]), str(comparison[1])
    _validate_contrast(adata, condition_column, treatment, control)
    if isinstance(min_observed_per_group, bool) or int(min_observed_per_group) < 1:
        raise ValueError(
            f"min_observed_per_group must be >= 1; got {min_observed_per_group!r}. With 0 a "
            "feature that was never observed would be called present in both groups."
        )

    X = _get_layer(adata, layer=layer)
    obs_col = adata.obs[condition_column].astype(str).to_numpy()

    treat_mask = obs_col == treatment
    ctrl_mask = obs_col == control
    if not treat_mask.any() or not ctrl_mask.any():
        raise ValueError(
            f"Contrast has 0 samples on one side: n_treatment={int(treat_mask.sum())}, "
            f"n_control={int(ctrl_mask.sum())}."
        )

    not_nan, n_imputed = _measured(adata, X)
    if n_imputed:
        logger.info(
            "on_off_detection: %d values of the matrix were imputed; they are not counted as "
            "detected.",
            n_imputed,
        )
    n_treat = not_nan[treat_mask].sum(axis=0).astype(int)
    n_ctrl = not_nan[ctrl_mask].sum(axis=0).astype(int)

    ok_treat = n_treat >= min_observed_per_group
    ok_ctrl = n_ctrl >= min_observed_per_group
    call = np.full(adata.n_vars, "absent", dtype=object)
    call[ok_treat & ok_ctrl] = "both"
    call[ok_treat & ~ok_ctrl] = "on_in_treatment"
    call[~ok_treat & ok_ctrl] = "on_in_control"

    n_treat_total, n_ctrl_total = int(treat_mask.sum()), int(ctrl_mask.sum())
    detection_p = _fisher_detection_p(n_treat, n_ctrl, n_treat_total, n_ctrl_total)
    n_detected = n_treat + n_ctrl
    informative = (n_detected > 0) & (n_detected < n_treat_total + n_ctrl_total)
    detection_fdr = np.ones_like(detection_p)
    if informative.any():
        detection_fdr[informative] = stats.false_discovery_control(
            detection_p[informative], method="bh"
        )
    df = pd.DataFrame(
        {
            "n_observed_treatment": n_treat,
            "n_observed_control": n_ctrl,
            "call": call,
            "detection_p_value": detection_p,
            "detection_fdr": detection_fdr,
        },
        index=adata.var_names.copy(),
    )
    df.attrs["provenance"] = {
        "condition_column": condition_column,
        "treatment": treatment,
        "control": control,
        "min_observed_per_group": int(min_observed_per_group),
        "n_samples_treatment": int(treat_mask.sum()),
        "n_samples_control": int(ctrl_mask.sum()),
        "layer": layer,
        "n_imputed_values_not_counted": n_imputed,
        "n_both": int((call == "both").sum()),
        "n_on_in_treatment": int((call == "on_in_treatment").sum()),
        "n_on_in_control": int((call == "on_in_control").sum()),
        "n_absent": int((call == "absent").sum()),
        "n_detection_tests": int(informative.sum()),
        "min_attainable_detection_p": float(
            _fisher_detection_p(
                np.array([n_treat_total]), np.array([0]), n_treat_total, n_ctrl_total
            )[0]
        ),
    }
    logger.info(
        "on_off_detection: %s vs %s (min_obs=%d) -> both=%d, on_treatment=%d, "
        "on_control=%d, absent=%d",
        treatment,
        control,
        min_observed_per_group,
        df.attrs["provenance"]["n_both"],
        df.attrs["provenance"]["n_on_in_treatment"],
        df.attrs["provenance"]["n_on_in_control"],
        df.attrs["provenance"]["n_absent"],
    )
    return df


def annotate_imputed_provenance(
    diff_exp_result: pd.DataFrame,
    adata_pre_imputation: ad.AnnData,
    *,
    condition_column: str,
    comparison: tuple[str, str],
    min_observed_per_group: int = 3,
    layer: str | None = LAYER_INTENSITY_LOG2,
) -> pd.DataFrame:
    """Attach observation counts + an ``imputed_driven`` flag to a limma result.

    Adds columns to ``diff_exp_result`` (returns a copy):

    - ``n_observed_treatment`` : int
    - ``n_observed_control`` : int
    - ``n_missing_treatment`` : int
    - ``n_missing_control`` : int
    - ``imputed_driven`` : bool -- True if EITHER group has fewer than
      ``min_observed_per_group`` observed values.  A True here means the
      hit's fold-change and p-value are (at least partly) driven by
      imputed numbers rather than measured evidence.

    The typical use is: run the standard impute → limma flow, then call
    this to mark which rows are trustworthy.  Users filter
    ``imputed_driven == False`` for their headline table.

    Parameters
    ----------
    diff_exp_result
        One table from :func:`alphaphos.diff_exp`.  Indexed by feature; index must be a
        subset of ``adata_pre_imputation.var_names``.
    adata_pre_imputation
        The AnnData used to fit limma **before** imputation replaced any
        NaN values.  Missingness in ``layer`` (default
        ``"intensity_log2"``) drives the counts.  An object that an
        alphaPhos imputer filled in place also works: the cells it marked
        in ``layers["is_imputed"]`` count as missing.
    condition_column, comparison, min_observed_per_group, layer
        Same semantics as :func:`on_off_detection`.
    """
    treatment, control = comparison
    _validate_contrast(adata_pre_imputation, condition_column, treatment, control)

    missing_in_var = set(diff_exp_result.index) - set(adata_pre_imputation.var_names)
    if missing_in_var:
        raise KeyError(
            f"{len(missing_in_var)} rows of diff_exp_result are not in "
            f"adata_pre_imputation.var_names (e.g. {sorted(missing_in_var)[:3]}). "
            "Pass the pre-imputation AnnData that was collapsed/filtered "
            "identically to the one limma tested."
        )

    var_index = adata_pre_imputation.var_names.get_indexer(diff_exp_result.index)
    X = _get_layer(adata_pre_imputation, layer=layer)
    obs_col = adata_pre_imputation.obs[condition_column].astype(str).to_numpy()

    treat_mask = obs_col == treatment
    ctrl_mask = obs_col == control
    n_treat_samples = int(treat_mask.sum())
    n_ctrl_samples = int(ctrl_mask.sum())

    not_nan = _measured(adata_pre_imputation, X)[0][:, var_index]
    n_treat_obs = not_nan[treat_mask].sum(axis=0).astype(int)
    n_ctrl_obs = not_nan[ctrl_mask].sum(axis=0).astype(int)
    n_treat_missing = n_treat_samples - n_treat_obs
    n_ctrl_missing = n_ctrl_samples - n_ctrl_obs

    out = diff_exp_result.copy()
    out["n_observed_treatment"] = n_treat_obs
    out["n_observed_control"] = n_ctrl_obs
    out["n_missing_treatment"] = n_treat_missing
    out["n_missing_control"] = n_ctrl_missing
    out["imputed_driven"] = (n_treat_obs < min_observed_per_group) | (
        n_ctrl_obs < min_observed_per_group
    )

    prov = dict(out.attrs.get("provenance", {}))
    prov.update(
        {
            "imputed_provenance_min_observed_per_group": int(min_observed_per_group),
            "imputed_provenance_layer": layer,
            "n_imputed_driven": int(out["imputed_driven"].sum()),
        }
    )
    out.attrs["provenance"] = prov
    logger.info(
        "annotate_imputed_provenance: %d / %d rows flagged imputed_driven "
        "(min_observed_per_group=%d)",
        int(out["imputed_driven"].sum()),
        len(out),
        min_observed_per_group,
    )
    return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fisher_detection_p(
    n_treat: np.ndarray, n_ctrl: np.ndarray, n_treat_total: int, n_ctrl_total: int
) -> np.ndarray:
    """Two-sided Fisher exact p-value of every (observed in treatment, observed in control)."""
    pairs = np.stack([n_treat, n_ctrl], axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    p_unique = np.array(
        [
            stats.fisher_exact(
                [[int(a), n_treat_total - int(a)], [int(c), n_ctrl_total - int(c)]],
                alternative="two-sided",
            )[1]
            for a, c in unique
        ],
        dtype=np.float64,
    )
    return p_unique[np.ravel(inverse)]


def _validate_contrast(
    adata: ad.AnnData, condition_column: str, treatment: str, control: str
) -> None:
    if condition_column not in adata.obs.columns:
        raise KeyError(
            f"condition_column={condition_column!r} not in adata.obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    if treatment == control:
        raise ValueError("treatment and control must be different levels.")
    levels = set(adata.obs[condition_column].astype(str).unique())
    missing = [x for x in (treatment, control) if x not in levels]
    if missing:
        raise ValueError(
            f"Level(s) {missing} not in adata.obs[{condition_column!r}]. "
            f"Available: {sorted(levels)}"
        )


def _measured(adata: ad.AnnData, X: np.ndarray) -> tuple[np.ndarray, int]:
    """Cells of ``X`` that hold a measurement, and how many imputed cells were set aside.

    A cell is measured when it is not ``NaN`` and no imputer marked it in
    ``layers["is_imputed"]``.
    """
    measured = ~np.isnan(X)
    if LAYER_IS_IMPUTED not in adata.layers:
        return measured, 0
    imputed = np.asarray(adata.layers[LAYER_IS_IMPUTED], dtype=bool) & measured
    return measured & ~imputed, int(imputed.sum())


def _get_layer(adata: ad.AnnData, *, layer: str | None) -> np.ndarray:
    if layer is None:
        X = adata.X
    else:
        if layer not in adata.layers:
            raise KeyError(
                f"layer={layer!r} not in adata.layers. Available: {list(adata.layers.keys())}"
            )
        X = adata.layers[layer]
    from alphaphos.stats._observed import as_intensity_matrix

    return as_intensity_matrix(X, where=f"layer={layer!r}" if layer else "adata.X")
