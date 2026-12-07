"""Checks that tell whether a differential-test table can be believed.

* :func:`p_value_diagnostics` -- what the p-value distribution of one result
  table looks like: share below 0.05, estimated proportion of true nulls
  (Storey & Tibshirani 2003), and whether large p-values pile up (the
  signature of a mis-specified test).
* :func:`calibration_check` -- the same analysis re-run on permuted group
  labels.  Permuted labels carry no group difference, so a calibrated
  analysis gives ~5 % of p < 0.05 and (almost) no FDR hits.  An analysis that
  finds "hits" between randomly labelled patients -- because repeated samples
  were counted as replicates, or imputed values drove the test -- will find
  them between the real groups for the same wrong reason.

Neither replaces a validated method; they make a mis-specified analysis
visible on the user's own data, where simulations cannot reach.
"""

from __future__ import annotations

import itertools
import logging
import math
import numbers
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.constants import LAYER_INTENSITY_LOG2

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

# Cap on the label permutations that are enumerated before sampling at random.
_MAX_ENUMERATED = 20000


def p_value_diagnostics(
    result: pd.DataFrame, *, p_col: str = "p_value", n_bins: int = 20, pi0_lambda: float = 0.5
) -> dict:
    """Summarise the p-value distribution of one result table.

    Parameters
    ----------
    result : pandas.DataFrame
        Any alphaPhos test table with a p-value column.
    p_col : str
    n_bins : int
        Bins of the returned histogram on [0, 1].
    pi0_lambda : float
        Storey's tuning point: p-values above it are taken to be nulls.

    Returns
    -------
    dict
        ``n_tested``; ``frac_below_0.05`` / ``frac_below_0.01`` (0.05 and
        0.01 if nothing differs); ``pi0`` -- the estimated share of true
        nulls, ``#{p > lambda} / ((1 - lambda) n)``, capped at 1, and
        ``pi0_raw`` uncapped; ``histogram`` (counts per bin) and ``bin_edges``;
        ``ks_statistic`` against the uniform distribution; and ``shape``:

        - ``"uniform"``: no excess of small p-values -- nothing detectable,
          and no sign of a problem;
        - ``"signal"``: excess of small p-values over a flat remainder -- the
          healthy picture of a data set with real differences;
        - ``"excess_large"``: p-values pile up towards 1 (``pi0_raw`` well
          above 1).  The test is conservative or mis-specified for part of
          the features (over-estimated variance, a few distinct values per
          feature, a wrong model); FDR estimates are then unreliable;
        - ``"too_few"``: fewer than 100 tested features, no call.
    """
    if p_col not in result.columns:
        raise KeyError(f"{p_col!r} not in result columns: {list(result.columns)}")
    if not 0.0 < pi0_lambda < 1.0:
        raise ValueError(f"pi0_lambda must be in (0, 1); got {pi0_lambda}")
    p = pd.to_numeric(result[p_col], errors="raise").to_numpy(dtype=np.float64)
    p = p[~np.isnan(p)]
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError(
            f"column {p_col!r} holds values outside [0, 1]; these are not p-values "
            f"(range {float(p.min()):.3g} to {float(p.max()):.3g})."
        )
    n = int(p.size)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts = np.histogram(p, bins=edges)[0]
    out: dict = {
        "n_tested": n,
        "histogram": counts.tolist(),
        "bin_edges": edges.tolist(),
        "pi0_lambda": float(pi0_lambda),
    }
    if n == 0:
        out.update(
            {
                "frac_below_0.05": float("nan"),
                "frac_below_0.01": float("nan"),
                "pi0": float("nan"),
                "pi0_raw": float("nan"),
                "ks_statistic": float("nan"),
                "shape": "too_few",
            }
        )
        return out
    pi0_raw = float(np.mean(p > pi0_lambda) / (1.0 - pi0_lambda))
    below_05 = float(np.mean(p < 0.05))
    out.update(
        {
            "frac_below_0.05": below_05,
            "frac_below_0.01": float(np.mean(p < 0.01)),
            "pi0": min(pi0_raw, 1.0),
            "pi0_raw": pi0_raw,
            "ks_statistic": float(stats.kstest(p, "uniform").statistic),
        }
    )
    if n < 100:
        out["shape"] = "too_few"
        return out
    # Standard errors of the two proportions under a uniform distribution.
    se_pi0 = math.sqrt(pi0_lambda / ((1.0 - pi0_lambda) * n))
    se_small = math.sqrt(0.05 * 0.95 / n)
    if pi0_raw > 1.0 + 4.0 * se_pi0 and pi0_raw > 1.05:
        out["shape"] = "excess_large"
    elif below_05 > 0.05 + 4.0 * se_small:
        out["shape"] = "signal"
    else:
        out["shape"] = "uniform"
    return out


def _relabelings(
    is_treatment: np.ndarray,
    units: np.ndarray | None,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[str, int, list[np.ndarray]]:
    """Distinct relabelings of a two-level factor, the real one excluded.

    Returns ``(scheme, n_available, relabelings)``; each relabeling is a bool
    array "sample is treatment".  The mirror image of a labelling (every
    label swapped) gives the same two-sided test, so it counts as the same
    labelling.
    """
    n = is_treatment.size
    if units is None:
        scheme = "samples"
        unit_of_sample = np.arange(n)
    else:
        codes, _ = pd.factorize(units, sort=True)
        mixed = np.array([len(set(is_treatment[codes == b])) > 1 for b in range(codes.max() + 1)])
        if mixed.all():
            scheme = "within_units"
        elif not mixed.any():
            scheme = "units"
        else:
            raise ValueError(
                "calibration_check: some units hold both compared levels and some only one; "
                "labels can be permuted between units or within units, not both. Restrict "
                "the samples to one of the two situations."
            )
        unit_of_sample = codes

    if scheme == "within_units":
        n_units = int(unit_of_sample.max()) + 1
        # A flip of every unit is the mirror image of no flip: fix the first unit.
        n_available = 2 ** (n_units - 1) - 1
        patterns: list[tuple[int, ...]] = []
        if n_available <= _MAX_ENUMERATED:
            patterns = [
                (0, *rest) for rest in itertools.product((0, 1), repeat=n_units - 1) if any(rest)
            ]
            if len(patterns) > n_permutations:
                keep = rng.choice(len(patterns), size=n_permutations, replace=False)
                patterns = [patterns[i] for i in sorted(keep)]
        else:
            seen: set[tuple[int, ...]] = set()
            while len(seen) < n_permutations:
                rest = tuple(int(x) for x in rng.integers(0, 2, size=n_units - 1))
                if any(rest):
                    seen.add((0, *rest))
            patterns = sorted(seen)
        out = []
        for pattern in patterns:
            flip = np.asarray(pattern, dtype=bool)[unit_of_sample]
            out.append(np.where(flip, ~is_treatment, is_treatment))
        return scheme, n_available, out

    # Between-unit permutation: which units carry the treatment label.
    n_units = int(unit_of_sample.max()) + 1
    unit_is_treatment = np.zeros(n_units, dtype=bool)
    unit_is_treatment[unit_of_sample[is_treatment]] = True
    k = int(unit_is_treatment.sum())
    real = frozenset(np.flatnonzero(unit_is_treatment).tolist())
    mirror = frozenset(np.flatnonzero(~unit_is_treatment).tolist())
    symmetric = 2 * k == n_units
    n_total = math.comb(n_units, k)
    n_available = (n_total // 2 if symmetric else n_total) - 1

    def canonical(chosen: frozenset[int]) -> frozenset[int]:
        if symmetric and 0 not in chosen:
            return frozenset(range(n_units)) - chosen
        return chosen

    excluded = {canonical(real), canonical(mirror)} if symmetric else {real}
    chosen_sets: list[frozenset[int]] = []
    if n_total <= _MAX_ENUMERATED:
        every = {canonical(frozenset(c)) for c in itertools.combinations(range(n_units), k)}
        candidates = sorted(every - excluded, key=sorted)
        if len(candidates) > n_permutations:
            keep = rng.choice(len(candidates), size=n_permutations, replace=False)
            candidates = [candidates[i] for i in sorted(keep)]
        chosen_sets = candidates
    else:
        seen_sets: set[frozenset[int]] = set()
        while len(seen_sets) < n_permutations:
            draw = canonical(frozenset(rng.choice(n_units, size=k, replace=False).tolist()))
            if draw not in excluded:
                seen_sets.add(draw)
        chosen_sets = sorted(seen_sets, key=sorted)
    out = []
    for chosen in chosen_sets:
        unit_flag = np.zeros(n_units, dtype=bool)
        unit_flag[list(chosen)] = True
        out.append(unit_flag[unit_of_sample])
    return scheme, n_available, out


def calibration_check(
    adata: ad.AnnData,
    *,
    condition_column: str,
    comparison: tuple[str, str],
    covariates: list[str] | None = None,
    block_column: str | None = None,
    block_model: str = "fixed",
    unit_column: str | None = None,
    layer: str | None = LAYER_INTENSITY_LOG2,
    advanced: dict | None = None,
    missing: str = "observed",
    min_obs_per_group: int = 2,
    n_permutations: int = 20,
    fdr_threshold: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Re-run a two-level comparison on permuted labels: does the analysis invent hits?

    The samples of the two compared levels are relabelled at random and
    tested exactly as :func:`alphaphos.diff_exp_limma_contrasts` would test
    them (same covariates, block, missing-value options).  The labels move
    between *independent experimental units*, named by ``unit_column``:

    - no unit column: every sample is its own unit, samples are relabelled;
    - units that each hold ONE of the two levels (patients in a
      disease-vs-healthy comparison): whole units are relabelled, all samples
      of a patient together;
    - units that each hold BOTH levels (paired design): the two labels are
      swapped within randomly chosen units.

    ``unit_column`` defaults to ``block_column``.  The two are separate so the
    check can answer its most useful question: give ``unit_column="patient"``
    and *no* ``block_column`` to see what happens when several samples of a
    patient are tested as independent replicates, then add
    ``block_column="patient", block_model="random"`` and compare.

    Read the result like this: across relabelings, ``frac_p_below_0.05``
    should average about 0.05 and ``n_fdr_hits`` should be 0 in most of them.
    If permuted labels regularly give FDR hits, the hits of the real labels
    cannot be trusted either.

    The check is one-sided.  Real group differences make the permuted data
    *more* variable, so a clean result does not prove calibration; an inflated
    one does prove a problem.  Without ``unit_column`` a repeated-measures
    problem stays invisible, because relabelling single samples spreads every
    patient over both groups.

    Parameters
    ----------
    adata, condition_column, covariates, block_column, block_model, layer, advanced,
    missing, min_obs_per_group
        As in :func:`alphaphos.diff_exp_limma_contrasts`.
    comparison : (treatment, control)
    unit_column : str, optional
        ``obs`` column of the independent experimental units (patient,
        animal, culture).  Defaults to ``block_column``.
    n_permutations : int
        Relabelings to run.  Fewer are run when fewer distinct ones exist
        (3 vs 3 units allow 9); ``.attrs["n_distinct_available"]`` says how
        many there are.  Each one costs one differential test.
    fdr_threshold : float
    seed : int

    Returns
    -------
    pandas.DataFrame
        One row per relabeling: ``n_tested``, ``frac_p_below_0.05``,
        ``frac_p_below_0.01``, ``n_fdr_hits``.  ``.attrs`` holds ``scheme``
        (``"samples"``, ``"units"`` or ``"within_units"``), ``unit_column``,
        ``n_distinct_available``, ``n_skipped`` (relabelings whose design
        could not be fitted, e.g. the permuted label coincides with a
        covariate), the same numbers for the real labels under ``observed``,
        and ``summary`` (mean fraction of p < 0.05, share of relabelings with
        any FDR hit, median and maximum number of FDR hits).
    """
    from alphaphos.stats.diff_exp import diff_exp_limma_contrasts

    treatment, control = str(comparison[0]), str(comparison[1])
    if treatment == control:
        raise ValueError("treatment and control must be different levels.")
    if condition_column not in adata.obs.columns:
        raise KeyError(f"condition_column {condition_column!r} not in adata.obs")
    if block_column is not None and block_column not in adata.obs.columns:
        raise KeyError(f"block_column {block_column!r} not in adata.obs")
    if unit_column is None:
        unit_column = block_column
    elif unit_column not in adata.obs.columns:
        raise KeyError(f"unit_column {unit_column!r} not in adata.obs")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, numbers.Integral):
        raise ValueError(f"n_permutations must be an integer; got {n_permutations!r}")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    labels = adata.obs[condition_column].astype(str)
    missing_levels = [lv for lv in (treatment, control) if lv not in set(labels)]
    if missing_levels:
        raise ValueError(
            f"level(s) {missing_levels} not in adata.obs[{condition_column!r}]: "
            f"{sorted(set(labels))}"
        )
    sub = adata[labels.isin([treatment, control]).to_numpy()].copy()
    is_treatment = (sub.obs[condition_column].astype(str) == treatment).to_numpy()
    units = None if unit_column is None else sub.obs[unit_column].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    scheme, n_available, relabelings = _relabelings(is_treatment, units, n_permutations, rng)
    if not relabelings:
        raise ValueError(
            "calibration_check: the design allows no relabeling other than the real one "
            f"({int(is_treatment.sum())} vs {int((~is_treatment).sum())} samples"
            f"{'' if unit_column is None else f', units from {unit_column!r}'})."
        )

    column = "__calibration_label__"

    def run(flags: np.ndarray) -> dict:
        sub.obs[column] = np.where(flags, "treatment", "control")
        table = diff_exp_limma_contrasts(
            sub,
            condition_column=column,
            contrasts={"contrast": ("treatment", "control")},
            covariates=covariates,
            block_column=block_column,
            block_model=block_model,
            layer=layer,
            advanced=advanced,
            missing=missing,
            min_obs_per_group=min_obs_per_group,
        )["contrast"]
        p = table["p_value"].to_numpy(dtype=np.float64)
        p = p[np.isfinite(p)]
        return {
            "n_tested": int(p.size),
            "frac_p_below_0.05": float(np.mean(p < 0.05)) if p.size else float("nan"),
            "frac_p_below_0.01": float(np.mean(p < 0.01)) if p.size else float("nan"),
            "n_fdr_hits": int((table["fdr"] < fdr_threshold).sum()),
        }

    package_logger = logging.getLogger("alphaphos")
    previous = package_logger.level
    package_logger.setLevel(logging.ERROR)
    rows: list[dict] = []
    n_skipped = 0
    try:
        # The real labels first, unguarded: a design that cannot be fitted at
        # all is the caller's error and must surface.
        observed = run(is_treatment)
        for flags in relabelings:
            try:
                rows.append(run(flags))
            except ValueError:
                n_skipped += 1
    finally:
        package_logger.setLevel(previous)
    if not rows:
        raise ValueError(
            "calibration_check: none of the relabelings gave a design that could be fitted "
            "(the permuted label coincides with a covariate or a block in every one of them)."
        )

    out = pd.DataFrame(rows)
    out.index.name = "permutation"
    hits = out["n_fdr_hits"].to_numpy()
    out.attrs["scheme"] = scheme
    out.attrs["unit_column"] = unit_column
    out.attrs["n_distinct_available"] = int(n_available)
    out.attrs["n_skipped"] = int(n_skipped)
    out.attrs["observed"] = observed
    out.attrs["fdr_threshold"] = float(fdr_threshold)
    out.attrs["summary"] = {
        "n_permutations": len(out),
        "mean_frac_p_below_0.05": float(out["frac_p_below_0.05"].mean()),
        "max_frac_p_below_0.05": float(out["frac_p_below_0.05"].max()),
        "share_with_fdr_hits": float(np.mean(hits > 0)),
        "median_fdr_hits": float(np.median(hits)),
        "max_fdr_hits": int(hits.max()),
        "observed_fdr_hits": int(observed["n_fdr_hits"]),
    }
    logger.info(
        "calibration_check (%s relabelled, %d of %d distinct): mean share of p < 0.05 = %.3f "
        "(expected 0.05); %d of %d relabelings give FDR hits (median %g, max %d); real labels: "
        "%d hits",
        scheme,
        len(out),
        n_available,
        out.attrs["summary"]["mean_frac_p_below_0.05"],
        int((hits > 0).sum()),
        len(out),
        np.median(hits),
        int(hits.max()),
        observed["n_fdr_hits"],
    )
    return out
