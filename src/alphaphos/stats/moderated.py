"""Clean-room Smyth 2004 empirical-Bayes variance moderation (limma ``fitFDist`` / ``squeezeVar``).

Implements limma's ``fitFDist`` (method-of-moments prior estimation on
log-scaled residual variances), its intensity-dependent variant used by
*limma-trend* (Law 2014; Phipson 2016 -- the prior scale follows a natural
cubic spline in the average log-intensity), and the moderated variance /
degrees-of-freedom update.  Written from the published algorithm and the
current limma behaviour (post-2017 ``fitFDist``) so the file is MIT-compatible;
independent of R limma, inmoose and PhosPy.

Validated against inmoose's limma port: constant and trended priors, moderated
t and F agree to ~1e-12 (``tests/unit/test_stats_moderated.py``,
``tests/unit/test_stats_review.py``).

The moderation shrinks each per-feature residual variance toward a prior
estimated from all features (a constant ``s0^2``, or a per-feature ``s0_g^2``
along the trend), giving more powerful t / F tests on small-sample designs
where individual per-feature variance estimates are noisy.

**Unequal residual degrees of freedom.**  When features are fitted on their
observed values only (:mod:`alphaphos.stats.linear_model_observed`), every
feature has its own residual df.  :func:`fit_f_dist` and
:func:`moderate_variance` therefore accept a per-feature df vector, and
:func:`fit_f_dist` offers two estimators of the prior:

* ``method="moments"`` -- Smyth 2004's moment estimator with feature-specific
  df (section 6.2 of the paper).  Reproduces R limma's ``eBayes(legacy=TRUE)``
  to ~1e-10 (``tests/unit/test_stats_observed.py``).  Every feature gets the
  same weight, so features with one or two residual df -- whose log-variance
  is extremely noisy -- degrade the estimate.
* ``method="ml"`` -- a likelihood estimator: the prior scale is a
  precision-weighted moment fit on the log-variances (weights
  ``1 / (trigamma(df_g / 2) + trigamma(df0 / 2))``), and the prior df
  maximises the profile likelihood of the scaled-F marginal
  ``s_g^2 ~ s0_g^2 * F(df_g, df0)``.  Low-df features are down-weighted by
  their own sampling variance.  Same idea as the estimator limma (>= 3.62)
  switches to when the df are unequal, but an independent implementation, so
  agreement with limma there is close, not exact.

Consumed by :mod:`alphaphos.stats.linear_model`, which layers moderation on
top of a QR-based multi-contrast fit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln, polygamma

logger = logging.getLogger(__name__)

PRIOR_METHODS = ("moments", "ml")

# Search range of the likelihood estimator for the prior df.  An optimum at the
# upper end means the variances are indistinguishable from one common value
# (degenerate prior, df0 = inf).
_ML_DF0_MIN = 0.05
_ML_DF0_MAX = 1e5
_ML_GRID_SIZE = 41


@dataclass(frozen=True)
class EmpiricalBayesPrior:
    """Estimated prior parameters for the scaled-F variance model.

    Attributes
    ----------
    prior_variance : float or ndarray
        ``s0^2`` -- the scale parameter of the scaled-F prior.  A scalar for
        the constant prior; an array of shape ``(n_features,)`` when fitted
        with a covariate (limma-trend), giving each feature its own prior
        scale read off the trend.
    prior_df : float
        ``df0`` -- the shape parameter (prior degrees of freedom).  Larger
        values pull individual features harder toward ``prior_variance``.
        ``inf`` means the prior is degenerate (all variances effectively
        equal); in that case moderation reduces to using the prior variance
        directly.
    n_features_used : int
        How many finite variances entered the prior fit (after edge-case
        filtering).
    trend : bool
        Whether ``prior_variance`` follows a covariate trend.
    method : str
        Estimator that produced the prior: ``"moments"`` or ``"ml"``.
    """

    prior_variance: float | np.ndarray
    prior_df: float
    n_features_used: int
    trend: bool = False
    method: str = "moments"


#: A residual sum of squares at or below this fraction of the feature's own
#: sum of squares is rounding noise: a constant feature at log2 intensity 20
#: leaves residuals of order ``eps * 20``, not exactly 0.
ROUNDING_RSS_RATIO = (100.0 * np.finfo(np.float64).eps) ** 2


def zero_rounding_residuals(rss: np.ndarray, sum_of_squares: np.ndarray) -> np.ndarray:
    """Set residual sums of squares that are rounding noise to exactly 0.

    ``rss`` and ``sum_of_squares`` (of the observed values, per feature) have
    the same shape.  The test is relative to each feature's own magnitude, so
    it does not depend on the other features.  Without it, a majority of
    constant features sets limma's prior scale to rounding noise (~1e-30) and
    a constant feature then tests as p ~ 1e-13.
    """
    rss = np.asarray(rss, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        noise = rss <= ROUNDING_RSS_RATIO * np.asarray(sum_of_squares, dtype=np.float64)
    return np.where(noise, 0.0, rss)


def fit_f_dist(
    variances: np.ndarray,
    *,
    residual_df: float | np.ndarray,
    covariate: np.ndarray | None = None,
    method: str = "moments",
) -> EmpiricalBayesPrior:
    """Estimate the scaled-F prior of the residual variances.

    Smyth 2004 models the residual sample variances as scaled-F variates::

        s_g^2 ~ s0^2 * F(df_residual_g, df0)

    Working in log space, with ``z_g = log(s_g^2)`` and ``e_g = z_g -
    digamma(df_g/2) + log(df_g/2)``, the mean and variance of ``e_g`` yield
    the two moment equations that identify ``s0^2`` and ``df0``.

    Parameters
    ----------
    variances : ndarray
        Per-feature residual variances (``sigma^2_g``); shape ``(n_features,)``.
    residual_df : float or ndarray
        Residual degrees of freedom.  A scalar when shared across features
        (complete data); an array of shape ``(n_features,)`` when features
        were fitted on different numbers of observations.  Features with
        ``df <= 0`` carry no variance information: they are left out of the
        fit and, with a covariate, still get a prior scale from the trend.
    covariate : ndarray, optional
        Per-feature covariate (limma: ``Amean``, the average log-intensity).
        When given, ``mean(e_g)`` is replaced by a natural cubic spline fit of
        ``e`` on the covariate (limma's ``fitFDist(covariate=)``: spline df =
        ``1 + (n>=3) + (n>=6) + (n>=30)``, knots at quantiles) and the prior
        scale becomes per-feature -- this is *limma-trend*.
    method : {"moments", "ml"}
        ``"moments"`` (default) is Smyth 2004's unweighted moment estimator.
        ``"ml"`` weights every feature by the precision of its log-variance
        and estimates ``df0`` by profile maximum likelihood; prefer it when
        the residual df differ between features (see the module docstring).

    Returns
    -------
    EmpiricalBayesPrior

    Notes
    -----
    Follows current limma (post-Jan-2017 ``fitFDist``):

    * Non-finite / negative variances are dropped from the moment fit; when a
      covariate is given their prior scale is still predicted from the trend.
      Exact zeros are offset to ``1e-5 * median`` (with a warning) rather than
      dropped.  The model fits set rounding-level residuals to exact zeros
      first (:func:`zero_rounding_residuals`); this function takes the values
      as given.
    * If the moment estimator returns ``evar <= 0`` (no room for shrinkage)
      the prior is degenerate: ``df0 = inf`` and ``s0^2 = mean(variances)``
      (the pooled MLE; constant prior) or ``exp(fitted trend)`` (covariate).
    * At most one variance: ``prior_variance = that value``, ``prior_df = 0``.
    """
    variances = np.asarray(variances, dtype=np.float64)
    if variances.ndim != 1:
        raise ValueError(f"variances must be 1-D; got shape {variances.shape}")
    if method not in PRIOR_METHODS:
        raise ValueError(f"method must be one of {PRIOR_METHODS}; got {method!r}")
    n = variances.size

    df_arr = np.asarray(residual_df, dtype=np.float64)
    if df_arr.ndim == 0:
        if not np.isfinite(df_arr) or df_arr <= 0:
            raise ValueError(
                f"residual_df must be finite and > 0 for fit_f_dist; got {residual_df!r}"
            )
        df1_all = np.full(n, float(df_arr))
    else:
        if df_arr.shape != variances.shape:
            raise ValueError(
                f"residual_df shape {df_arr.shape} must match variances shape {variances.shape}"
            )
        df1_all = df_arr

    cov = None
    if covariate is not None:
        cov = np.asarray(covariate, dtype=np.float64)
        if cov.shape != variances.shape:
            raise ValueError(
                f"covariate shape {cov.shape} must match variances shape {variances.shape}"
            )
        if np.isnan(cov).any():
            raise ValueError("covariate must not contain NaN")
        finite = np.isfinite(cov)
        if not finite.all():
            # limma: push +-inf just outside the finite range.
            cov = cov.copy()
            if finite.any():
                cov[np.isneginf(cov)] = cov[finite].min() - 1
                cov[np.isposinf(cov)] = cov[finite].max() + 1
            else:
                cov = np.sign(cov)

    ok = np.isfinite(variances) & (variances > -1e-15) & np.isfinite(df1_all) & (df1_all > 1e-15)
    n_used = int(ok.sum())
    if n_used == 0:
        return EmpiricalBayesPrior(
            prior_variance=float("nan"), prior_df=float("nan"), n_features_used=0, method=method
        )
    if n_used == 1:
        return EmpiricalBayesPrior(
            prior_variance=float(variances[ok][0]), prior_df=0.0, n_features_used=1, method=method
        )
    v = variances[ok]
    df1 = df1_all[ok]

    # Spline df for the trend; fall back to the constant prior when the
    # covariate cannot support a trend (limma).
    spline_df = 0
    if cov is not None:
        spline_df = 1 + (n_used >= 3) + (n_used >= 6) + (n_used >= 30)
        spline_df = min(spline_df, int(np.unique(cov[ok]).size))
        if spline_df < 2:
            out = fit_f_dist(v, residual_df=df1, method=method)
            return EmpiricalBayesPrior(
                prior_variance=np.full(n, float(out.prior_variance)),
                prior_df=out.prior_df,
                n_features_used=out.n_features_used,
                trend=True,
                method=method,
            )

    # Zero variances: offset away from zero instead of dropping (limma).
    # Rounding-level variances of constant features are already exact zeros:
    # lm_fit and the observed-value fit apply zero_rounding_residuals.
    v = np.maximum(v, 0.0)
    m = float(np.median(v))
    if m == 0.0:
        logger.warning(
            "More than half of residual variances are exactly zero: moderation unreliable"
        )
        m = 1.0
    elif (v == 0.0).any():
        logger.warning("Zero sample variances detected; offset away from zero")
    v = np.maximum(v, 1e-5 * m)

    # Log-transform + centre by the F-distribution bias correction.
    z = np.log(v)
    e = z - digamma(df1 / 2.0) + np.log(df1 / 2.0)

    basis: np.ndarray | None = None
    basis_all: np.ndarray | None = None
    if cov is not None:
        knots = _spline_knots(cov[ok], spline_df)
        basis = _natural_spline_basis(cov[ok], knots)
        # The trend is predicted for every feature, also the excluded ones.
        basis_all = _natural_spline_basis(cov, knots)
        # Unit-norm columns, with the norms of the fitted features: the same
        # space, but least squares no longer loses a direction when the
        # covariate has a few extreme values.
        col_norm = np.linalg.norm(basis, axis=0)
        col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
        basis = basis / col_norm
        basis_all = basis_all / col_norm

    e_mean_all: float | np.ndarray
    if method == "ml":
        df0, e_mean_all = _fit_prior_ml(v, df1, e, basis, basis_all)
        if np.isfinite(df0):
            s0_sq = np.exp(e_mean_all + digamma(df0 / 2.0) - np.log(df0 / 2.0))
        else:
            s0_sq = np.exp(e_mean_all)
    else:
        if basis is None:
            e_mean_used = float(np.mean(e))
            e_var = float(np.sum((e - e_mean_used) ** 2) / (n_used - 1))
            e_mean_all = e_mean_used
        else:
            coef, *_ = np.linalg.lstsq(basis, e, rcond=None)
            fitted = basis @ coef
            rank = int(np.linalg.matrix_rank(basis))
            e_var = float(np.sum((e - fitted) ** 2) / (n_used - rank))
            e_mean_all = basis_all @ coef

        # Subtract the intrinsic sampling variance of e (trigamma(df/2)).
        e_var -= float(np.mean(polygamma(1, df1 / 2.0)))

        if e_var > 0.0:
            df0 = 2.0 * _trigamma_inverse(e_var)
            s0_sq = np.exp(e_mean_all + digamma(df0 / 2.0) - np.log(df0 / 2.0))
        else:
            # Degenerate: no room for shrinkage.
            df0 = float("inf")
            s0_sq = float(np.mean(v)) if cov is None else np.exp(e_mean_all)

    if cov is None:
        return EmpiricalBayesPrior(
            prior_variance=float(s0_sq),
            prior_df=float(df0),
            n_features_used=n_used,
            method=method,
        )
    return EmpiricalBayesPrior(
        prior_variance=np.asarray(s0_sq, dtype=np.float64),
        prior_df=float(df0),
        n_features_used=n_used,
        trend=True,
        method=method,
    )


def moderate_variance(
    variances: np.ndarray,
    *,
    residual_df: float | np.ndarray,
    prior: EmpiricalBayesPrior,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Smyth 2004 shrinkage to per-feature variances (limma ``squeezeVar``).

    ``sigma^2_moderated_g = (df0 * s0_g^2 + df_g * sigma^2_g) / (df0 + df_g)``,
    with degrees of freedom ``df_moderated_g = df0 + df_g``.  ``s0_g^2`` is
    the constant prior or, for a trended prior, that feature's value on the
    trend.

    Parameters
    ----------
    variances : ndarray
        Per-feature residual variances; shape ``(n_features,)``.
    residual_df : float or ndarray
        Residual degrees of freedom: one value shared by all features, or one
        per feature.  A feature with ``df <= 0`` (or a non-finite variance)
        contributes no variance information of its own: its moderated
        variance is the prior variance and its moderated df the prior df.
    prior : EmpiricalBayesPrior
        The output of :func:`fit_f_dist`.

    Returns
    -------
    (moderated_variances, moderated_df) : tuple of ndarray
        Both shape ``(n_features,)``.  ``moderated_df`` is ``df0 + df_g``
        capped at the pooled residual df ``sum(df_g)`` over the features with
        a finite variance, as in limma -- also for an infinite ``df0``, where
        the cap is then the moderated df of every feature.  (With thousands of
        features the cap only matters for an infinite or enormous ``df0``.)
    """
    variances = np.asarray(variances, dtype=np.float64)
    df0 = float(prior.prior_df)
    s0_sq = np.asarray(prior.prior_variance, dtype=np.float64)
    if s0_sq.ndim == 1 and s0_sq.shape != variances.shape:
        raise ValueError(
            f"trended prior has {s0_sq.size} entries but {variances.size} variances were given"
        )

    df_arr = np.asarray(residual_df, dtype=np.float64)
    if df_arr.ndim == 0:
        df_res = np.full(variances.shape, float(df_arr))
        per_feature_df = False
    else:
        if df_arr.shape != variances.shape:
            raise ValueError(
                f"residual_df shape {df_arr.shape} must match variances shape {variances.shape}"
            )
        df_res = df_arr
        per_feature_df = True

    # limma: never more df than the data set holds in total.
    informative_all = np.isfinite(variances) & np.isfinite(df_res) & (df_res > 0)
    pooled = float(df_res[informative_all].sum())
    df_cap = pooled if pooled > 0 else float("inf")

    if not np.isfinite(df0):
        # Degenerate prior -> all features shrink to s0^2.
        moderated = np.broadcast_to(s0_sq, variances.shape).astype(np.float64).copy()
        df_mod = np.full_like(variances, df_cap, dtype=np.float64)
        return moderated, df_mod

    if not per_feature_df:
        # Standard limma moderation with a shared residual df.
        moderated = (df0 * s0_sq + df_res * variances) / (df0 + df_res)
        df_mod = np.full_like(variances, min(df0 + float(df_arr), df_cap), dtype=np.float64)
        return moderated, df_mod

    # Per-feature df: a feature without residual df takes the prior alone.
    informative = np.isfinite(variances) & np.isfinite(df_res) & (df_res > 0)
    d = np.where(informative, df_res, 0.0)
    v = np.where(informative, variances, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        moderated = (df0 * s0_sq + d * v) / (df0 + d)
    df_mod = np.minimum(df0 + d, float(d.sum()))
    # df0 == 0 and no residual df: nothing is known about the variance.
    df_mod = np.where(df0 + d > 0, df_mod, np.nan)
    return moderated, df_mod


# ---------------------------------------------------------------------------
# Likelihood estimator of the prior (unequal residual df)
# ---------------------------------------------------------------------------


def _scaled_f_loglik(v: np.ndarray, log_scale: np.ndarray, df1: np.ndarray, df0: float) -> float:
    """Log-likelihood of ``v_g ~ exp(log_scale_g) * F(df1_g, df0)``, summed over features."""
    log_u = np.log(v) - log_scale
    if not np.isfinite(df0):
        # df0 -> inf: v_g / scale_g ~ chi^2_{df1} / df1.
        half = df1 / 2.0
        ll = half * np.log(half) - gammaln(half) + (half - 1.0) * log_u - half * np.exp(log_u)
    else:
        half1 = df1 / 2.0
        half0 = df0 / 2.0
        ll = (
            gammaln(half1 + half0)
            - gammaln(half1)
            - gammaln(half0)
            + half1 * (np.log(df1) - np.log(df0))
            + (half1 - 1.0) * log_u
            - (half1 + half0) * np.log1p(df1 * np.exp(log_u) / df0)
        )
    # Jacobian of u = v / scale.
    return float(np.sum(ll - log_scale))


def _weighted_trend(
    e: np.ndarray,
    weights: np.ndarray,
    basis: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | float]:
    """Precision-weighted fit of ``e`` on the trend basis (or its weighted mean)."""
    if basis is None:
        return None, float(np.sum(weights * e) / np.sum(weights))
    sw = np.sqrt(weights)
    coef, *_ = np.linalg.lstsq(basis * sw[:, None], e * sw, rcond=None)
    return coef, basis @ coef


def _fit_prior_ml(
    v: np.ndarray,
    df1: np.ndarray,
    e: np.ndarray,
    basis: np.ndarray | None,
    basis_all: np.ndarray | None,
) -> tuple[float, float | np.ndarray]:
    """Weighted-moment scale + profile-likelihood prior df.

    For a candidate ``df0`` the bias-corrected log-variances ``e_g`` have mean
    ``log s0_g^2 - digamma(df0/2) + log(df0/2)`` and variance
    ``trigamma(df1_g/2) + trigamma(df0/2)``, so the scale (constant or trend)
    is their precision-weighted fit.  ``df0`` maximises the scaled-F
    likelihood along that profile.

    Returns ``(df0, e_mean)`` where ``e_mean`` is the fitted mean of ``e``
    for *every* feature (scalar for the constant prior).
    """
    from scipy.optimize import minimize_scalar

    tri1 = polygamma(1, df1 / 2.0)

    def profile(df0: float) -> tuple[float, np.ndarray | None, np.ndarray | float]:
        tri0 = float(polygamma(1, df0 / 2.0)) if np.isfinite(df0) else 0.0
        coef, fitted = _weighted_trend(e, 1.0 / (tri1 + tri0), basis)
        shift = digamma(df0 / 2.0) - np.log(df0 / 2.0) if np.isfinite(df0) else 0.0
        log_scale = np.broadcast_to(np.asarray(fitted, dtype=np.float64) + shift, v.shape)
        return _scaled_f_loglik(v, log_scale, df1, df0), coef, fitted

    grid = np.linspace(np.log(_ML_DF0_MIN), np.log(_ML_DF0_MAX), _ML_GRID_SIZE)
    ll_grid = np.array([profile(float(np.exp(t)))[0] for t in grid])
    best = int(np.argmax(ll_grid))
    # The degenerate limit is a legitimate optimum: compare against it directly.
    ll_inf, coef_inf, fitted_inf = profile(float("inf"))
    if best == grid.size - 1 or ll_inf >= ll_grid[best]:
        df0 = float("inf")
        coef, fitted = coef_inf, fitted_inf
    else:
        lo = grid[max(best - 1, 0)]
        hi = grid[min(best + 1, grid.size - 1)]
        opt = minimize_scalar(
            lambda t: -profile(float(np.exp(t)))[0],
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-8},
        )
        df0 = float(np.exp(opt.x))
        _, coef, fitted = profile(df0)

    if basis is None or basis_all is None or coef is None:
        return df0, float(fitted)
    return df0, basis_all @ coef


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spline_knots(x: np.ndarray, spline_df: int) -> np.ndarray:
    """Knots of limma's ``ns(covariate, df=spline_df, intercept=TRUE)``.

    ``spline_df - 2`` interior knots at equally spaced quantiles of ``x``
    plus the two boundary knots at ``min(x)`` / ``max(x)``.  (R's ``ns`` with
    an intercept has ``df - 2`` interior knots.)
    """
    n_interior = max(int(spline_df) - 2, 0)
    interior = (
        np.quantile(x, np.linspace(0.0, 1.0, n_interior + 2)[1:-1])
        if n_interior > 0
        else np.empty(0)
    )
    knots = np.concatenate(
        ([float(np.min(x))], np.asarray(interior, dtype=float), [float(np.max(x))])
    )
    # A covariate with many ties can put an interior knot on a boundary, or two
    # interior knots on one value.  A repeated knot divides by zero in the
    # basis; without it the spline simply has one dimension less.
    return np.unique(knots)


def _natural_spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis with the given knots (incl. boundary), intercept included.

    Truncated-power representation (Hastie, Tibshirani & Friedman, *ESL* eq.
    5.4-5.5): ``N_1 = 1``, ``N_2 = x``, ``N_{k+2} = d_k(x) - d_{K-1}(x)`` for
    ``k = 1..K-2`` with ``d_k(x) = [(x - xi_k)_+^3 - (x - xi_K)_+^3] / (xi_K -
    xi_k)``.  Spans the same ``K``-dimensional function space as R's
    ``ns(x, knots, intercept=TRUE)``, so least-squares fitted values are
    identical; only the coefficients differ.  With ``K = 2`` (no interior
    knots) this is the linear basis.

    ``x`` and the knots are first mapped onto ``[0, 1]`` by the boundary
    knots.  An affine change of variable leaves the spline space unchanged;
    without it the cubic terms reach ``range(x)**3`` and the basis is
    ill-conditioned when the covariate has extreme values.
    """
    x = np.asarray(x, dtype=np.float64)
    knots = np.asarray(knots, dtype=np.float64)
    K = knots.size
    width = float(knots[-1] - knots[0])
    if width > 0.0:
        x = (x - knots[0]) / width
        knots = (knots - knots[0]) / width
    cols = [np.ones_like(x), x]
    if K > 2:
        xi_K = knots[-1]

        def d(k: int) -> np.ndarray:
            xi_k = knots[k]
            return (np.clip(x - xi_k, 0, None) ** 3 - np.clip(x - xi_K, 0, None) ** 3) / (
                xi_K - xi_k
            )

        d_last = d(K - 2)
        for k in range(K - 2):
            cols.append(d(k) - d_last)
    return np.column_stack(cols)


def _trigamma_inverse(y: float, *, tol: float = 1e-10) -> float:
    """Invert the trigamma function: find x > 0 such that ``polygamma(1, x) == y``.

    Uses bracketed root-finding (scipy.optimize.brentq).  Trigamma is
    monotonically decreasing on ``x > 0``, going from ``+inf`` at ``x -> 0+``
    to ``0`` as ``x -> inf``.  We bracket around the asymptotic estimates:

    * Small ``x``: ``trigamma(x) ~ 1/x^2`` for very small ``x``,
      ``trigamma(x) ~ 1/x + 1/2 + O(x)`` near ``x = 1``.
    * Large ``x``: ``trigamma(x) ~ 1/x + 1/(2 x^2)``.

    So ``x_guess ~ max(1/sqrt(y), 1/y)`` is in the right ballpark; we
    grow / shrink the bracket until it straddles the root and then let
    brentq do the rest.
    """
    from scipy.optimize import brentq

    y = float(y)
    if not np.isfinite(y) or y <= 0.0:
        raise ValueError(f"trigamma_inverse expects a positive finite y; got {y!r}")

    # An initial guess covering both asymptotic regimes.
    x0 = max(1.0 / np.sqrt(y), 1.0 / (y + 1.0))

    def _f(x: float) -> float:
        return float(polygamma(1, x)) - y

    # Grow the bracket outward until _f changes sign.  polygamma(1, .) is
    # monotone decreasing on (0, inf), so `_f(lo) > 0 > _f(hi)` iff
    # trigamma(lo) > y > trigamma(hi).
    lo = x0
    hi = x0
    for _ in range(60):
        if _f(lo) > 0 and _f(hi) < 0:
            break
        if _f(lo) <= 0:
            lo = lo * 0.5
        if _f(hi) >= 0:
            hi = hi * 2.0
    else:
        raise RuntimeError(
            f"trigamma_inverse: could not bracket the root for y={y!r} "
            f"(final lo={lo}, hi={hi}, f(lo)={_f(lo)}, f(hi)={_f(hi)})"
        )
    return float(brentq(_f, lo, hi, xtol=tol, rtol=tol))
