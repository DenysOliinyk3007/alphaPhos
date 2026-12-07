"""Per-feature linear models fitted on observed values only.

Phosphosite matrices are 30-75 % missing, so a fit that needs a complete
matrix forces imputation before testing -- and imputed values then enter the
test as if they had been measured.  This module fits every feature on the
samples in which it was observed, exactly as R limma does when the expression
matrix contains ``NA``:

* each feature has its own residual degrees of freedom and its own unscaled
  covariance of the contrast estimates;
* a contrast that the feature's observed samples cannot identify (e.g. one of
  the two compared groups is entirely missing) is reported as not estimable
  instead of being filled in;
* the empirical-Bayes prior is estimated from variances with unequal df
  (:func:`alphaphos.stats.moderated.fit_f_dist`), and a feature without
  residual df takes the prior variance alone.

Where this differs from limma, on purpose:

* Contrast standard errors are exact for every missingness pattern.  limma's
  ``contrasts.fit`` uses one correlation matrix for all features and is
  documented as approximate when values are missing and the design is not
  orthogonal (covariates, blocking); on a 3-group + batch design with ~35 %
  missing values its standard errors were off by more than 5 % for 36 % of the
  features.
* The joint F-statistic uses each feature's own covariance of the contrasts.
  limma's F reuses the correlation matrix of the complete design for every
  feature (median 5 % off, up to 2-fold, on the same data).
* A contrast that the observed samples cannot identify is ``NaN``.  With a
  treatment-coded design limma still prints a number for it: when the
  reference group is missing, "groupB" silently becomes the mean of B.
* ``partial=True`` in :func:`moderated_f_test_observed` tests a feature on the
  part of the contrast space its observed samples identify (limma gives no
  F-statistic as soon as one coefficient is missing).

A within-block correlation (repeated measures: several samples per patient)
is handled per feature on the observed samples, with the consensus
correlation estimated by restricted maximum likelihood as in limma's
``duplicateCorrelation`` (Smyth, Michaud & Scott 2005).

Implementation: the design is orthonormalised once (``X = Q R``); for every
feature the normal equations ``Q_obs' V^-1 Q_obs`` are assembled for all
features at once and solved through a batched symmetric eigendecomposition,
which also yields the rank and the estimable directions.  ``V`` is the
compound-symmetry correlation of the blocks, whose inverse on any subset of
samples is known in closed form.  Clean-room: written from the published
methods, validated numerically against R limma 3.66
(``tests/unit/test_stats_observed.py``, ``docs/benchmark/limma_observed_reference.R``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from alphaphos.stats.moderated import (
    EmpiricalBayesPrior,
    fit_f_dist,
    moderate_variance,
    zero_rounding_residuals,
)

logger = logging.getLogger(__name__)

# The normal matrix is assembled in an orthonormal basis of the design, so its
# eigenvalues lie in [0, 1] (wider with a block correlation) and a direction
# the observed samples do not span shows up as ~1e-16.
_RANK_TOL = 1e-9
# A contrast is estimable when it has no component in the unspanned directions.
_ESTIMABLE_TOL = 1e-7
# Largest work array of one chunk of features, in float64 entries (~128 MB).
_CHUNK_ENTRIES = 2**24
# Grid of the within-block correlation for the REML profile.
_RHO_MAX = 0.98
_RHO_GRID_SIZE = 51


@dataclass(frozen=True)
class ObservedContrastFit:
    """Contrast estimates of per-feature fits on observed values.

    Attributes
    ----------
    estimates : ndarray, shape (n_features, n_contrasts)
        Contrast estimates (e.g. log2 fold changes).  ``NaN`` where the
        contrast is not estimable for the feature.
    unscaled_var : ndarray, shape (n_features, n_contrasts)
        Unscaled variance of each contrast estimate; the squared standard
        error is ``sigma_sq[g] * unscaled_var[g, j]``.
    estimable : ndarray of bool, shape (n_features, n_contrasts)
        Whether the feature's observed samples identify the contrast.
    sigma_sq : ndarray, shape (n_features,)
        Residual variance; ``NaN`` when the feature has no residual df.
    df_residual : ndarray, shape (n_features,)
        Residual degrees of freedom: observed samples minus the rank of the
        design on those samples.
    n_obs : ndarray of int, shape (n_features,)
        Number of observed samples.
    amean : ndarray, shape (n_features,)
        Mean of the observed values (limma's ``Amean``); ``NaN`` for a feature
        without observations.
    joint_quad : ndarray, shape (n_features,), or None
        Quadratic form of the joint test: ``e' Cov(e)^-1 e`` (unscaled) over
        the part of the contrast space that the feature's observed samples
        identify.  ``None`` unless the fit was made with ``joint_test=True``.
    joint_rank : ndarray of int, shape (n_features,), or None
        Dimension of that space -- the numerator df of the F-test.
    contrast_labels : tuple of str
    correlation : float
        Within-block correlation the fit used (``0.0`` = ordinary least
        squares).
    """

    estimates: np.ndarray
    unscaled_var: np.ndarray
    estimable: np.ndarray
    sigma_sq: np.ndarray
    df_residual: np.ndarray
    n_obs: np.ndarray
    amean: np.ndarray
    joint_quad: np.ndarray | None = None
    joint_rank: np.ndarray | None = None
    contrast_labels: tuple[str, ...] = ()
    correlation: float = 0.0

    @property
    def n_features(self) -> int:
        return int(self.estimates.shape[0])

    @property
    def n_contrasts(self) -> int:
        return int(self.estimates.shape[1])


# ---------------------------------------------------------------------------
# Shared machinery
# ---------------------------------------------------------------------------


class _Basis:
    """Orthonormal basis of the design, the contrasts in that basis, the blocks."""

    def __init__(
        self,
        design: np.ndarray,
        contrasts: np.ndarray | None,
        block: Sequence | np.ndarray | None,
    ) -> None:
        X = np.asarray(design, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"design must be 2-D; got shape {X.shape}")
        n_samples, n_coef = X.shape
        if n_samples <= n_coef:
            raise ValueError(
                f"design has no residual degrees of freedom: {n_samples} samples <= "
                f"{n_coef} coefficients"
            )
        rank = int(np.linalg.matrix_rank(X))
        if rank < n_coef:
            raise ValueError(f"design is rank-deficient: rank {rank} < {n_coef} coefficients")
        q, r = np.linalg.qr(X)
        self.Q = q
        self.n_samples = n_samples
        self.n_coef = n_coef
        self.QQ = (q[:, :, None] * q[:, None, :]).reshape(n_samples, n_coef * n_coef)

        self.Ct: np.ndarray | None = None
        if contrasts is not None:
            C = np.asarray(contrasts, dtype=np.float64)
            if C.ndim != 2 or C.shape[0] != n_coef:
                raise ValueError(
                    f"contrasts must have shape (n_coefficients={n_coef}, n_contrasts); "
                    f"got {C.shape}"
                )
            if C.shape[1] < 1:
                raise ValueError("need at least one contrast")
            # c' beta = (R^-T c)' (R beta): the contrast in the orthonormal basis.
            self.Ct = np.linalg.solve(r.T, C)

        self.block_rows: list[np.ndarray] = []
        self.max_block_size = 1
        if block is not None:
            labels = np.asarray(block)
            if labels.shape != (n_samples,):
                raise ValueError(
                    f"block must have one label per sample ({n_samples}); got shape {labels.shape}"
                )
            if pd.isna(labels).any():
                raise ValueError("block labels must not be missing")
            codes, uniques = pd.factorize(labels, sort=True)
            self.block_rows = [np.flatnonzero(codes == b) for b in range(len(uniques))]
            self.max_block_size = int(max(rows.size for rows in self.block_rows))

    @property
    def n_blocks(self) -> int:
        return len(self.block_rows)

    def chunk_width(self, *, joint_test: bool = False) -> int:
        widest = max(self.n_coef * self.n_coef, self.n_blocks * self.n_coef, self.n_samples)
        if joint_test and self.Ct is not None:
            n_contrasts = self.Ct.shape[1]
            widest = max(widest, n_contrasts * n_contrasts, self.n_coef * n_contrasts)
        return max(64, _CHUNK_ENTRIES // widest)

    def rho_lower_bound(self) -> float:
        """Smallest correlation for which the block covariance stays positive definite."""
        if self.max_block_size < 2:
            return 0.0
        return max(-0.9, -1.0 / (self.max_block_size - 1) + 0.02)


@dataclass
class _Moments:
    """Sufficient statistics of one chunk of features; independent of the correlation."""

    A: np.ndarray  # (G, k, k)  Q' D Q
    b: np.ndarray  # (G, k)     Q' D y
    yy: np.ndarray  # (G,)      y' D y
    n_obs: np.ndarray  # (G,)
    T: np.ndarray | None  # (G, B, k)  per-block sums of the observed rows of Q
    u: np.ndarray | None  # (G, B)     per-block sums of the observed y
    m: np.ndarray | None  # (G, B)     observed samples per block


def _moments(Y0: np.ndarray, W: np.ndarray, basis: _Basis) -> _Moments:
    """``Y0`` is the chunk with missing values set to 0; ``W`` the 0/1 observed mask."""
    n_features = Y0.shape[1]
    k = basis.n_coef
    A = (W.T @ basis.QQ).reshape(n_features, k, k)
    b = (basis.Q.T @ Y0).T
    yy = np.einsum("sg,sg->g", Y0, Y0)
    n_obs = W.sum(axis=0)
    if not basis.block_rows:
        return _Moments(A=A, b=b, yy=yy, n_obs=n_obs, T=None, u=None, m=None)
    n_blocks = basis.n_blocks
    T = np.empty((n_features, n_blocks, k))
    u = np.empty((n_features, n_blocks))
    m = np.empty((n_features, n_blocks))
    for j, rows in enumerate(basis.block_rows):
        Wb = W[rows]
        T[:, j, :] = Wb.T @ basis.Q[rows]
        u[:, j] = Y0[rows].sum(axis=0)
        m[:, j] = Wb.sum(axis=0)
    return _Moments(A=A, b=b, yy=yy, n_obs=n_obs, T=T, u=u, m=m)


@dataclass
class _Solution:
    beta: np.ndarray  # (G, k) coefficients in the orthonormal basis
    pinv: np.ndarray  # (G, k, k) pseudo-inverse of Q' V^-1 Q
    spanned: np.ndarray  # (G, k) bool: eigen-direction spanned by the observed samples
    eigvecs: np.ndarray  # (G, k, k)
    rank: np.ndarray  # (G,)
    quad: np.ndarray  # (G,) residual quadratic form r' V^-1 r
    log_pdet: np.ndarray  # (G,) log pseudo-determinant of Q' V^-1 Q
    phi: np.ndarray | None  # (G, B) block shrinkage factors
    scale: np.ndarray | float  # (1 - rho)


def _solve(mom: _Moments, rho: float | np.ndarray) -> _Solution:
    """Generalised least squares at within-block correlation ``rho`` (scalar or per feature).

    With ``V = (1 - rho) I + rho Z Z'`` on the observed samples,
    ``V^-1 = [I - sum_b phi_b 1_b 1_b'] / (1 - rho)`` and
    ``phi_b = rho / (1 - rho + rho m_b)`` where ``m_b`` counts the observed
    samples of block ``b``.  The common factor ``1 / (1 - rho)`` is kept apart
    in ``scale``.
    """
    A, b, yy = mom.A, mom.b, mom.yy
    phi = None
    scale: np.ndarray | float = 1.0
    if mom.T is not None and np.any(np.asarray(rho) != 0.0):
        rho_col = np.asarray(rho, dtype=np.float64).reshape(-1, 1)
        phi = rho_col / (1.0 - rho_col + rho_col * mom.m)
        A = A - np.einsum("gb,gbi,gbj->gij", phi, mom.T, mom.T)
        b = b - np.einsum("gb,gb,gbi->gi", phi, mom.u, mom.T)
        yy = yy - np.einsum("gb,gb,gb->g", phi, mom.u, mom.u)
        scale = 1.0 - rho_col[:, 0] if rho_col.size > 1 else float(1.0 - rho_col[0, 0])

    w, V = np.linalg.eigh(A)
    spanned = w > _RANK_TOL
    safe_w = np.where(spanned, w, 1.0)
    inv_w = np.where(spanned, 1.0 / safe_w, 0.0)
    pinv = np.einsum("gik,gk,gjk->gij", V, inv_w, V)
    beta = np.einsum("gij,gj->gi", pinv, b)
    # Normal-equation identity: r' V^-1 r = y' V^-1 y - b' beta.
    quad = np.maximum(yy - np.einsum("gi,gi->g", b, beta), 0.0) / scale
    return _Solution(
        beta=beta,
        pinv=pinv,
        spanned=spanned,
        eigvecs=V,
        rank=spanned.sum(axis=1),
        quad=quad,
        log_pdet=np.log(safe_w).sum(axis=1),
        phi=phi,
        scale=scale,
    )


def _explicit_quad(Y0: np.ndarray, W: np.ndarray, basis: _Basis, sol: _Solution) -> np.ndarray:
    """Residual quadratic form from explicit residuals (no cancellation)."""
    resid = W * (Y0 - basis.Q @ sol.beta.T)
    quad = np.einsum("sg,sg->g", resid, resid)
    if sol.phi is not None:
        for j, rows in enumerate(basis.block_rows):
            quad -= sol.phi[:, j] * resid[rows].sum(axis=0) ** 2
    return np.maximum(quad, 0.0) / sol.scale


def _chunks(n_features: int, width: int) -> Iterator[slice]:
    for start in range(0, n_features, width):
        yield slice(start, min(start + width, n_features))


def _as_matrix(Y: np.ndarray, basis: _Basis) -> np.ndarray:
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"Y must be 2-D (samples x features); got shape {Y.shape}")
    if Y.shape[0] != basis.n_samples:
        raise ValueError(f"Y has {Y.shape[0]} rows (samples) but design has {basis.n_samples}")
    return Y


def _joint_quadratic(
    est: np.ndarray, cov: np.ndarray, unseen: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Joint quadratic form over the estimable part of the contrast space.

    ``est`` (G, q) are the minimum-norm contrast estimates, ``cov`` (G, q, q)
    their unscaled covariance and ``unseen`` (G, q, q) the Gram matrix of the
    contrasts' components in the directions a feature's samples do not span:
    a combination ``a`` of the contrasts is estimable iff ``a' unseen a = 0``.
    Returns ``(quad, rank)``; ``rank`` is 0 where nothing is testable.
    """
    w_unseen, basis = np.linalg.eigh(unseen)
    admissible = w_unseen <= tol
    est_rot = np.einsum("gqa,gq->ga", basis, est) * admissible
    cov_rot = np.einsum("gqa,gqr,grb->gab", basis, cov, basis)
    cov_rot *= admissible[:, :, None] & admissible[:, None, :]
    w, vecs = np.linalg.eigh(cov_rot)
    w_max = np.maximum(w.max(axis=1, keepdims=True), 0.0)
    positive = w > np.maximum(1e-10 * w_max, 1e-300)
    proj = np.einsum("gak,ga->gk", vecs, est_rot)
    quad = (proj**2 * np.where(positive, 1.0 / np.where(positive, w, 1.0), 0.0)).sum(axis=1)
    return quad, positive.sum(axis=1)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def fit_contrasts_observed(
    Y: np.ndarray,
    design: np.ndarray,
    contrasts: np.ndarray,
    *,
    contrast_labels: Sequence[str] | None = None,
    block: Sequence | np.ndarray | None = None,
    correlation: float = 0.0,
    joint_test: bool = False,
) -> ObservedContrastFit:
    """Fit ``Y = design @ B + noise`` per feature on its observed samples.

    Parameters
    ----------
    Y : ndarray, shape (n_samples, n_features)
        Observation matrix; ``NaN`` marks a missing value.  Infinite values
        are treated as missing.
    design : ndarray, shape (n_samples, n_coefficients)
        Design matrix, full column rank on the complete sample set.
    contrasts : ndarray, shape (n_coefficients, n_contrasts)
        Each column is one linear combination of coefficients.
    contrast_labels : sequence of str, optional
    block : array-like of length n_samples, optional
        Block label of every sample (patient, donor, animal).  Samples of one
        block are modelled as equally correlated with ``correlation``.
    correlation : float
        Within-block correlation, usually from :func:`consensus_correlation`.
        Ignored without ``block``.
    joint_test : bool
        Also compute the ingredients of the joint F-test of all contrasts
        (:func:`moderated_f_test_observed`).  Costs ``n_contrasts**2`` memory
        per feature while fitting, so it is off unless asked for.

    Returns
    -------
    ObservedContrastFit
    """
    basis = _Basis(design, contrasts, block)
    Y = _as_matrix(Y, basis)
    Ct = basis.Ct
    assert Ct is not None
    n_features = Y.shape[1]
    n_contrasts = Ct.shape[1]

    rho = float(correlation) if basis.block_rows else 0.0
    if rho != 0.0:
        lower = -1.0 / (basis.max_block_size - 1) if basis.max_block_size > 1 else -1.0
        if not lower < rho < 1.0:
            raise ValueError(
                f"correlation={rho} is outside the valid range ({lower:.3f}, 1) for blocks of "
                f"up to {basis.max_block_size} samples"
            )

    labels = (
        tuple(str(x) for x in contrast_labels)
        if contrast_labels is not None
        else tuple(f"contrast_{i}" for i in range(n_contrasts))
    )
    if len(labels) != n_contrasts:
        raise ValueError(f"contrast_labels has {len(labels)} entries; expected {n_contrasts}")

    estimates = np.full((n_features, n_contrasts), np.nan)
    unscaled = np.full((n_features, n_contrasts), np.nan)
    estimable = np.zeros((n_features, n_contrasts), dtype=bool)
    joint_quad = np.full(n_features, np.nan) if joint_test else None
    joint_rank = np.zeros(n_features, dtype=np.int64) if joint_test else None
    sigma_sq = np.full(n_features, np.nan)
    df_residual = np.zeros(n_features)
    n_obs = np.zeros(n_features, dtype=np.int64)
    amean = np.full(n_features, np.nan)

    contrast_norm = np.linalg.norm(Ct, axis=0)
    unseen_tol = _ESTIMABLE_TOL**2 * float((Ct**2).sum())
    for sl in _chunks(n_features, basis.chunk_width(joint_test=joint_test)):
        chunk = Y[:, sl]
        observed = np.isfinite(chunk)
        W = observed.astype(np.float64)
        Y0 = np.where(observed, chunk, 0.0)
        mom = _moments(Y0, W, basis)
        sol = _solve(mom, rho)

        quad = zero_rounding_residuals(_explicit_quad(Y0, W, basis, sol), np.sum(Y0**2, axis=0))
        df = mom.n_obs - sol.rank
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma_sq[sl] = np.where(df > 0, quad / np.where(df > 0, df, 1.0), np.nan)
            amean[sl] = np.where(mom.n_obs > 0, Y0.sum(axis=0) / mom.n_obs, np.nan)
        df_residual[sl] = np.maximum(df, 0.0)
        n_obs[sl] = mom.n_obs.astype(np.int64)

        est = sol.beta @ Ct
        unscaled[sl] = np.einsum("iq,gij,jq->gq", Ct, sol.pinv, Ct) * (
            np.reshape(sol.scale, (-1, 1)) if np.ndim(sol.scale) else sol.scale
        )
        # Component of every contrast in the directions the feature cannot see.
        comp = np.einsum("gik,iq->gkq", sol.eigvecs, Ct) * ~sol.spanned[:, :, None]
        ok = ~(np.abs(comp) > _ESTIMABLE_TOL * contrast_norm).any(axis=1)
        ok &= (mom.n_obs > 0)[:, None]
        estimable[sl] = ok
        estimates[sl] = np.where(ok, est, np.nan)
        if joint_quad is not None and joint_rank is not None:
            cov = np.einsum("iq,gij,jr->gqr", Ct, sol.pinv, Ct) * (
                np.reshape(sol.scale, (-1, 1, 1)) if np.ndim(sol.scale) else sol.scale
            )
            quad_joint, rank_joint = _joint_quadratic(
                est, cov, np.einsum("gkq,gkr->gqr", comp, comp), unseen_tol
            )
            joint_quad[sl] = quad_joint
            joint_rank[sl] = rank_joint

    return ObservedContrastFit(
        estimates=estimates,
        unscaled_var=unscaled,
        estimable=estimable,
        sigma_sq=sigma_sq,
        df_residual=df_residual,
        n_obs=n_obs,
        amean=amean,
        joint_quad=joint_quad,
        joint_rank=joint_rank,
        contrast_labels=labels,
        correlation=rho,
    )


# ---------------------------------------------------------------------------
# Consensus within-block correlation
# ---------------------------------------------------------------------------


def residuals_observed(Y: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Least-squares residuals of every feature on its observed samples.

    ``NaN`` stays ``NaN``.  A feature whose observed samples do not identify
    every coefficient still has unique fitted values (the projection onto
    what the observed rows of the design span), so no feature is skipped.

    The residual matrix keeps what a null data set must have -- the noise of
    every sample and its correlation between features -- without the fitted
    group and covariate effects.  Relabelling its samples gives null draws of
    any statistic that is computed from the whole feature set.
    """
    Y = np.asarray(Y, dtype=np.float64)
    X = np.asarray(design, dtype=np.float64)
    if Y.ndim != 2 or X.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"Y must be (n_samples, n_features) and design (n_samples, p); got {Y.shape}, {X.shape}"
        )
    observed = np.isfinite(Y)
    Y0 = np.where(observed, Y, 0.0)
    out = np.full(Y.shape, np.nan)
    p = X.shape[1]
    width = max(1, _CHUNK_ENTRIES // max(1, X.shape[0] * p * 4))
    for sl in _chunks(Y.shape[1], width):
        W = observed[:, sl].astype(np.float64)
        weighted = W.T[:, :, None] * X[None, :, :]  # (g, n, p)
        gram = weighted.transpose(0, 2, 1) @ X  # (g, p, p)
        rhs = Y0[:, sl].T @ X  # (g, p); missing cells contribute 0
        beta = np.einsum("gij,gj->gi", np.linalg.pinv(gram, rcond=1e-10, hermitian=True), rhs)
        out[:, sl] = np.where(observed[:, sl], Y[:, sl] - X @ beta.T, np.nan)
    return out


def _reml_profile(
    mom: _Moments, rho: float | np.ndarray, blocks_observed: np.ndarray
) -> np.ndarray:
    """Restricted log-likelihood per feature, residual variance profiled out.

    ``-2 l(rho) = (n - p) log(r' V^-1 r) + log|V| + log|X' V^-1 X|`` up to a
    constant, with ``log|V| = (n - B) log(1 - rho) + sum_b log(1 - rho + rho m_b)``
    over the ``B`` blocks that have observations.
    """
    sol = _solve(mom, rho)
    rho_col = np.asarray(rho, dtype=np.float64).reshape(-1, 1)
    df = mom.n_obs - sol.rank
    assert mom.m is not None
    log_block = np.where(mom.m > 0, np.log1p(rho_col * (mom.m - 1.0)), 0.0).sum(axis=1)
    log_one_minus = np.log1p(-rho_col[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        # sol.quad carries 1 / (1 - rho); sol.log_pdet is of (1 - rho) X' V^-1 X.
        minus_two_l = (
            df * np.log(sol.quad)
            + (mom.n_obs - blocks_observed) * log_one_minus
            + log_block
            + sol.log_pdet
            - sol.rank * log_one_minus
        )
    return -0.5 * minus_two_l


def consensus_correlation(
    Y: np.ndarray,
    design: np.ndarray,
    block: Sequence | np.ndarray,
    *,
    trim: float = 0.15,
    max_features: int | None = None,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Consensus within-block correlation across features (limma ``duplicateCorrelation``).

    For every feature the mixed model ``y = X beta + block effect + noise`` is
    fitted on its observed samples by restricted maximum likelihood; the
    feature's intra-block correlation is ``var(block) / (var(block) +
    var(noise))``.  The consensus is the trimmed mean of the per-feature
    values on the ``atanh`` scale (Smyth, Michaud & Scott 2005).

    Parameters
    ----------
    Y, design
        As in :func:`fit_contrasts_observed`.
    block : array-like of length n_samples
        Block label of every sample.
    trim : float
        Fraction trimmed from each tail before averaging.  Default 0.15.
    max_features : int, optional
        Estimate from a random subset of this many informative features
        (faster on very large matrices).  ``None`` uses all of them.
    seed : int
        Seed of the subset draw.

    Returns
    -------
    (consensus, per_feature) : (float, ndarray)
        ``per_feature`` holds each feature's own REML estimate and ``NaN``
        where it is not informative (no residual df, or no block with two
        observed samples) or was not sampled.

    Raises
    ------
    ValueError
        If no feature is informative about the block correlation.
    """
    if not 0.0 <= trim < 0.5:
        raise ValueError(f"trim must be in [0, 0.5); got {trim}")
    basis = _Basis(design, None, block)
    Y = _as_matrix(Y, basis)
    n_features = Y.shape[1]
    if basis.max_block_size < 2:
        raise ValueError("every block has a single sample; there is no correlation to estimate")

    lower = basis.rho_lower_bound()
    grid = np.linspace(lower, _RHO_MAX, _RHO_GRID_SIZE)
    step = float(grid[1] - grid[0])
    per_feature = np.full(n_features, np.nan)

    selected = np.arange(n_features)
    if max_features is not None and max_features < n_features:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(n_features, size=int(max_features), replace=False))

    for sl in _chunks(selected.size, basis.chunk_width()):
        cols = selected[sl]
        chunk = Y[:, cols]
        observed = np.isfinite(chunk)
        W = observed.astype(np.float64)
        Y0 = np.where(observed, chunk, 0.0)
        mom = _moments(Y0, W, basis)
        assert mom.m is not None
        blocks_observed = (mom.m > 0).sum(axis=1)
        rank0 = _solve(mom, 0.0).rank
        informative = (mom.n_obs - rank0 >= 1) & ((mom.m >= 2).any(axis=1))
        if not informative.any():
            continue

        ll = np.stack([_reml_profile(mom, float(r), blocks_observed) for r in grid])
        ll = np.where(np.isfinite(ll), ll, -np.inf)
        rho_hat = grid[np.argmax(ll, axis=0)].copy()
        # Refine the grid optimum with parabolic steps of shrinking width.
        width = step
        for _ in range(4):
            left = np.clip(rho_hat - width, lower, _RHO_MAX)
            right = np.clip(rho_hat + width, lower, _RHO_MAX)
            y_left = _reml_profile(mom, left, blocks_observed)
            y_mid = _reml_profile(mom, rho_hat, blocks_observed)
            y_right = _reml_profile(mom, right, blocks_observed)
            curvature = y_left - 2.0 * y_mid + y_right
            with np.errstate(divide="ignore", invalid="ignore"):
                shift = 0.5 * (y_left - y_right) / curvature
            usable = (
                np.isfinite(shift)
                & (curvature < 0)
                & np.isclose(rho_hat - left, width)
                & np.isclose(right - rho_hat, width)
            )
            proposal = np.where(usable, rho_hat + np.clip(shift, -1.0, 1.0) * width, rho_hat)
            # Boundary optimum: move to the better of the three evaluated points.
            best_edge = np.where(y_left > y_right, left, right)
            edge_better = ~usable & (np.maximum(y_left, y_right) > y_mid)
            rho_hat = np.clip(np.where(edge_better, best_edge, proposal), lower, _RHO_MAX)
            width /= 4.0
        per_feature[cols] = np.where(informative, rho_hat, np.nan)

    values = per_feature[np.isfinite(per_feature)]
    if values.size == 0:
        raise ValueError(
            "no feature is informative about the within-block correlation: every feature "
            "has at most one observed sample per block, or no residual degrees of freedom"
        )
    consensus = float(np.tanh(stats.trim_mean(np.arctanh(np.clip(values, -0.999, 0.999)), trim)))
    logger.info(
        "consensus_correlation: %.4f from %d informative features (trim=%.2f)",
        consensus,
        values.size,
        trim,
    )
    return consensus, per_feature


# ---------------------------------------------------------------------------
# Moderated tests
# ---------------------------------------------------------------------------


def fit_prior_observed(
    fit: ObservedContrastFit, *, trend: bool, method: str = "auto"
) -> EmpiricalBayesPrior:
    """Empirical-Bayes variance prior of a fit with per-feature residual df.

    ``method="auto"`` uses the moment estimator when all informative features
    share one residual df (identical to the complete-data path) and the
    likelihood estimator otherwise; see :func:`alphaphos.stats.moderated.fit_f_dist`.
    """
    informative = np.isfinite(fit.sigma_sq) & (fit.df_residual > 0)
    if method == "auto":
        df_inf = fit.df_residual[informative]
        method = "moments" if df_inf.size == 0 or np.ptp(df_inf) == 0 else "ml"

    covariate = None
    no_covariate = np.zeros(fit.n_features, dtype=bool)
    if trend:
        covariate = fit.amean.copy()
        no_covariate = ~np.isfinite(covariate)
        if no_covariate.all():
            covariate = None
        elif no_covariate.any():
            covariate[no_covariate] = float(np.nanmedian(covariate))

    prior = fit_f_dist(
        fit.sigma_sq, residual_df=fit.df_residual, covariate=covariate, method=method
    )
    if covariate is not None and no_covariate.any() and np.ndim(prior.prior_variance) == 1:
        trended = np.asarray(prior.prior_variance, dtype=np.float64).copy()
        trended[no_covariate] = np.nan
        prior = replace(prior, prior_variance=trended)
    return prior


def _bh(p: np.ndarray) -> np.ndarray:
    fdr = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        fdr[ok] = stats.false_discovery_control(p[ok], method="bh")
    return fdr


def _posterior(
    fit: ObservedContrastFit,
    prior: EmpiricalBayesPrior | None,
    trend: bool,
    prior_method: str,
) -> tuple[EmpiricalBayesPrior, np.ndarray, np.ndarray, np.ndarray]:
    if prior is None:
        prior = fit_prior_observed(fit, trend=trend, method=prior_method)
    s2_post, df_total = moderate_variance(fit.sigma_sq, residual_df=fit.df_residual, prior=prior)
    prior_variance = np.broadcast_to(
        np.asarray(prior.prior_variance, dtype=np.float64), (fit.n_features,)
    ).copy()
    return prior, s2_post, df_total, prior_variance


def moderated_t_test_observed(
    fit: ObservedContrastFit,
    *,
    var_names: Sequence[str] | None = None,
    prior: EmpiricalBayesPrior | None = None,
    trend: bool = False,
    prior_method: str = "auto",
    testable: np.ndarray | None = None,
    min_df_residual: float = 0.0,
) -> dict[str, pd.DataFrame]:
    """Per-contrast moderated t-test on a fit of observed values.

    Parameters
    ----------
    fit : ObservedContrastFit
    var_names : sequence of str, optional
        Feature names; index of the returned DataFrames.
    prior : EmpiricalBayesPrior, optional
        Pre-fit prior.  ``None`` fits it here (:func:`fit_prior_observed`).
    trend, prior_method
        Only used when ``prior`` is None.
    testable : ndarray of bool, shape (n_features, n_contrasts), optional
        Further restriction of what is tested (e.g. a minimum number of
        observations per compared group).  Untested cells are ``NaN``.
    min_df_residual : float
        Features with fewer residual df are not tested.  The default ``0``
        tests, as limma does, also a feature without any residual df, on the
        prior variance alone.

    Returns
    -------
    dict[str, pandas.DataFrame]
        One entry per contrast, with columns ``estimate``, ``se``, ``t_stat``,
        ``p_value``, ``fdr`` (BH over the tested features), ``df_residual``,
        ``df_moderated`` and ``prior_variance``.  ``.attrs`` carries
        ``prior_df``, ``trend``, ``prior_method``, ``correlation`` and
        ``contrast_name``.
    """
    prior, s2_post, df_total, prior_variance = _posterior(fit, prior, trend, prior_method)
    idx = pd.Index(var_names) if var_names is not None else None
    if testable is not None and testable.shape != fit.estimable.shape:
        raise ValueError(
            f"testable shape {testable.shape} must be {fit.estimable.shape} (features x contrasts)"
        )

    results: dict[str, pd.DataFrame] = {}
    for j, name in enumerate(fit.contrast_labels):
        unscaled = fit.unscaled_var[:, j]
        ok = (
            fit.estimable[:, j]
            & np.isfinite(unscaled)
            & (unscaled > 0)
            & np.isfinite(s2_post)
            & (s2_post > 0)
            & ~np.isnan(df_total)
            & (fit.df_residual >= min_df_residual)
        )
        if testable is not None:
            ok &= testable[:, j]
        estimate = np.where(ok, fit.estimates[:, j], np.nan)
        with np.errstate(invalid="ignore"):
            se = np.where(ok, np.sqrt(np.where(ok, s2_post * unscaled, 1.0)), np.nan)
            t = estimate / se
        p = np.full(fit.n_features, np.nan)
        if ok.any():
            if np.isfinite(df_total[ok]).all():
                p[ok] = 2.0 * stats.t.sf(np.abs(t[ok]), df_total[ok])
            else:
                p[ok] = 2.0 * stats.norm.sf(np.abs(t[ok]))

        df = pd.DataFrame(
            {
                "estimate": estimate,
                "se": se,
                "t_stat": t,
                "p_value": p,
                "fdr": _bh(p),
                "df_residual": fit.df_residual,
                # Degrees of freedom of a test that was not run would mislead.
                "df_moderated": np.where(ok, df_total, np.nan),
                "prior_variance": prior_variance,
            },
            index=idx,
        )
        df.attrs["prior_df"] = prior.prior_df
        df.attrs["trend"] = prior.trend
        df.attrs["prior_method"] = prior.method
        df.attrs["correlation"] = fit.correlation
        df.attrs["contrast_name"] = name
        results[name] = df
    return results


def moderated_f_test_observed(
    fit: ObservedContrastFit,
    *,
    var_names: Sequence[str] | None = None,
    prior: EmpiricalBayesPrior | None = None,
    trend: bool = False,
    prior_method: str = "auto",
    partial: bool = False,
    min_df_residual: float = 0.0,
) -> pd.DataFrame:
    """Joint moderated F-test of the fit's contrasts, per feature.

    Parameters
    ----------
    fit : ObservedContrastFit
        Made with ``joint_test=True``.
    var_names, prior, trend, prior_method
        As in :func:`moderated_t_test_observed`.
    partial : bool
        ``False`` (default, as limma): a feature is tested only when every
        contrast is estimable; otherwise its row is ``NaN``.  ``True``: the
        feature is tested on the part of the contrast space that its observed
        samples identify, with the numerator df reduced accordingly
        (``df_between`` is then per feature).  With "each group minus the
        reference" contrasts this is the test of "no difference among the
        groups in which the feature was observed", whichever groups those are.
    min_df_residual : float
        Features with fewer residual df are not tested.

    Returns
    -------
    pandas.DataFrame
        Columns ``F``, ``p_value``, ``fdr``, ``df_between``, ``df_residual``,
        ``df_moderated``, ``prior_variance``.
    """
    if fit.joint_quad is None or fit.joint_rank is None:
        raise ValueError(
            "the fit has no joint-test statistics; make it with "
            "fit_contrasts_observed(..., joint_test=True)"
        )
    prior, s2_post, df_total, prior_variance = _posterior(fit, prior, trend, prior_method)
    n_features, n_contrasts = fit.estimates.shape

    rank = fit.joint_rank.copy()
    if not partial:
        rank = np.where(fit.estimable.all(axis=1), rank, 0)
    ok = (rank > 0) & np.isfinite(s2_post) & (s2_post > 0) & ~np.isnan(df_total)
    ok &= np.isfinite(fit.joint_quad) & (fit.df_residual >= min_df_residual)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(
            ok, fit.joint_quad / (np.where(ok, rank, 1) * np.where(ok, s2_post, 1.0)), np.nan
        )
    p = np.full(n_features, np.nan)
    if ok.any():
        if np.isfinite(df_total[ok]).all():
            p[ok] = stats.f.sf(F[ok], rank[ok], df_total[ok])
        else:
            p[ok] = stats.chi2.sf(F[ok] * rank[ok], rank[ok])

    idx = pd.Index(var_names) if var_names is not None else None
    result = pd.DataFrame(
        {
            "F": F,
            "p_value": p,
            "fdr": _bh(p),
            "df_between": np.where(ok, rank, 0).astype(np.int64),
            "df_residual": fit.df_residual,
            "df_moderated": np.where(ok, df_total, np.nan),
            "prior_variance": prior_variance,
        },
        index=idx,
    )
    result.attrs["method"] = "moderated_anova"
    result.attrs["prior_df"] = prior.prior_df
    result.attrs["trend"] = prior.trend
    result.attrs["prior_method"] = prior.method
    result.attrs["correlation"] = fit.correlation
    result.attrs["n_contrasts"] = n_contrasts
    result.attrs["partial"] = bool(partial)
    return result
