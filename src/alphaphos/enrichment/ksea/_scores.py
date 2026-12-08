"""Kinase scores from site statistics: univariate and multivariate linear models.

Both scores are regressions of a site statistic (one value per site, ``NaN``
for a site that was not tested) on substrate membership (the edge weight, 0
for a site that is not a substrate), over the tested sites:

* **ULM** fits ``statistic ~ 1 + membership_k`` for one kinase at a time; the
  score is the t-value of the slope, on ``n_sites - 2`` degrees of freedom.
* **MLM** fits ``statistic ~ 1 + membership_1 + ... + membership_K`` for all
  kinases at once, so a site shared by two kinases is credited to each only
  for its own part; the score of a kinase is the t-value of its coefficient,
  on ``n_sites - K - 1`` degrees of freedom.

These are the univariate and multivariate linear models of Badia-i-Mompel et
al. 2022 (decoupler), written here from their definition; ULM is the
linear-model form of the KSEA z-score (Wiredja et al. 2017).  Every function
takes a matrix of statistics, one row per contrast (the real one and, for the
calibrated null, the relabelled ones).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse


def membership_matrix(
    net: pd.DataFrame, site_ids: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Sites x kinases matrix of edge weights, for the sites in ``site_ids``.

    Edges to other sites are dropped; a repeated ``(source, target)`` edge
    counts once (the first weight).  Returns the matrix and the kinase names
    (sorted), one per column.
    """
    position = {site: i for i, site in enumerate(site_ids)}
    edges = net.loc[net["target"].isin(position)].drop_duplicates(["source", "target"])
    kinases = np.array(sorted(edges["source"].astype(str).unique()), dtype=object)
    column = {kinase: j for j, kinase in enumerate(kinases)}
    weights = (
        edges["weight"].to_numpy(dtype=float) if "weight" in edges.columns else np.ones(len(edges))
    )
    membership = sparse.csr_matrix(
        (
            weights,
            (
                [position[t] for t in edges["target"]],
                [column[str(s)] for s in edges["source"]],
            ),
        ),
        shape=(len(site_ids), len(kinases)),
    )
    return membership, kinases


def substrate_counts(values: np.ndarray, membership: sparse.spmatrix) -> np.ndarray:
    """Tested substrates (nonzero weight) of every kinase in every row of ``values``."""
    tested = np.isfinite(values).astype(np.float64)
    return np.asarray(((membership != 0).astype(np.float64).T @ tested.T).T)


def ulm_scores(values: np.ndarray, membership: sparse.spmatrix) -> np.ndarray:
    """ULM score of every kinase in every row of ``values`` (rows x kinases).

    The score is the t-value of the slope of ``statistic ~ weight`` over the
    tested sites of a row (weight 0 for non-substrates).  ``NaN`` where the
    slope is undefined (a kinase without tested substrate, or every tested
    site a substrate with one weight).
    """
    tested = np.isfinite(values)
    y = np.where(tested, values, 0.0)
    mask = tested.astype(np.float64)
    n = mask.sum(axis=1, keepdims=True)
    sum_y = y.sum(axis=1, keepdims=True)
    sum_yy = (y * y).sum(axis=1, keepdims=True)
    sum_x = np.asarray((membership.T @ mask.T).T)
    sum_xx = np.asarray((membership.multiply(membership).T @ mask.T).T)
    sum_xy = np.asarray((membership.T @ y.T).T)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sum_xy - sum_x * sum_y / n
        var_x = sum_xx - sum_x**2 / n
        var_y = sum_yy - sum_y**2 / n
        r = cov / np.sqrt(var_x * var_y)
        r = np.clip(r, -1.0, 1.0)
        scores = r * np.sqrt((n - 2.0) / ((1.0 - r) * (1.0 + r)))
    scores[~np.isfinite(scores)] = np.nan
    return scores


def mlm_scores(values: np.ndarray, membership: sparse.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """MLM score of every kinase (column of ``membership``) in every row of ``values``.

    One least-squares fit per row, over the tested sites of that row, with an
    intercept and every kinase as a covariate.  Returns ``(scores, df)``:
    scores (rows x kinases) and the residual degrees of freedom per row.  A
    row whose design is rank-deficient (a kinase's substrates are a
    combination of others' among the tested sites) or has no residual degree
    of freedom gets ``NaN``.
    """
    n_rows = values.shape[0]
    n_kinases = membership.shape[1]
    scores = np.full((n_rows, n_kinases), np.nan)
    df = np.full(n_rows, np.nan)
    dense = membership.toarray()
    for i in range(n_rows):
        tested = np.isfinite(values[i])
        y = values[i, tested]
        X = np.hstack([np.ones((y.size, 1)), dense[tested]])
        n, p = X.shape
        if n <= p or design_rank(X) < p:
            continue
        q, r = np.linalg.qr(X)
        beta = np.linalg.solve(r, q.T @ y)
        resid = y - X @ beta
        sigma_sq = float(resid @ resid) / (n - p)
        r_inv = np.linalg.solve(r, np.eye(p))
        se = np.sqrt(sigma_sq * np.sum(r_inv**2, axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            scores[i] = (beta / se)[1:]
        df[i] = n - p
    scores[~np.isfinite(scores)] = np.nan
    return scores, df


def design_rank(X: np.ndarray) -> int:
    """Numerical rank of a design, on unit-norm columns (weights of any scale)."""
    norm = np.linalg.norm(X, axis=0)
    return int(np.linalg.matrix_rank(X / np.where(norm > 0, norm, 1.0)))


def identical_columns(membership: sparse.spmatrix, rows: np.ndarray) -> list[list[int]]:
    """Groups of kinases (column indices) whose weights agree on ``rows``.

    Every group lists its columns in order; kinases that are alone form a group
    of one.  Columns without any nonzero weight on ``rows`` are left out.
    """
    sub = sparse.csc_matrix(membership[rows])
    sub.sort_indices()
    groups: dict[tuple, list[int]] = {}
    for j in range(sub.shape[1]):
        start, stop = sub.indptr[j], sub.indptr[j + 1]
        nonzero = sub.data[start:stop] != 0
        if not nonzero.any():
            continue
        key = (
            tuple(sub.indices[start:stop][nonzero].tolist()),
            tuple(sub.data[start:stop][nonzero].tolist()),
        )
        groups.setdefault(key, []).append(j)
    return list(groups.values())


def collapse_variants(values: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """Per site id, the statistic of largest magnitude among its key variants.

    ``values`` is (n_rows, n_keys) with ``NaN`` for untested keys; ``group``
    maps every key to its site id (``-1``: no usable id).  Multiplicity
    variants of one site (``...|M1``, ``...|M2``) are one site to the
    network; the strongest of them is kept, with its sign (a positive and a
    negative value of equal magnitude: the positive one).
    """
    out = np.full((values.shape[0], n_groups), np.nan)
    keep = group >= 0
    if not keep.any():
        return out
    order = np.argsort(group[keep], kind="stable")
    sorted_group = group[keep][order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    present = sorted_group[starts]
    block = values[:, keep][:, order]
    positive = np.where(block > 0, block, -np.inf)
    negative = np.where(block < 0, -block, -np.inf)
    zero = np.where(block == 0, 0.0, -np.inf)
    pos = np.maximum.reduceat(positive, starts, axis=1)
    neg = np.maximum.reduceat(negative, starts, axis=1)
    has_zero = np.maximum.reduceat(zero, starts, axis=1) == 0.0
    best = np.where(pos >= neg, pos, -neg)
    best = np.where(np.isfinite(best), best, np.where(has_zero, 0.0, np.nan))
    out[:, present] = best
    return out


@dataclass
class KinaseScores:
    """Scores of the kinases with enough tested substrates in the first row.

    ``scores`` / ``n_substrates`` are (n_rows, n_kinases) over ``kinases``;
    ``df`` (n_rows,) holds the residual degrees of freedom of every row's
    regression; ``identical`` lists the groups of kinases that MLM fitted as
    one (names, sorted; groups of two or more only).
    """

    kinases: np.ndarray
    scores: np.ndarray
    n_substrates: np.ndarray
    df: np.ndarray
    identical: list[list[str]] = field(default_factory=list)


COLLINEAR_MESSAGE = (
    "kinase_activity(method='mlm'): the substrate sets of the {n} kinases are linearly "
    "dependent (rank {rank} of {p}): at least one kinase's substrates are a combination of "
    "other kinases' substrates, so a joint regression cannot tell them apart. Options: switch "
    "to method='ulm' (recommended), raise min_substrates, or use a smaller / "
    "higher-confidence network (e.g. load_ptm_ks_network(min_curation_confidence='high') or "
    "fetch_omnipath_ks_network(min_n_sources=3))."
)


def score_kinases(
    values: np.ndarray,
    membership: sparse.spmatrix,
    kinases: np.ndarray,
    *,
    method: str,
    min_substrates: int,
) -> KinaseScores:
    """ULM or MLM scores of every row of ``values`` (sites in columns).

    The first row is the real contrast: it decides which kinases are scored
    (``min_substrates`` tested substrates) and, for MLM, which kinases are
    fitted as one because their weights agree on its tested sites.  Further
    rows (relabelled contrasts) are scored with the same kinases.

    Raises ``ValueError`` when no kinase has enough tested substrates and
    ``RuntimeError`` when MLM cannot separate the kinases in the first row.
    """
    membership = sparse.csr_matrix(membership)
    n_substrates = substrate_counts(values, membership)
    keep = n_substrates[0] >= min_substrates
    if not keep.any():
        most = int(n_substrates[0].max()) if n_substrates.size else 0
        raise ValueError(f"No kinase has {min_substrates} tested substrates (most: {most}).")
    kept = membership[:, np.flatnonzero(keep)]
    names = np.asarray(kinases)[keep]
    tested = np.isfinite(values)
    if method == "ulm":
        scores = ulm_scores(values, kept)
        df = tested.sum(axis=1) - 2.0
        return KinaseScores(names, scores, n_substrates[:, keep], df)

    groups = identical_columns(kept, np.flatnonzero(tested[0]))
    representatives = [g[0] for g in groups]
    design = np.hstack(
        [np.ones((int(tested[0].sum()), 1)), kept[tested[0]][:, representatives].toarray()]
    )
    rank = design_rank(design)
    if rank < design.shape[1]:
        raise RuntimeError(
            COLLINEAR_MESSAGE.format(n=len(representatives), rank=rank, p=design.shape[1])
        )
    rep_scores, df = mlm_scores(values, kept[:, representatives])
    scores = np.full((values.shape[0], len(names)), np.nan)
    for g, members in enumerate(groups):
        scores[:, members] = rep_scores[:, [g]]
    identical = [sorted(str(names[j]) for j in g) for g in groups if len(g) > 1]
    return KinaseScores(names, scores, n_substrates[:, keep], df, sorted(identical))
