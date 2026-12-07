"""Tests for the missing-value-aware statistics.

* :mod:`alphaphos.stats.linear_model_observed` against R limma 3.66.0.  The
  reference values live in ``tests/data/limma_observed`` and are regenerated
  with ``docs/benchmark/limma_observed_reference.py``; the tests need no R.
* The same numerics against plain per-feature numpy algebra and against the
  complete-data stack (:mod:`alphaphos.stats.linear_model`).
* The empirical-Bayes prior with unequal residual df.
* The ``diff_exp_*`` entry points on matrices with ``NaN``.
* Simulation-based calibration: p-values under a true null are uniform.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import alphaphos.stats.linear_model_observed as lmo
from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.stats import (
    anova_hits,
    diff_exp_anova,
    diff_exp_limma,
    diff_exp_limma_contrasts,
)
from alphaphos.stats.linear_model import (
    contrasts_fit,
    fit_prior,
    lm_fit,
    moderated_f_test,
    moderated_t_test,
)
from alphaphos.stats.linear_model_observed import (
    consensus_correlation,
    fit_contrasts_observed,
    fit_prior_observed,
    moderated_f_test_observed,
    moderated_t_test_observed,
)
from alphaphos.stats.moderated import EmpiricalBayesPrior, fit_f_dist, moderate_variance

DATA = Path(__file__).resolve().parents[1] / "data" / "limma_observed"
CONTRASTS = ["B_vs_A", "C_vs_A", "C_vs_B"]
# Columns: B - A, C - A, C - B on the cell-means coefficients (A, B, C).
CONTRAST_MATRIX = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]]).T


def _matrix(name: str) -> np.ndarray:
    """Fixture matrix as samples x features."""
    return pd.read_csv(DATA / f"y_{name}.csv", index_col=0).to_numpy(dtype=float).T


def _assert_matches(mine, ref, *, rtol: float = 1e-8, what: str = "") -> None:
    """Same finite pattern, and equal where finite."""
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)
    assert mine.shape == ref.shape, what
    assert np.array_equal(np.isfinite(mine), np.isfinite(ref)), f"{what}: finite pattern differs"
    ok = np.isfinite(ref)
    assert ok.any(), f"{what}: nothing to compare"
    np.testing.assert_allclose(mine[ok], ref[ok], rtol=rtol, atol=0.0, err_msg=what)


def _assert_matches_where_ref_finite(mine, ref, *, rtol: float = 1e-8, what: str = "") -> None:
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)
    ok = np.isfinite(ref)
    assert ok.any(), f"{what}: nothing to compare"
    np.testing.assert_allclose(mine[ok], ref[ok], rtol=rtol, atol=0.0, err_msg=what)


@pytest.fixture(scope="module")
def scalars() -> dict[str, float]:
    values = pd.read_csv(DATA / "ref_scalars.csv", index_col="name", dtype=str)["value"]
    return {name: float(v) for name, v in values.items() if name != "limma_version"}


@pytest.fixture(scope="module")
def groups():
    """Three groups of five samples, two batches, ~35 % missing; limma reference."""
    Y = _matrix("groups")
    meta = pd.read_csv(DATA / "meta_groups.csv", dtype=str)
    ref = pd.read_csv(DATA / "ref_groups.csv")
    codes = pd.Categorical(meta["group"], categories=["A", "B", "C"]).codes
    return Y, meta, ref, np.eye(3)[codes]


@pytest.fixture(scope="module")
def groups_fit(groups):
    Y, _, _, X = groups
    return fit_contrasts_observed(Y, X, CONTRAST_MATRIX, contrast_labels=CONTRASTS)


@pytest.fixture(scope="module")
def blocks():
    """Ten patients (five per disease level) x three regions, 30 % missing."""
    Y = _matrix("blocks")
    meta = pd.read_csv(DATA / "meta_blocks.csv", dtype=str)
    ref = pd.read_csv(DATA / "ref_blocks.csv")
    regions = sorted(meta["region"].unique())
    X = np.column_stack(
        [np.ones(len(meta)), (meta["disease"] == "dis").to_numpy(dtype=float)]
        + [(meta["region"] == r).to_numpy(dtype=float) for r in regions[1:]]
    )
    C = np.zeros((X.shape[1], 1))
    C[1, 0] = 1.0  # disease effect
    return Y, meta, ref, X, C


# ---------------------------------------------------------------------------
# Against R limma: cell-means design with missing values
# ---------------------------------------------------------------------------


class TestGroupsAgainstLimma:
    def test_fixture_has_the_hard_cases(self, groups, groups_fit):
        Y, _, _, _ = groups
        assert 0.25 < np.isnan(Y).mean() < 0.6
        assert (groups_fit.n_obs == 0).sum() >= 2  # nothing observed
        assert (groups_fit.n_obs == 1).sum() >= 1  # a single observation
        assert (groups_fit.df_residual == 0).sum() >= 5
        assert len(np.unique(groups_fit.df_residual)) > 5  # unequal residual df
        assert (~groups_fit.estimable).any() and groups_fit.estimable.any()

    def test_fit_matches_lmfit(self, groups, groups_fit):
        _, _, ref, _ = groups
        fit = groups_fit
        _assert_matches(fit.estimates, ref[[f"coef_{c}" for c in CONTRASTS]], what="coef")
        unscaled_sd = np.where(fit.estimable, np.sqrt(fit.unscaled_var), np.nan)
        _assert_matches(unscaled_sd, ref[[f"su_{c}" for c in CONTRASTS]], what="stdev.unscaled")
        _assert_matches(np.sqrt(fit.sigma_sq), ref["sigma"], what="sigma")
        _assert_matches(fit.df_residual, ref["df_residual"], what="df.residual")
        _assert_matches(fit.amean, ref["amean"], what="Amean")

    @pytest.mark.parametrize("tag, trend", [("const", False), ("trend", True)])
    def test_moderated_t_matches_ebayes(self, groups, groups_fit, scalars, tag, trend):
        """Moment estimator with per-feature df == limma's eBayes(legacy=TRUE)."""
        _, _, ref, _ = groups
        prior = fit_prior_observed(groups_fit, trend=trend, method="moments")
        if np.isfinite(scalars[f"{tag}_df_prior"]):
            assert prior.prior_df == pytest.approx(scalars[f"{tag}_df_prior"], rel=1e-7)
        else:
            assert np.isinf(prior.prior_df)
        tables = moderated_t_test_observed(groups_fit, prior=prior)
        t = np.stack([tables[c]["t_stat"].to_numpy() for c in CONTRASTS], axis=1)
        p = np.stack([tables[c]["p_value"].to_numpy() for c in CONTRASTS], axis=1)
        _assert_matches(t, ref[[f"{tag}_t_{c}" for c in CONTRASTS]], what="t")
        _assert_matches(p, ref[[f"{tag}_p_{c}" for c in CONTRASTS]], rtol=1e-7, what="p")
        first = tables[CONTRASTS[0]]
        _assert_matches_where_ref_finite(
            first["prior_variance"], ref[f"{tag}_s2_prior"], what="s2.prior"
        )
        # limma reports df.total per feature; here it is NaN where the contrast was not tested.
        tested = first["p_value"].notna().to_numpy()
        assert first["df_moderated"].isna().to_numpy().tolist() == (~tested).tolist()
        _assert_matches_where_ref_finite(
            first["df_moderated"][tested], ref[f"{tag}_df_total"][tested], what="df.total"
        )
        # s2.post, recovered from the standard error of an estimable contrast.
        s2_post = (first["se"] ** 2 / groups_fit.unscaled_var[:, 0]).to_numpy()
        ok = np.isfinite(s2_post)
        np.testing.assert_allclose(s2_post[ok], ref[f"{tag}_s2_post"].to_numpy()[ok], rtol=1e-8)

    def test_likelihood_prior_close_to_limma_unequal_df_estimator(
        self, groups, groups_fit, scalars
    ):
        """Two independent estimators of the same model (limma >= 3.61.8 default)."""
        _, _, ref, _ = groups
        prior = fit_prior_observed(groups_fit, trend=False, method="ml")
        assert prior.method == "ml"
        assert prior.prior_df == pytest.approx(scalars["newconst_df_prior"], rel=0.05)
        s2_prior = ref["newconst_s2_prior"].dropna().iloc[0]
        assert float(prior.prior_variance) == pytest.approx(s2_prior, rel=0.08)
        tables = moderated_t_test_observed(groups_fit, prior=prior)
        t = np.stack([tables[c]["t_stat"].to_numpy() for c in CONTRASTS], axis=1)
        t_ref = ref[[f"newconst_t_{c}" for c in CONTRASTS]].to_numpy()
        assert np.array_equal(np.isfinite(t), np.isfinite(t_ref))
        ok = np.isfinite(t_ref)
        np.testing.assert_allclose(t[ok], t_ref[ok], rtol=0.04)

    def test_auto_prior_method(self, groups_fit):
        assert fit_prior_observed(groups_fit, trend=False).method == "ml"

    def test_f_statistic(self, groups, groups_fit):
        """limma's F reuses one correlation matrix for all features; ours is exact."""
        Y, _, ref, X = groups
        C2 = CONTRAST_MATRIX[:, :2]
        fit = fit_contrasts_observed(Y, X, C2, contrast_labels=CONTRASTS[:2], joint_test=True)
        prior = fit_prior_observed(fit, trend=False, method="moments")
        ours = moderated_f_test_observed(fit, prior=prior)
        f_limma = ref["F_limma"].to_numpy()
        assert np.array_equal(np.isfinite(ours["F"]), np.isfinite(f_limma))

        # (1) limma's own formula applied to our t-statistics reproduces limma.
        t = moderated_t_test_observed(fit, prior=prior)
        tmat = np.stack([t[c]["t_stat"].to_numpy() for c in CONTRASTS[:2]], axis=1)
        cov = C2.T @ np.linalg.inv(X.T @ X) @ C2
        sd = np.sqrt(np.diag(cov))
        w, v = np.linalg.eigh(cov / np.outer(sd, sd))
        f_formula = ((tmat @ (v / np.sqrt(w) / np.sqrt(len(w)))) ** 2).sum(axis=1)
        _assert_matches(f_formula, f_limma, what="limma F formula")
        _assert_matches(stats.f.sf(f_formula, 2, ours["df_moderated"]), ref["F_p_limma"], rtol=1e-7)

        # (2) where the observed group sizes are equal, that formula is exact.
        counts = np.stack([np.isfinite(Y[X[:, k] == 1]).sum(axis=0) for k in range(3)], axis=1)
        balanced = (counts.min(axis=1) == counts.max(axis=1)) & np.isfinite(f_limma)
        assert balanced.sum() >= 5
        np.testing.assert_allclose(ours["F"].to_numpy()[balanced], f_limma[balanced], rtol=1e-8)

        # (3) elsewhere ours equals the per-feature F computed from scratch.
        s2_post, _ = moderate_variance(fit.sigma_sq, residual_df=fit.df_residual, prior=prior)
        for i in np.flatnonzero(np.isfinite(ours["F"].to_numpy())):
            ok = np.isfinite(Y[:, i])
            beta, *_ = np.linalg.lstsq(X[ok], Y[ok, i], rcond=None)
            est = C2.T @ beta
            direct = est @ np.linalg.solve(C2.T @ np.linalg.pinv(X[ok].T @ X[ok]) @ C2, est)
            assert ours["F"].iloc[i] == pytest.approx(direct / (2 * s2_post[i]), rel=1e-8)
        assert (ours["df_between"][np.isfinite(ours["F"])] == 2).all()
        # ... and limma's shortcut is visibly off for unequal group sizes.
        unbalanced = np.isfinite(f_limma) & ~balanced
        assert np.median(np.abs(f_limma[unbalanced] / ours["F"].to_numpy()[unbalanced] - 1)) > 0.01

    def test_partial_f_tests_the_observed_groups(self, groups):
        Y, _, _, X = groups
        C2 = CONTRAST_MATRIX[:, :2]
        fit = fit_contrasts_observed(Y, X, C2, contrast_labels=CONTRASTS[:2], joint_test=True)
        prior = fit_prior_observed(fit, trend=False, method="moments")
        full = moderated_f_test_observed(fit, prior=prior)
        partial = moderated_f_test_observed(fit, prior=prior, partial=True)
        t = moderated_t_test_observed(fit, prior=prior)["B_vs_A"]["t_stat"].to_numpy()

        tested_full = np.isfinite(full["F"].to_numpy())
        np.testing.assert_array_equal(partial["F"][tested_full], full["F"][tested_full])
        # Group C missing: the feature is tested on B - A alone, and F = t^2.
        c_missing = ~np.isfinite(Y[X[:, 2] == 1]).any(axis=0) & np.isfinite(t)
        assert c_missing.sum() >= 3
        np.testing.assert_allclose(partial["F"][c_missing], t[c_missing] ** 2, rtol=1e-10)
        assert (partial["df_between"][c_missing] == 1).all()
        assert not np.isfinite(full["F"][c_missing]).any()
        assert np.isfinite(partial["F"]).sum() > tested_full.sum()
        assert partial.attrs["partial"] is True

    def test_f_test_needs_joint_statistics(self, groups_fit):
        with pytest.raises(ValueError, match="joint_test=True"):
            moderated_f_test_observed(groups_fit)


class TestCovariateDesignAgainstLimma:
    """Group + batch: the contrasts are not orthogonal to the batch column."""

    @pytest.fixture(scope="class")
    def fit(self, groups):
        Y, meta, _, X = groups
        Xb = np.column_stack([X, (meta["batch"] == "2").to_numpy(dtype=float)])
        Cb = np.array([[-1.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0]]).T
        return Xb, Cb, fit_contrasts_observed(Y, Xb, Cb)

    def test_exact_standard_errors(self, groups, fit):
        """Equal to the treatment-coded limma fit, where each contrast is a coefficient."""
        _, _, ref, _ = groups
        _, _, f = fit
        coef = ref[["b_coef_B_vs_A", "b_coef_C_vs_A"]].to_numpy()
        su = ref[["b_su_B_vs_A", "b_su_C_vs_A"]].to_numpy()
        assert f.estimable.sum() > 100
        np.testing.assert_allclose(f.estimates[f.estimable], coef[f.estimable], rtol=1e-8)
        np.testing.assert_allclose(np.sqrt(f.unscaled_var[f.estimable]), su[f.estimable], rtol=1e-8)
        _assert_matches(np.sqrt(f.sigma_sq), ref["b_sigma"], what="sigma")
        _assert_matches(f.df_residual, ref["b_df_residual"], what="df.residual")
        # contrasts.fit, the usual limma route to these contrasts, is approximate here.
        approx = ref[["b_su_contrastsfit_B_vs_A", "b_su_contrastsfit_C_vs_A"]].to_numpy()
        both = f.estimable & np.isfinite(approx)
        assert np.mean(np.abs(approx[both] / su[both] - 1.0) > 0.05) > 0.1

    def test_refuses_what_the_samples_do_not_identify(self, groups, fit):
        """limma prints a coefficient for these cells; none of them is identified."""
        Y, _, ref, _ = groups
        Xb, Cb, f = fit
        coef = ref[["b_coef_B_vs_A", "b_coef_C_vs_A"]].to_numpy()
        assert not (f.estimable & ~np.isfinite(coef)).any()
        only_limma = np.argwhere(~f.estimable & np.isfinite(coef))
        assert len(only_limma) >= 3
        for i, j in only_limma:
            ok = np.isfinite(Y[:, i])
            with_contrast = np.vstack([Xb[ok], Cb[:, j]])
            assert np.linalg.matrix_rank(with_contrast) > np.linalg.matrix_rank(Xb[ok])
        assert np.isnan(f.estimates[~f.estimable]).all()
        # and every cell called estimable lies in the row space of its samples.
        for i, j in np.argwhere(f.estimable)[::7]:
            ok = np.isfinite(Y[:, i])
            with_contrast = np.vstack([Xb[ok], Cb[:, j]])
            assert np.linalg.matrix_rank(with_contrast) == np.linalg.matrix_rank(Xb[ok])


class TestBlocksAgainstLimma:
    def test_gls_at_fixed_correlation(self, blocks):
        Y, meta, ref, X, C = blocks
        fit = fit_contrasts_observed(Y, X, C, block=meta["patient"].to_numpy(), correlation=0.5)
        assert fit.correlation == 0.5
        _assert_matches(fit.estimates[:, 0], ref["c5_coef"], what="coef")
        _assert_matches(np.sqrt(fit.unscaled_var[:, 0]), ref["c5_su"], what="stdev.unscaled")
        _assert_matches(np.sqrt(fit.sigma_sq), ref["c5_sigma"], what="sigma")
        _assert_matches(fit.df_residual, ref["c5_df_residual"], what="df.residual")

    def test_consensus_correlation(self, blocks, scalars):
        Y, meta, ref, X, _ = blocks
        consensus, per_feature = consensus_correlation(Y, X, meta["patient"].to_numpy())
        assert consensus == pytest.approx(scalars["consensus_correlation"], abs=2e-3)
        rho_ref = ref["rho"].to_numpy()
        assert np.array_equal(np.isfinite(per_feature), np.isfinite(rho_ref))
        gap = np.abs(per_feature - rho_ref)
        # Interior optima agree closely; the two differ in how far a negative
        # correlation may go, which the trimmed mean absorbs.
        assert np.nanmedian(gap) < 1e-4
        assert np.nanquantile(gap, 0.9) < 1e-3

    def test_moderated_t_at_the_consensus(self, blocks, scalars):
        Y, meta, ref, X, C = blocks
        fit = fit_contrasts_observed(
            Y,
            X,
            C,
            block=meta["patient"].to_numpy(),
            correlation=scalars["consensus_correlation"],
        )
        _assert_matches(fit.estimates[:, 0], ref["c_coef"], what="coef")
        _assert_matches(np.sqrt(fit.unscaled_var[:, 0]), ref["c_su"], what="stdev.unscaled")
        prior = fit_prior_observed(fit, trend=False, method="moments")
        assert prior.prior_df == pytest.approx(scalars["c_df_prior"], rel=1e-7)
        table = moderated_t_test_observed(fit, prior=prior)["contrast_0"]
        _assert_matches(table["t_stat"], ref["c_t"], what="t")
        _assert_matches(table["p_value"], ref["c_p"], rtol=1e-7, what="p")
        assert table.attrs["correlation"] == pytest.approx(scalars["consensus_correlation"])


# ---------------------------------------------------------------------------
# Against the complete-data stack and against explicit algebra
# ---------------------------------------------------------------------------


def _complete_data(seed: int = 3, n_features: int = 300):
    rng = np.random.default_rng(seed)
    group = np.repeat([0, 1, 2], 4)
    X = np.column_stack([np.eye(3)[group], rng.normal(size=group.size)])
    Y = rng.normal(20.0, 1.0, size=n_features) + rng.normal(size=(group.size, n_features)) * (
        rng.uniform(0.2, 0.8, size=n_features)
    )
    Y[group == 1, :30] += 1.0
    C = np.array([[-1.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0]]).T
    return Y, X, C


class TestCompleteDataEquivalence:
    @pytest.mark.parametrize("trend", [False, True])
    def test_t_and_f_equal_the_complete_data_stack(self, trend):
        Y, X, C = _complete_data()
        labels = ["b_vs_a", "c_vs_a"]
        legacy_fit = lm_fit(Y, X)
        legacy_prior = fit_prior(legacy_fit, trend=trend)
        legacy_t = moderated_t_test(
            contrasts_fit(legacy_fit, C, contrast_labels=labels), prior=legacy_prior
        )
        legacy_f = moderated_f_test(legacy_fit, contrasts=C, prior=legacy_prior)

        fit = fit_contrasts_observed(Y, X, C, contrast_labels=labels, joint_test=True)
        prior = fit_prior_observed(fit, trend=trend)
        assert prior.method == "moments"  # equal df: the moment estimator, as before
        assert prior.prior_df == pytest.approx(legacy_prior.prior_df, rel=1e-9)
        ours_t = moderated_t_test_observed(fit, prior=prior)
        ours_f = moderated_f_test_observed(fit, prior=prior)
        assert fit.estimable.all()
        assert (fit.df_residual == Y.shape[0] - X.shape[1]).all()
        for name in labels:
            for ours_col, legacy_col in (
                ("estimate", "estimate"),
                ("se", "se"),
                ("t_stat", "t_stat"),
                ("p_value", "p_value"),
                ("fdr", "fdr"),
                ("df_moderated", "df_moderated"),
                ("prior_variance", "prior_variance"),
            ):
                np.testing.assert_allclose(
                    ours_t[name][ours_col], legacy_t[name][legacy_col], rtol=1e-9, err_msg=ours_col
                )
        np.testing.assert_allclose(ours_f["F"], legacy_f["F"], rtol=1e-9)
        np.testing.assert_allclose(ours_f["p_value"], legacy_f["p_value"], rtol=1e-8)
        assert (ours_f["df_between"] == 2).all()

    def test_redundant_contrasts_use_the_rank(self):
        Y, X, _ = _complete_data(n_features=50)
        C3 = np.array(
            [[-1.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0], [0.0, -1.0, 1.0, 0.0]]
        ).T  # rank 2
        fit3 = fit_contrasts_observed(Y, X, C3, joint_test=True)
        fit2 = fit_contrasts_observed(Y, X, C3[:, :2], joint_test=True)
        prior = fit_prior_observed(fit2, trend=False)
        f3 = moderated_f_test_observed(fit3, prior=prior)
        f2 = moderated_f_test_observed(fit2, prior=prior)
        assert (f3["df_between"] == 2).all()
        np.testing.assert_allclose(f3["F"], f2["F"], rtol=1e-8)


class TestExplicitAlgebra:
    def test_random_missingness_with_covariate(self):
        Y, X, C = _complete_data(seed=8, n_features=120)
        rng = np.random.default_rng(1)
        Y = Y.copy()
        Y[rng.random(Y.shape) < 0.35] = np.nan
        fit = fit_contrasts_observed(Y, X, C)
        for i in range(Y.shape[1]):
            ok = np.isfinite(Y[:, i])
            Xo = Xo_full = X[ok]
            rank = np.linalg.matrix_rank(Xo) if ok.any() else 0
            assert fit.n_obs[i] == ok.sum()
            assert fit.df_residual[i] == ok.sum() - rank
            if not ok.any():
                continue
            beta, *_ = np.linalg.lstsq(Xo, Y[ok, i], rcond=None)
            resid = Y[ok, i] - Xo @ beta
            if ok.sum() > rank:
                assert fit.sigma_sq[i] == pytest.approx(resid @ resid / (ok.sum() - rank), rel=1e-8)
            else:
                assert np.isnan(fit.sigma_sq[i])
            pinv = np.linalg.pinv(Xo_full.T @ Xo_full)
            for j in range(C.shape[1]):
                identified = np.linalg.matrix_rank(np.vstack([Xo, C[:, j]])) == rank
                assert fit.estimable[i, j] == identified
                if identified:
                    assert fit.estimates[i, j] == pytest.approx(C[:, j] @ beta, rel=1e-8, abs=1e-10)
                    assert fit.unscaled_var[i, j] == pytest.approx(
                        C[:, j] @ pinv @ C[:, j], rel=1e-8
                    )
                else:
                    assert np.isnan(fit.estimates[i, j])

    @pytest.mark.parametrize("rho", [0.3, 0.7, -0.2])
    def test_block_gls_equals_explicit_covariance(self, blocks, rho):
        Y, meta, _, X, C = blocks
        block = meta["patient"].to_numpy()
        fit = fit_contrasts_observed(Y, X, C, block=block, correlation=rho)
        same = (block[:, None] == block[None, :]).astype(float)
        V = (1 - rho) * np.eye(len(block)) + rho * same
        for i in range(0, Y.shape[1], 5):
            ok = np.isfinite(Y[:, i])
            Vi = np.linalg.inv(V[np.ix_(ok, ok)])
            Xo, y = X[ok], Y[ok, i]
            info = Xo.T @ Vi @ Xo
            beta = np.linalg.solve(info, Xo.T @ Vi @ y)
            resid = y - Xo @ beta
            df = ok.sum() - X.shape[1]
            assert fit.estimates[i, 0] == pytest.approx(C[:, 0] @ beta, rel=1e-8)
            assert fit.unscaled_var[i, 0] == pytest.approx(
                C[:, 0] @ np.linalg.inv(info) @ C[:, 0], rel=1e-8
            )
            assert fit.sigma_sq[i] == pytest.approx(resid @ Vi @ resid / df, rel=1e-8)

    def test_degenerate_features(self):
        rng = np.random.default_rng(0)
        X = np.eye(2)[np.repeat([0, 1], 4)]
        C = np.array([[-1.0], [1.0]])
        Y = rng.normal(20, 1, size=(8, 5))
        Y[:, 0] = np.nan  # nothing observed
        Y[1:, 1] = np.nan  # one observation
        Y[4:, 2] = np.nan  # second group missing
        Y[[1, 2, 3, 5, 6, 7], 3] = np.nan  # one observation per group: no residual df
        Y[0, 4] = np.inf  # infinite values count as missing
        fit = fit_contrasts_observed(Y, X, C)
        assert fit.n_obs.tolist() == [0, 1, 4, 2, 7]
        assert fit.df_residual.tolist() == [0, 0, 3, 0, 5]
        assert fit.estimable[:, 0].tolist() == [False, False, False, True, True]
        assert np.isnan(fit.amean[0]) and fit.amean[1] == pytest.approx(Y[0, 1])
        assert np.isnan(fit.sigma_sq[[0, 1, 3]]).all()
        assert fit.estimates[3, 0] == pytest.approx(Y[4, 3] - Y[0, 3])
        assert fit.estimates[4, 0] == pytest.approx(Y[4:, 4].mean() - Y[1:4, 4].mean())

        prior = EmpiricalBayesPrior(prior_variance=0.5, prior_df=4.0, n_features_used=3)
        default = moderated_t_test_observed(fit, prior=prior)["contrast_0"]
        # As limma: a feature without residual df is tested on the prior variance.
        assert np.isfinite(default["t_stat"]).tolist() == [False, False, False, True, True]
        assert default["df_moderated"].iloc[3] == 4.0
        assert default["se"].iloc[3] == pytest.approx(np.sqrt(0.5 * 2.0))
        strict = moderated_t_test_observed(fit, prior=prior, min_df_residual=1)["contrast_0"]
        assert np.isfinite(strict["t_stat"]).tolist() == [False, False, False, False, True]
        # BH runs over the tested features only.
        assert np.isfinite(strict["fdr"]).sum() == 1
        assert strict["fdr"].iloc[4] == pytest.approx(strict["p_value"].iloc[4])

    def test_testable_mask(self, groups_fit):
        prior = fit_prior_observed(groups_fit, trend=False)
        mask = np.zeros_like(groups_fit.estimable)
        mask[:, 1] = True
        tables = moderated_t_test_observed(groups_fit, prior=prior, testable=mask)
        assert not np.isfinite(tables["B_vs_A"]["t_stat"]).any()
        assert np.isfinite(tables["C_vs_A"]["t_stat"]).any()
        with pytest.raises(ValueError, match="testable shape"):
            moderated_t_test_observed(groups_fit, prior=prior, testable=mask[:, :2])

    def test_chunking_does_not_change_the_result(self, groups, monkeypatch):
        Y, _, _, X = groups
        whole = fit_contrasts_observed(Y, X, CONTRAST_MATRIX, joint_test=True)
        monkeypatch.setattr(lmo, "_CHUNK_ENTRIES", 64)  # 64 features per chunk
        chunked = fit_contrasts_observed(Y, X, CONTRAST_MATRIX, joint_test=True)
        for name in ("estimates", "unscaled_var", "sigma_sq", "df_residual", "joint_quad"):
            np.testing.assert_array_equal(getattr(whole, name), getattr(chunked, name))

    def test_argument_validation(self):
        Y = np.zeros((6, 3))
        X = np.eye(2)[np.repeat([0, 1], 3)]
        C = np.array([[-1.0], [1.0]])
        with pytest.raises(ValueError, match="rank-deficient"):
            fit_contrasts_observed(Y, np.column_stack([X, X[:, 0]]), np.ones((3, 1)))
        with pytest.raises(ValueError, match="no residual degrees of freedom"):
            fit_contrasts_observed(Y[:2], X[[0, 3]], C)
        with pytest.raises(ValueError, match="rows"):
            fit_contrasts_observed(Y[:5], X, C)
        with pytest.raises(ValueError, match="contrasts must have shape"):
            fit_contrasts_observed(Y, X, np.ones((3, 1)))
        with pytest.raises(ValueError, match="contrast_labels"):
            fit_contrasts_observed(Y, X, C, contrast_labels=["a", "b"])
        with pytest.raises(ValueError, match="one label per sample"):
            fit_contrasts_observed(Y, X, C, block=["p"] * 5)
        with pytest.raises(ValueError, match="outside the valid range"):
            fit_contrasts_observed(Y, X, C, block=[0, 0, 0, 1, 1, 1], correlation=-0.6)


# ---------------------------------------------------------------------------
# Empirical-Bayes prior with unequal residual df
# ---------------------------------------------------------------------------


def _scaled_f_variances(rng, n, *, prior_variance, prior_df, df1):
    """s^2 ~ s0^2 * F(df1, df0), the marginal law of the residual variances."""
    true_var = prior_variance * prior_df / rng.chisquare(prior_df, size=n)
    return true_var * rng.chisquare(df1) / df1


class TestPriorUnequalDf:
    def test_vector_of_equal_df_is_the_scalar_case(self):
        rng = np.random.default_rng(0)
        v = _scaled_f_variances(rng, 2000, prior_variance=0.1, prior_df=5.0, df1=np.full(2000, 6.0))
        scalar = fit_f_dist(v, residual_df=6.0)
        vector = fit_f_dist(v, residual_df=np.full(2000, 6.0))
        assert vector.prior_df == pytest.approx(scalar.prior_df, rel=1e-12)
        assert vector.prior_variance == pytest.approx(scalar.prior_variance, rel=1e-12)
        post_s, df_s = moderate_variance(v, residual_df=6.0, prior=scalar)
        post_v, df_v = moderate_variance(v, residual_df=np.full(2000, 6.0), prior=vector)
        np.testing.assert_allclose(post_v, post_s, rtol=1e-12)
        np.testing.assert_allclose(df_v, df_s, rtol=1e-12)

    @pytest.mark.parametrize("method", ["moments", "ml"])
    def test_recovers_the_prior_from_unequal_df(self, method):
        rng = np.random.default_rng(42)
        n = 6000
        df1 = rng.integers(1, 13, size=n).astype(float)
        v = _scaled_f_variances(rng, n, prior_variance=0.08, prior_df=6.0, df1=df1)
        prior = fit_f_dist(v, residual_df=df1, method=method)
        assert prior.method == method
        assert prior.n_features_used == n
        assert float(prior.prior_variance) == pytest.approx(0.08, rel=0.08)
        assert prior.prior_df == pytest.approx(6.0, rel=0.25)

    def test_likelihood_estimator_is_the_more_precise_one(self):
        """Why "ml" is the default for unequal df: lower error on the prior df."""
        errors = {"moments": [], "ml": []}
        for seed in range(12):
            rng = np.random.default_rng(seed)
            df1 = rng.integers(1, 9, size=1500).astype(float)
            v = _scaled_f_variances(rng, 1500, prior_variance=0.1, prior_df=5.0, df1=df1)
            for method in errors:
                df0 = fit_f_dist(v, residual_df=df1, method=method).prior_df
                errors[method].append(np.log(min(df0, 1e3) / 5.0) ** 2)
        assert np.mean(errors["ml"]) < np.mean(errors["moments"])

    def test_trended_prior_follows_the_covariate(self):
        rng = np.random.default_rng(7)
        n = 5000
        covariate = rng.uniform(16.0, 26.0, size=n)
        s0 = 0.05 * np.exp(-0.3 * (covariate - 21.0))
        df1 = rng.integers(2, 11, size=n).astype(float)
        true_var = s0 * 8.0 / rng.chisquare(8.0, size=n)
        v = true_var * rng.chisquare(df1) / df1
        prior = fit_f_dist(v, residual_df=df1, covariate=covariate, method="ml")
        assert prior.trend
        fitted = np.asarray(prior.prior_variance)
        inner = (covariate > 17.0) & (covariate < 25.0)
        assert np.median(np.abs(np.log(fitted[inner] / s0[inner]))) < 0.08
        assert prior.prior_df == pytest.approx(8.0, rel=0.3)

    def test_features_without_df_take_the_prior(self):
        prior = EmpiricalBayesPrior(prior_variance=0.2, prior_df=4.0, n_features_used=10)
        variances = np.array([0.5, np.nan, 0.1, np.nan])
        df = np.array([6.0, 0.0, 2.0, 0.0])
        post, df_total = moderate_variance(variances, residual_df=df, prior=prior)
        assert post[0] == pytest.approx((4 * 0.2 + 6 * 0.5) / 10)
        assert post[1] == pytest.approx(0.2) and df_total[1] == 4.0
        assert post[2] == pytest.approx((4 * 0.2 + 2 * 0.1) / 6)
        # limma's cap: never more df than the data set holds in total.
        assert df_total.tolist() == [8.0, 4.0, 6.0, 4.0]

        # An infinite prior df: every feature takes the prior variance, and the
        # moderated df is the pooled residual df (limma), not infinity.
        infinite = EmpiricalBayesPrior(prior_variance=0.2, prior_df=np.inf, n_features_used=10)
        post, df_total = moderate_variance(variances, residual_df=df, prior=infinite)
        np.testing.assert_allclose(post, 0.2)
        assert df_total.tolist() == [8.0, 8.0, 8.0, 8.0]
        # The same cap with one residual df for all features (limma's eBayes, since 0.25.2).
        _, df_scalar = moderate_variance(variances[[0, 2]], residual_df=6.0, prior=infinite)
        assert df_scalar.tolist() == [12.0, 12.0]

    def test_rejects_bad_input(self):
        v = np.array([0.1, 0.2, 0.3, 0.4])
        with pytest.raises(ValueError):
            fit_f_dist(v, residual_df=np.array([3.0, 3.0]))
        with pytest.raises(ValueError):
            fit_f_dist(v, residual_df=np.full(4, 3.0), method="bayes")


class TestConsensusCorrelation:
    @staticmethod
    def _simulate(rho: float, *, seed: int = 0, n_features: int = 400, missing: float = 0.2):
        rng = np.random.default_rng(seed)
        patient = np.repeat(np.arange(12), 3)
        group = (patient >= 6).astype(float)
        between = rng.normal(size=(12, n_features)) * np.sqrt(rho)
        Y = 20.0 + between[patient] + rng.normal(size=(36, n_features)) * np.sqrt(1 - rho)
        Y[rng.random(Y.shape) < missing] = np.nan
        X = np.column_stack([np.ones(36), group])
        return Y, X, patient

    @pytest.mark.parametrize("rho", [0.0, 0.3, 0.7])
    def test_recovers_the_simulated_correlation(self, rho):
        Y, X, patient = self._simulate(rho)
        consensus, per_feature = consensus_correlation(Y, X, patient)
        assert consensus == pytest.approx(rho, abs=0.04)
        assert np.isfinite(per_feature).all()

    def test_subset_is_reproducible_and_close(self):
        Y, X, patient = self._simulate(0.5)
        full, _ = consensus_correlation(Y, X, patient)
        sub_a, per_feature = consensus_correlation(Y, X, patient, max_features=150, seed=3)
        sub_b, _ = consensus_correlation(Y, X, patient, max_features=150, seed=3)
        assert sub_a == sub_b
        assert np.isfinite(per_feature).sum() == 150
        assert sub_a == pytest.approx(full, abs=0.05)

    def test_uninformative_features_are_left_out(self):
        Y, X, patient = self._simulate(0.5, n_features=20, missing=0.0)
        Y[:, 0] = np.nan
        Y[patient != 0, 1] = np.nan  # three samples, two coefficients, one block: informative
        keep_one = np.concatenate([[True], np.diff(patient) != 0])  # first sample per patient
        Y[~keep_one, 2] = np.nan  # no block with two samples
        _, per_feature = consensus_correlation(Y, X, patient)
        assert np.isnan(per_feature[0]) and np.isnan(per_feature[2])
        assert np.isfinite(per_feature[3:]).all()

    def test_needs_repeated_blocks(self):
        Y, X, _ = self._simulate(0.5, n_features=10)
        with pytest.raises(ValueError, match="single sample"):
            consensus_correlation(Y, X, np.arange(36))
        with pytest.raises(ValueError, match="trim"):
            consensus_correlation(Y, X, np.repeat(np.arange(12), 3), trim=0.6)


# ---------------------------------------------------------------------------
# Entry points on AnnData
# ---------------------------------------------------------------------------


def _adata(
    seed: int = 0,
    *,
    n_features: int = 400,
    n_patients_per_level: int = 4,
    missing: float = 0.3,
    patient_sd: float = 0.0,
) -> ad.AnnData:
    """Three condition levels x patients x two regions, with missing values."""
    rng = np.random.default_rng(seed)
    rows = [
        (level, f"{level}_p{p}", region)
        for level in ("ctrl", "low", "high")
        for p in range(n_patients_per_level)
        for region in ("r1", "r2")
    ]
    obs = pd.DataFrame(rows, columns=["condition", "patient", "region"])
    obs.index = [f"s{i:02d}" for i in range(len(obs))]
    X = rng.normal(20.0, 1.5, size=n_features) + rng.normal(size=(len(obs), n_features)) * 0.4
    if patient_sd:
        effect = {p: rng.normal(size=n_features) * patient_sd for p in obs["patient"].unique()}
        X += np.stack([effect[p] for p in obs["patient"]])
    X[(obs["condition"] == "high").to_numpy(), :40] += 1.5
    X[(obs["region"] == "r2").to_numpy()] += 0.3
    if missing:
        X[rng.random(X.shape) < missing] = np.nan
    adata = ad.AnnData(X=np.nan_to_num(X), obs=obs)
    adata.var_names = [f"P{i:04d}|G{i}|S{i + 1}|M1" for i in range(n_features)]
    adata.layers[LAYER_INTENSITY_LOG2] = X
    return adata


class TestTwoGroupEntryPoint:
    def test_tests_observed_values_without_imputation(self):
        adata = _adata()
        before = adata.layers[LAYER_INTENSITY_LOG2].copy()
        result = diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        np.testing.assert_array_equal(adata.layers[LAYER_INTENSITY_LOG2], before)
        assert list(result.columns) == [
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
        ]
        assert list(result.index) == list(adata.var_names)
        observed = np.isfinite(before)
        is_high = (adata.obs["condition"] == "high").to_numpy()
        is_ctrl = (adata.obs["condition"] == "ctrl").to_numpy()
        np.testing.assert_array_equal(result["n_observed_treatment"], observed[is_high].sum(axis=0))
        np.testing.assert_array_equal(result["n_observed_control"], observed[is_ctrl].sum(axis=0))
        enough = (result["n_observed_treatment"] >= 2) & (result["n_observed_control"] >= 2)
        assert np.array_equal(result["p_value"].notna(), enough)
        assert 0 < enough.sum() < len(result) or enough.all()
        # The spiked features are found; the log2fc is the difference of observed means.
        assert (result["fdr"].iloc[:40] < 0.05).mean() > 0.8
        i = int(np.flatnonzero(enough)[0])
        expected = np.nanmean(before[is_high, i]) - np.nanmean(before[is_ctrl, i])
        assert result["log2fc"].iloc[i] == pytest.approx(expected)
        tested = result["p_value"].notna()
        np.testing.assert_allclose(
            result.loc[tested, "fdr"],
            stats.false_discovery_control(result.loc[tested, "p_value"], method="bh"),
        )
        assert result.attrs["missing"] == "observed"
        assert result.attrs["min_obs_per_group"] == 2
        assert result.attrs["n_tested"] == int(enough.sum())
        assert result.attrs["treatment"] == "high" and result.attrs["control"] == "ctrl"
        assert "positive = up in 'high'" in result.attrs["contrast_direction"]

    def test_equals_the_fit_on_the_two_groups(self):
        adata = _adata(seed=2)
        result = diff_exp_limma(
            adata,
            condition_column="condition",
            comparison=("high", "ctrl"),
            min_obs_per_group=1,
            advanced={"trend": False},
        )
        sub = adata[adata.obs["condition"].isin(["high", "ctrl"])]
        Y = np.asarray(sub.layers[LAYER_INTENSITY_LOG2])
        X = np.column_stack(
            [(sub.obs["condition"] == "ctrl").to_numpy(float), (sub.obs["condition"] == "high")]
        ).astype(float)
        fit = fit_contrasts_observed(Y, X, np.array([[-1.0], [1.0]]))
        reference = moderated_t_test_observed(
            fit, prior=fit_prior_observed(fit, trend=False), min_df_residual=1
        )["contrast_0"]
        np.testing.assert_allclose(result["log2fc"], reference["estimate"], rtol=1e-10)
        np.testing.assert_allclose(result["t_stat"], reference["t_stat"], rtol=1e-10)
        np.testing.assert_allclose(result["p_value"], reference["p_value"], rtol=1e-10)

    def test_min_obs_per_group(self):
        adata = _adata(seed=1, missing=0.5)
        kwargs = {"condition_column": "condition", "comparison": ("low", "ctrl")}
        n_tested = [
            diff_exp_limma(adata, min_obs_per_group=m, **kwargs)["p_value"].notna().sum()
            for m in (1, 2, 4)
        ]
        assert n_tested[0] > n_tested[1] > n_tested[2] > 0
        strict = diff_exp_limma(adata, min_obs_per_group=4, **kwargs)
        tested = strict["p_value"].notna()
        assert (strict.loc[tested, ["n_observed_treatment", "n_observed_control"]] >= 4).all(None)

    def test_a_sparse_group_does_not_drive_a_result(self):
        """One detection in the control group: reported as counts, not as a p-value."""
        adata = _adata(missing=0.0)
        layer = adata.layers[LAYER_INTENSITY_LOG2]
        ctrl_rows = np.flatnonzero((adata.obs["condition"] == "ctrl").to_numpy())
        layer[ctrl_rows[1:], 0] = np.nan
        layer[ctrl_rows[0], 0] -= 6.0
        result = diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        assert result["n_observed_control"].iloc[0] == 1
        assert np.isnan(result["p_value"].iloc[0]) and np.isnan(result["log2fc"].iloc[0])
        assert result["p_value"].iloc[1:].notna().all()
        relaxed = diff_exp_limma(
            adata, condition_column="condition", comparison=("high", "ctrl"), min_obs_per_group=1
        )
        assert np.isfinite(relaxed["p_value"].iloc[0])

    def test_missing_raise_restores_the_refusal(self):
        adata = _adata()
        with pytest.raises(ValueError, match="NaN values"):
            diff_exp_limma(
                adata, condition_column="condition", comparison=("high", "ctrl"), missing="raise"
            )

    def test_argument_validation(self):
        adata = _adata()
        kwargs = {"condition_column": "condition", "comparison": ("high", "ctrl")}
        with pytest.raises(ValueError, match="missing must be one of"):
            diff_exp_limma(adata, missing="impute", **kwargs)
        for bad in (0, 1.5, True):
            with pytest.raises(ValueError, match="min_obs_per_group"):
                diff_exp_limma(adata, min_obs_per_group=bad, **kwargs)
        with pytest.raises(ValueError, match="fewer samples than min_obs_per_group"):
            diff_exp_limma(adata, min_obs_per_group=9, **kwargs)
        linear = adata.copy()
        linear.layers[LAYER_INTENSITY_LOG2] = 2.0 ** linear.layers[LAYER_INTENSITY_LOG2]
        with pytest.raises(ValueError, match="linear-scale"):
            diff_exp_limma(linear, **kwargs)

    def test_covariate_with_missing_values(self):
        adata = _adata(seed=4)
        plain = diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        adjusted = diff_exp_limma(
            adata,
            condition_column="condition",
            comparison=("high", "ctrl"),
            covariates=["region"],
        )
        both = plain["p_value"].notna() & adjusted["p_value"].notna()
        assert both.sum() > 100
        # One df goes to the region effect wherever both regions were observed.
        assert (adjusted.loc[both, "df_residual"] <= plain.loc[both, "df_residual"]).all()
        assert (adjusted.loc[both, "df_residual"] < plain.loc[both, "df_residual"]).mean() > 0.9

    def test_tested_sites_are_the_ones_on_off_detection_calls_both(self):
        # The recipe that replaced diff_exp_limma_observed_only (removed in 0.25.2).
        import alphaphos as ap

        adata = _adata(seed=5, missing=0.4)
        on_off = ap.on_off_detection(
            adata,
            condition_column="condition",
            comparison=("high", "ctrl"),
            min_observed_per_group=3,
        )
        result = ap.diff_exp(
            adata,
            condition_column="condition",
            contrasts=("high", "ctrl"),
            joint=False,
            min_obs_per_group=3,
        )
        tested = result.index[result["p_value"].notna()]
        assert list(tested) == list(on_off.index[on_off["call"] == "both"])
        assert (result.loc[tested, "df_residual"] >= 4).all()
        assert "B" not in result.columns


class TestContrastsEntryPoint:
    def test_joint_fit_pools_the_variance_over_all_levels(self):
        adata = _adata(seed=6)
        tables = diff_exp_limma_contrasts(
            adata,
            condition_column="condition",
            contrasts=[("high", "ctrl"), ("low", "ctrl")],
        )
        assert list(tables) == ["high_vs_ctrl", "low_vs_ctrl"]
        high, low = tables["high_vs_ctrl"], tables["low_vs_ctrl"]
        np.testing.assert_array_equal(high["df_residual"], low["df_residual"])
        np.testing.assert_array_equal(high["n_observed_control"], low["n_observed_control"])
        two_group = diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        both = high["p_value"].notna() & two_group["p_value"].notna()
        np.testing.assert_allclose(high.loc[both, "log2fc"], two_group.loc[both, "log2fc"])
        assert (high.loc[both, "df_residual"] >= two_group.loc[both, "df_residual"]).all()
        assert (high["fdr"].iloc[:40] < 0.05).mean() > 0.8
        assert (low["fdr"] < 0.05).mean() < 0.02
        assert high.attrs["block_model"] is None and high.attrs["block_correlation"] is None

    def test_complete_matrix_keeps_the_previous_path(self):
        adata = _adata(missing=0.0)
        table = diff_exp_limma_contrasts(
            adata, condition_column="condition", contrasts=[("high", "ctrl")]
        )["high_vs_ctrl"]
        assert "df_residual" not in table.columns
        assert table["p_value"].notna().all()

    def test_per_pair_loop_passes_the_missing_value_options(self):
        adata = _adata(seed=7)
        looped = diff_exp_limma_contrasts(
            adata,
            condition_column="condition",
            contrasts=[("high", "ctrl")],
            joint=False,
            min_obs_per_group=3,
        )["high_vs_ctrl"]
        direct = diff_exp_limma(
            adata, condition_column="condition", comparison=("high", "ctrl"), min_obs_per_group=3
        )
        pd.testing.assert_frame_equal(looped, direct)
        with pytest.raises(ValueError, match="NaN values"):
            diff_exp_limma_contrasts(
                adata,
                condition_column="condition",
                contrasts=[("high", "ctrl")],
                joint=False,
                missing="raise",
            )

    def test_random_block_models_repeated_measures(self):
        adata = _adata(seed=8, patient_sd=0.6, n_patients_per_level=5, n_features=1500)
        kwargs = {
            "condition_column": "condition",
            "contrasts": [("low", "ctrl")],  # no true difference
            "covariates": ["region"],
        }
        naive = diff_exp_limma_contrasts(adata, **kwargs)["low_vs_ctrl"]
        mixed = diff_exp_limma_contrasts(
            adata, block_column="patient", block_model="random", **kwargs
        )["low_vs_ctrl"]
        rho = mixed.attrs["block_correlation"]
        assert rho == pytest.approx(0.36 / (0.36 + 0.16), abs=0.08)
        assert mixed.attrs["block_model"] == "random" and mixed.attrs["block_column"] == "patient"
        assert naive.attrs["block_correlation"] is None
        # Two samples of one patient are not two replicates: counting them as such
        # doubles the false positives; the random block removes the excess.
        assert (naive["p_value"] < 0.05).mean() > 0.10
        assert (mixed["p_value"] < 0.05).mean() < 0.075
        both = naive["se"].notna() & mixed["se"].notna()
        assert (mixed.loc[both, "se"] > naive.loc[both, "se"]).mean() > 0.9

    def test_random_block_on_a_complete_matrix(self):
        adata = _adata(seed=9, patient_sd=0.5, missing=0.0)
        table = diff_exp_limma_contrasts(
            adata,
            condition_column="condition",
            contrasts=[("high", "ctrl")],
            block_column="patient",
            block_model="random",
        )["high_vs_ctrl"]
        assert table["p_value"].notna().all()
        assert 0.3 < table.attrs["block_correlation"] < 0.8
        assert (table["df_residual"] == adata.n_obs - 3).all()

    def test_fixed_block_with_missing_values(self):
        """Paired design: every patient measured in both regions."""
        adata = _adata(seed=10, patient_sd=0.8, missing=0.25)
        adata.layers[LAYER_INTENSITY_LOG2][(adata.obs["region"] == "r2").to_numpy(), :30] += 1.0
        paired = diff_exp_limma_contrasts(
            adata, condition_column="region", contrasts=[("r2", "r1")], block_column="patient"
        )["r2_vs_r1"]
        unpaired = diff_exp_limma_contrasts(
            adata, condition_column="region", contrasts=[("r2", "r1")]
        )["r2_vs_r1"]
        assert paired.attrs["block_model"] == "fixed"
        both = paired["p_value"].notna() & unpaired["p_value"].notna()
        assert both.sum() > 200
        # The patient effect leaves the error term: smaller standard errors.
        assert (paired.loc[both, "se"] < unpaired.loc[both, "se"]).mean() > 0.9
        assert (paired["fdr"].iloc[:30] < 0.05).mean() > (unpaired["fdr"].iloc[:30] < 0.05).mean()

    def test_block_argument_validation(self):
        adata = _adata()
        kwargs = {"condition_column": "condition", "contrasts": [("high", "ctrl")]}
        with pytest.raises(ValueError, match="block_model must be one of"):
            diff_exp_limma_contrasts(adata, block_column="patient", block_model="mixed", **kwargs)
        with pytest.raises(ValueError, match="needs block_column"):
            diff_exp_limma_contrasts(adata, block_model="random", **kwargs)
        adata.obs["unique"] = [f"u{i}" for i in range(adata.n_obs)]
        with pytest.raises(ValueError, match="one sample per level"):
            diff_exp_limma_contrasts(adata, block_column="unique", block_model="random", **kwargs)
        # A condition that varies between patients cannot have a fixed patient block.
        with pytest.raises(ValueError, match="rank-deficient"):
            diff_exp_limma_contrasts(adata, block_column="patient", **kwargs)


class TestAnovaEntryPoint:
    def test_partial_and_full(self):
        adata = _adata(seed=11, missing=0.45)
        partial = diff_exp_anova(adata, condition_column="condition")
        full = diff_exp_anova(adata, condition_column="condition", partial=False)
        assert list(partial.columns) == [
            "F",
            "p_value",
            "fdr",
            "df_between",
            "df_moderated",
            "prior_variance",
            "df_residual",
            "n_groups_observed",
        ]
        tested_full = full["p_value"].notna()
        assert np.array_equal(tested_full, full["n_groups_observed"] == 3)
        np.testing.assert_allclose(partial.loc[tested_full, "F"], full.loc[tested_full, "F"])
        assert partial["p_value"].notna().sum() > tested_full.sum()
        two_groups = partial["n_groups_observed"] == 2
        assert (partial.loc[two_groups, "df_between"] == 1).all()
        assert partial.loc[partial["n_groups_observed"] < 2, "p_value"].isna().all()
        assert (partial["fdr"].iloc[:40] < 0.05).mean() > 0.6
        assert partial.attrs["condition_levels"] == ("ctrl", "high", "low")
        assert partial.attrs["partial"] is True and partial.attrs["missing"] == "observed"

        hits, background = anova_hits(partial)
        assert set(hits) <= set(background)
        assert len(background) == int(partial["p_value"].notna().sum())

    def test_two_levels_reduce_to_the_t_test(self):
        adata = _adata(seed=12)
        adata = adata[adata.obs["condition"].isin(["high", "ctrl"])].copy()
        anova = diff_exp_anova(adata, condition_column="condition")
        t = diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        np.testing.assert_array_equal(anova["p_value"].notna(), t["p_value"].notna())
        tested = t["p_value"].notna()
        np.testing.assert_allclose(anova.loc[tested, "F"], t.loc[tested, "t_stat"] ** 2, rtol=1e-9)
        np.testing.assert_allclose(
            anova.loc[tested, "p_value"], t.loc[tested, "p_value"], rtol=1e-8
        )

    def test_random_block_and_raise(self):
        adata = _adata(seed=13, patient_sd=0.6)
        table = diff_exp_anova(
            adata, condition_column="condition", block_column="patient", block_model="random"
        )
        assert table.attrs["block_model"] == "random"
        assert 0.4 < table.attrs["block_correlation"] < 0.9
        with pytest.raises(ValueError, match="NaN values"):
            diff_exp_anova(adata, condition_column="condition", missing="raise")
        with pytest.raises(KeyError, match="block_column"):
            diff_exp_anova(adata, condition_column="condition", block_column="donor")

    def test_complete_matrix_keeps_the_previous_path(self):
        adata = _adata(missing=0.0)
        table = diff_exp_anova(adata, condition_column="condition")
        assert "n_groups_observed" not in table.columns
        assert table["p_value"].notna().all()


# ---------------------------------------------------------------------------
# Simulation-based calibration
# ---------------------------------------------------------------------------


class TestCalibration:
    """Under a true null the p-values must be uniform -- with missing values too."""

    @staticmethod
    def _null_two_groups(seed: int, *, n_features: int = 8000, n_per_group: int = 6):
        rng = np.random.default_rng(seed)
        base = rng.normal(20.0, 2.0, size=n_features)
        prior_variance = 0.1 * np.exp(-0.2 * (base - 20.0))
        variance = prior_variance * 5.0 / rng.chisquare(5.0, size=n_features)
        Y = base + rng.normal(size=(2 * n_per_group, n_features)) * np.sqrt(variance)
        # Missing not at random (low values are lost) plus missing at random.
        Y[rng.random(Y.shape) < 1.0 / (1.0 + np.exp(1.5 * (Y - 18.5)))] = np.nan
        Y[rng.random(Y.shape) < 0.15] = np.nan
        X = np.eye(2)[np.repeat([0, 1], n_per_group)]
        return Y, X

    @pytest.mark.parametrize("trend", [False, True])
    def test_null_p_values_are_uniform(self, trend):
        Y, X = self._null_two_groups(seed=2024)
        assert 0.25 < np.isnan(Y).mean() < 0.6
        fit = fit_contrasts_observed(Y, X, np.array([[-1.0], [1.0]]))
        prior = fit_prior_observed(fit, trend=trend)
        table = moderated_t_test_observed(fit, prior=prior, min_df_residual=1)["contrast_0"]
        p = table["p_value"].dropna().to_numpy()
        assert p.size > 4000
        assert np.mean(p < 0.05) == pytest.approx(0.05, abs=0.012)
        assert np.mean(p < 0.01) == pytest.approx(0.01, abs=0.005)
        assert np.mean(p < 0.5) == pytest.approx(0.5, abs=0.03)
        # No pile-up at either end.
        assert stats.kstest(p, "uniform").statistic < 0.03

    def test_effects_are_detected_and_fdr_holds(self):
        Y, X = self._null_two_groups(seed=7)
        rng = np.random.default_rng(1)
        true = np.zeros(Y.shape[1], dtype=bool)
        true[rng.choice(Y.shape[1], size=800, replace=False)] = True
        Y[np.ix_(X[:, 1] == 1, np.flatnonzero(true))] += 1.2
        fit = fit_contrasts_observed(Y, X, np.array([[-1.0], [1.0]]))
        table = moderated_t_test_observed(
            fit, prior=fit_prior_observed(fit, trend=True), min_df_residual=1
        )["contrast_0"]
        called = (table["fdr"] < 0.05).to_numpy()
        assert called.sum() > 150
        assert (called & ~true).sum() / called.sum() < 0.08
        assert np.sign(table["estimate"].to_numpy()[called & true]).mean() > 0.99


class TestResiduals:
    """Residuals on the observed samples: the raw material of null data sets."""

    def test_match_least_squares_on_the_observed_samples(self):
        # Given a matrix with missing values and a design with a covariate
        rng = np.random.default_rng(0)
        n, g = 12, 60
        design = np.column_stack([np.ones(n), np.repeat([0.0, 1.0], 6), rng.normal(size=n)])
        Y = rng.normal(size=(n, g)) + design @ rng.normal(size=(3, g))
        Y[rng.random(Y.shape) < 0.25] = np.nan

        # When the residuals are computed for all features at once
        residuals = lmo.residuals_observed(Y, design)

        # Then every feature has the residuals of its own least-squares fit
        assert np.array_equal(np.isnan(residuals), np.isnan(Y))
        for j in range(g):
            seen = np.isfinite(Y[:, j])
            beta, *_ = np.linalg.lstsq(design[seen], Y[seen, j], rcond=None)
            np.testing.assert_allclose(
                residuals[seen, j], Y[seen, j] - design[seen] @ beta, atol=1e-9
            )

    def test_group_never_observed_still_gives_residuals(self):
        # A feature seen in one group only: the group coefficient is not
        # identified, the fitted values still are.
        design = np.column_stack([np.ones(8), np.repeat([0.0, 1.0], 4)])
        Y = np.arange(8.0)[:, None] * np.ones((1, 2))
        Y[4:, 0] = np.nan
        residuals = lmo.residuals_observed(Y, design)
        np.testing.assert_allclose(residuals[:4, 0], [-1.5, -0.5, 0.5, 1.5], atol=1e-12)
        assert np.isnan(residuals[4:, 0]).all()
        np.testing.assert_allclose(residuals[:, 1], np.tile([-1.5, -0.5, 0.5, 1.5], 2), atol=1e-12)

    def test_residuals_carry_no_group_effect(self):
        rng = np.random.default_rng(1)
        design = np.column_stack([np.ones(10), np.repeat([0.0, 1.0], 5)])
        Y = rng.normal(size=(10, 200))
        Y[5:] += 3.0
        Y[rng.random(Y.shape) < 0.2] = np.nan
        residuals = lmo.residuals_observed(Y, design)
        with np.errstate(invalid="ignore"):
            difference = np.nanmean(residuals[5:], axis=0) - np.nanmean(residuals[:5], axis=0)
        assert np.nanmax(np.abs(difference)) < 1e-9

    def test_shapes_must_agree(self):
        with pytest.raises(ValueError, match="Y must be"):
            lmo.residuals_observed(np.zeros((5, 3)), np.ones((4, 1)))


_RANDOM_PATIENT_BLOCK = {
    "condition_column": "condition",
    "contrasts": [("high", "ctrl")],
    "covariates": ["region"],
    "block_column": "patient",
    "block_model": "random",
}


class TestFixedBlockCorrelation:
    """``block_correlation``: reuse a within-block correlation instead of estimating it."""

    def test_the_estimated_value_reproduces_the_estimated_fit(self):
        adata = _adata(seed=11, patient_sd=0.5)
        estimated = diff_exp_limma_contrasts(adata, **_RANDOM_PATIENT_BLOCK)["high_vs_ctrl"]
        rho = estimated.attrs["block_correlation"]
        fixed = diff_exp_limma_contrasts(adata, block_correlation=rho, **_RANDOM_PATIENT_BLOCK)[
            "high_vs_ctrl"
        ]
        assert fixed.attrs["block_correlation"] == pytest.approx(rho)
        pd.testing.assert_frame_equal(fixed, estimated, rtol=1e-9, atol=1e-12)

    def test_a_larger_correlation_widens_the_between_patient_standard_errors(self):
        adata = _adata(seed=11, patient_sd=0.5)
        low = diff_exp_limma_contrasts(adata, block_correlation=0.1, **_RANDOM_PATIENT_BLOCK)[
            "high_vs_ctrl"
        ]
        high = diff_exp_limma_contrasts(adata, block_correlation=0.7, **_RANDOM_PATIENT_BLOCK)[
            "high_vs_ctrl"
        ]
        assert low.attrs["block_correlation"] == 0.1 and high.attrs["block_correlation"] == 0.7
        both = low["se"].notna() & high["se"].notna()
        assert both.sum() > 300
        # The condition differs between patients: correlated samples carry less
        # information about it.
        assert (high.loc[both, "se"] / low.loc[both, "se"]).median() > 1.05

    def test_anova_takes_it_too(self):
        adata = _adata(seed=11, patient_sd=0.5)
        kwargs = {
            "condition_column": "condition",
            "block_column": "patient",
            "block_model": "random",
        }
        estimated = diff_exp_anova(adata, **kwargs)
        fixed = diff_exp_anova(
            adata, block_correlation=estimated.attrs["block_correlation"], **kwargs
        )
        np.testing.assert_allclose(
            fixed["p_value"].to_numpy(), estimated["p_value"].to_numpy(), rtol=1e-9
        )

    @pytest.mark.parametrize("bad", [1.0, -1.0, 1.5, "0.3", True])
    def test_must_be_a_correlation(self, bad):
        with pytest.raises(ValueError, match="block_correlation must be a number in"):
            diff_exp_limma_contrasts(
                _adata(seed=11), block_correlation=bad, **_RANDOM_PATIENT_BLOCK
            )

    def test_needs_the_random_block_model(self):
        kwargs = dict(_RANDOM_PATIENT_BLOCK, block_model="fixed")
        with pytest.raises(ValueError, match="applies to block_model='random' only"):
            diff_exp_limma_contrasts(_adata(seed=11), block_correlation=0.3, **kwargs)
