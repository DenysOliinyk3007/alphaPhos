"""Tests for :mod:`alphaphos.stats.moderated` and :mod:`.linear_model`.

Focus areas:
* Numerical correctness of ``_trigamma_inverse`` round-trip.
* ``fit_f_dist`` recovers the true prior on synthetic scaled-F data.
* ``lm_fit`` matches ``numpy.linalg.lstsq`` to machine precision.
* :func:`alphaphos.diff_exp` matches inmoose's limma port (t, p, B) on 2- and
  3-group designs, with and without the trend prior.
* Moderated F on 2-group == moderated t^2 (Wald identity).
"""

from __future__ import annotations

import importlib.util

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.special import polygamma

from alphaphos.stats.linear_model import (
    contrasts_fit,
    lm_fit,
    moderated_f_test,
    moderated_t_test,
)
from alphaphos.stats.moderated import (
    EmpiricalBayesPrior,
    _trigamma_inverse,
    fit_f_dist,
    moderate_variance,
)

# inmoose is only needed to check alphaPhos against it.
_needs_inmoose = pytest.mark.skipif(
    importlib.util.find_spec("inmoose") is None,
    reason="inmoose not installed; run `pip install alphaPhos[stats]`.",
)

# ---------------------------------------------------------------------------
# _trigamma_inverse round-trip
# ---------------------------------------------------------------------------


class TestTrigammaInverse:
    @pytest.mark.parametrize("x", [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 200.0])
    def test_round_trip_matches_input(self, x: float):
        y = float(polygamma(1, x))
        got = _trigamma_inverse(y)
        # brentq tolerance is 1e-10 relative; that maps to at most ~x*1e-9 error.
        assert abs(got - x) < max(1e-8, abs(x) * 1e-7), (x, got)

    def test_rejects_non_positive(self):
        with pytest.raises(ValueError, match="positive finite"):
            _trigamma_inverse(0.0)
        with pytest.raises(ValueError, match="positive finite"):
            _trigamma_inverse(-1.0)


# ---------------------------------------------------------------------------
# fit_f_dist: recover known prior from simulated scaled-F variances
# ---------------------------------------------------------------------------


class TestFitFDist:
    def test_recovers_synthetic_prior(self):
        # Draw per-feature variances from the scaled-F model with known
        # (s0^2, df0), then draw observed variances by chi-squared sampling
        # at df_residual.  With n=5000, moment estimator should be tight.
        rng = np.random.default_rng(42)
        n = 5000
        df_res = 12
        true_df0 = 8.0
        true_s0 = 2.5
        tau_sq = true_s0 * true_df0 / rng.chisquare(true_df0, size=n)
        observed = tau_sq * rng.chisquare(df_res, size=n) / df_res

        prior = fit_f_dist(observed, residual_df=df_res)
        assert prior.n_features_used == n
        # Recover s0^2 to within 5%, df0 within 10% (large-n asymptotics of
        # method of moments).
        assert abs(prior.prior_variance - true_s0) / true_s0 < 0.05
        assert abs(prior.prior_df - true_df0) / true_df0 < 0.10

    def test_degenerate_prior_when_variances_homogeneous(self):
        # All variances identical -> e_var <= 0 -> df0 = inf.
        n = 100
        variances = np.full(n, 1.5, dtype=np.float64)
        prior = fit_f_dist(variances, residual_df=10)
        assert not np.isfinite(prior.prior_df)
        # Current limma (post-Jan-2017 fitFDist): the degenerate constant prior
        # is the pooled variance mean(s^2) -- the MLE of the scale.
        assert prior.prior_variance == pytest.approx(1.5)

    def test_moderate_variance_shrinks_toward_prior(self):
        prior = EmpiricalBayesPrior(prior_variance=2.0, prior_df=5.0, n_features_used=100)
        variances = np.array([0.01, 2.0, 200.0])
        moderated, df_mod = moderate_variance(variances, residual_df=10, prior=prior)
        # Extreme variances are pulled toward 2.0; the middle stays put.
        assert moderated[0] > variances[0]
        assert moderated[2] < variances[2]
        assert abs(moderated[1] - 2.0) < 1e-9
        # All moderated df equal df0 + df_residual.
        assert np.all(df_mod == 15.0)


# ---------------------------------------------------------------------------
# lm_fit: matches numpy lstsq per-feature to machine precision
# ---------------------------------------------------------------------------


class TestLmFit:
    def test_coefficients_match_lstsq(self):
        rng = np.random.default_rng(0)
        n_samples, n_coef, n_features = 20, 3, 50
        design = rng.normal(0, 1, size=(n_samples, n_coef))
        Y = rng.normal(0, 1, size=(n_samples, n_features))

        fit = lm_fit(Y, design)
        # Compare against numpy lstsq per feature.
        beta_ref, _res, _rank, _sv = np.linalg.lstsq(design, Y, rcond=None)
        np.testing.assert_allclose(fit.coefficients, beta_ref.T, atol=1e-10)
        assert fit.df_residual == n_samples - n_coef

    def test_rejects_rank_deficient_design(self):
        Y = np.zeros((10, 5))
        # Column 3 duplicates column 0 -> rank deficient.
        design = np.zeros((10, 4))
        design[:, 0] = np.arange(10)
        design[:, 1] = np.arange(10) ** 2
        design[:, 2] = 1.0
        design[:, 3] = design[:, 0]  # collinear
        with pytest.raises(ValueError, match="rank-deficient"):
            lm_fit(Y, design)

    def test_cov_unscaled_equals_xtx_inv(self):
        rng = np.random.default_rng(1)
        design = rng.normal(0, 1, size=(15, 3))
        Y = rng.normal(0, 1, size=(15, 20))
        fit = lm_fit(Y, design)
        expected = np.linalg.inv(design.T @ design)
        np.testing.assert_allclose(fit.cov_unscaled, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Moderated t: bit-for-bit match against inmoose diff_exp_limma
# ---------------------------------------------------------------------------


def _make_two_group_adata(n=8, p=500, effect_features=50, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(10, 1, size=(n, p))
    X[: n // 2, :effect_features] += 1.5
    obs = pd.DataFrame(
        {"group": ["A"] * (n // 2) + ["B"] * (n - n // 2)}, index=[f"s{i}" for i in range(n)]
    )
    adata = ad.AnnData(
        X=X.astype(np.float64),
        obs=obs,
        var=pd.DataFrame(index=[f"g{i}" for i in range(p)]),
    )
    adata.layers["intensity_log2"] = adata.X.copy()
    return adata


def _inmoose_tables(adata, contrasts: dict[str, tuple[str, str]], *, trend: bool):
    """inmoose's ``lmFit -> contrasts_fit -> eBayes -> topTable``, called directly."""
    from inmoose import limma

    groups = adata.obs["group"].astype(str).to_numpy()
    levels = sorted(set(groups))
    design = pd.DataFrame({lv: (groups == lv).astype(float) for lv in levels})
    fit = limma.lmFit(pd.DataFrame(np.asarray(adata.X, dtype=float).T), design)
    coefs = list(fit.coefficients.columns)
    cmat = pd.DataFrame(0.0, index=coefs, columns=list(contrasts))
    for name, (trt, ctrl) in contrasts.items():
        cmat.loc[coefs[levels.index(trt)], name] = 1.0
        cmat.loc[coefs[levels.index(ctrl)], name] = -1.0
    fit2 = limma.eBayes(limma.contrasts_fit(fit, cmat), trend=trend)
    out = {}
    for name in contrasts:
        tt = pd.DataFrame(limma.topTable(fit2, coef=name, number=np.inf)).sort_index()
        tt.index = adata.var_names
        out[name] = tt
    return out


def _make_three_group_adata(n_per=4, p=600, seed=1):
    rng = np.random.default_rng(seed)
    mean = rng.normal(20, 2, p)
    sd = 0.1 + 0.4 * np.exp(-(mean - 14) / 4)  # variance falls with intensity
    groups = np.repeat(["A", "B", "C"], n_per)
    X = mean[None, :] + rng.normal(0, 1, (groups.size, p)) * sd
    X[groups == "B", :40] += rng.normal(0, 2, 40)
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"group": groups}, index=[f"s{i}" for i in range(groups.size)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(p)]),
    )
    adata.layers["intensity_log2"] = adata.X.copy()
    return adata


@_needs_inmoose
class TestDiffExpMatchesInmoose:
    """Since 0.25.2 :func:`alphaphos.diff_exp` runs on the clean-room stack only.
    It must reproduce inmoose's limma port: same moderated t, p-values, ``B``
    and average expression, with and without the intensity trend."""

    @pytest.mark.parametrize("trend", [True, False])
    def test_two_group(self, trend):
        import alphaphos as ap

        adata = _make_two_group_adata()
        ours = ap.diff_exp(
            adata, condition_column="group", contrasts=("A", "B"), advanced={"trend": trend}
        )
        ref = _inmoose_tables(adata, {"A_vs_B": ("A", "B")}, trend=trend)["A_vs_B"]
        np.testing.assert_allclose(ours["log2fc"], ref["log2FoldChange"], rtol=1e-12)
        np.testing.assert_allclose(ours["t_stat"], ref["stat"], rtol=1e-9)
        np.testing.assert_allclose(ours["p_value"], ref["pvalue"], rtol=1e-8)
        np.testing.assert_allclose(ours["fdr"], ref["adj_pvalue"], rtol=1e-8)
        np.testing.assert_allclose(ours["B"], ref["B"], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(ours["ave_expr"], ref["AveExpr"], rtol=1e-12)
        # The standard error is log2fc / t; inmoose's lfcSE is the unscaled SD.
        np.testing.assert_allclose(ours["se"], ref["log2FoldChange"] / ref["stat"], rtol=1e-9)

    @pytest.mark.parametrize("trend", [True, False])
    def test_three_groups_two_contrasts_on_one_fit(self, trend):
        import alphaphos as ap

        adata = _make_three_group_adata()
        contrasts = {"BvA": ("B", "A"), "CvA": ("C", "A")}
        ours = ap.diff_exp(
            adata, condition_column="group", contrasts=contrasts, advanced={"trend": trend}
        )
        ref = _inmoose_tables(adata, contrasts, trend=trend)
        for name in contrasts:
            np.testing.assert_allclose(ours[name]["t_stat"], ref[name]["stat"], rtol=1e-9)
            np.testing.assert_allclose(ours[name]["p_value"], ref[name]["pvalue"], rtol=1e-8)
            np.testing.assert_allclose(ours[name]["B"], ref[name]["B"], rtol=1e-8, atol=1e-8)


# ---------------------------------------------------------------------------
# Moderated F: 2-group F == t^2 (Wald identity)
# ---------------------------------------------------------------------------


class TestModeratedF:
    def test_f_on_2_group_equals_t_squared(self):
        import alphaphos as ap

        adata = _make_two_group_adata()
        r_t = ap.diff_exp_limma_contrasts(
            adata,
            condition_column="group",
            contrasts={"A_vs_B": ("A", "B")},
            joint=True,
        )["A_vs_B"]
        r_f = ap.diff_exp_anova(adata, condition_column="group")

        # Wald identity: F = t^2 on a 1-df contrast.
        np.testing.assert_allclose(
            r_f["F"].to_numpy(),
            (r_t["t_stat"].to_numpy()) ** 2,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            r_f["p_value"].to_numpy(),
            r_t["p_value"].to_numpy(),
            atol=1e-10,
        )
        assert int(r_f["df_between"].iloc[0]) == 1

    def test_f_rejects_null_on_multi_group_signal(self):
        # 3 groups, real signal on first 20 features -> F picks them up.
        rng = np.random.default_rng(0)
        n_per, p = 5, 100
        X = rng.normal(0, 1, size=(3 * n_per, p))
        X[n_per : 2 * n_per, :20] += 2.0
        X[2 * n_per :, :20] += 4.0
        obs = pd.DataFrame(
            {"group": ["A"] * n_per + ["B"] * n_per + ["C"] * n_per},
            index=[f"s{i}" for i in range(3 * n_per)],
        )
        adata = ad.AnnData(
            X=X.astype(np.float64),
            obs=obs,
            var=pd.DataFrame(index=[f"g{i}" for i in range(p)]),
        )
        adata.layers["intensity_log2"] = adata.X.copy()

        import alphaphos as ap

        r = ap.diff_exp_anova(adata, condition_column="group")
        n_sig = int((r["fdr"] < 0.05).sum())
        assert n_sig >= 15, f"expected >=15 signal features to survive FDR, got {n_sig}"

        # Top-3 should all be in the signal region [0, 20).
        top3 = r.sort_values("F", ascending=False).head(3).index
        top3_ints = [int(name.lstrip("g")) for name in top3]
        assert all(i < 20 for i in top3_ints), f"top-3 F outside signal region: {top3_ints}"


# ---------------------------------------------------------------------------
# diff_exp(joint=False): each contrast on its own two groups
# ---------------------------------------------------------------------------


class TestPerPairFit:
    def test_joint_false_equals_a_fit_on_the_two_groups(self):
        import alphaphos as ap

        adata = _make_three_group_adata()
        per_pair = ap.diff_exp(
            adata, condition_column="group", contrasts=[("B", "A"), ("C", "A")], joint=False
        )
        for name, (trt, ctrl) in {"B_vs_A": ("B", "A"), "C_vs_A": ("C", "A")}.items():
            sub = adata[adata.obs["group"].isin([trt, ctrl])].copy()
            direct = ap.diff_exp(sub, condition_column="group", contrasts=(trt, ctrl))
            pd.testing.assert_frame_equal(per_pair[name], direct, check_like=False)

    def test_joint_pools_the_variance_of_all_levels(self):
        import alphaphos as ap

        adata = _make_three_group_adata()
        joint = ap.diff_exp(adata, condition_column="group", contrasts=("B", "A"))
        pair = ap.diff_exp(adata, condition_column="group", contrasts=("B", "A"), joint=False)
        np.testing.assert_allclose(joint["log2fc"], pair["log2fc"], rtol=1e-12)
        # 12 samples - 3 groups vs 8 samples - 2 groups of residual df.
        assert not np.allclose(joint["t_stat"], pair["t_stat"])
        assert joint.attrs["joint"] is True and pair.attrs["joint"] is False


# ---------------------------------------------------------------------------
# anova_hits: ANOVA output -> (hits, background) for ORA
# ---------------------------------------------------------------------------


class TestAnovaHits:
    def test_splits_by_fdr(self):
        import alphaphos as ap

        df = pd.DataFrame(
            {"fdr": [0.001, 0.02, 0.05, 0.5]},
            index=["a", "b", "c", "d"],
        )
        hits, bg = ap.anova_hits(df, fdr_threshold=0.05)
        assert hits == ["a", "b"]
        assert bg == ["a", "b", "c", "d"]

    def test_drops_nan_from_both_arms(self):
        # Untested features (NaN fdr) must not appear in either arm --
        # they weren't in the Fisher table.
        import alphaphos as ap

        df = pd.DataFrame(
            {"fdr": [0.001, np.nan, 0.5, np.nan]},
            index=["a", "b", "c", "d"],
        )
        hits, bg = ap.anova_hits(df)
        assert hits == ["a"]
        assert bg == ["a", "c"]

    def test_end_to_end_from_diff_exp_anova(self):
        # Real handoff: diff_exp_anova -> anova_hits -> ora-ready lists.
        import alphaphos as ap

        rng = np.random.default_rng(0)
        n_per, p = 5, 60
        X = rng.normal(0, 1, size=(3 * n_per, p))
        X[n_per : 2 * n_per, :10] += 3.0
        X[2 * n_per :, :10] += 6.0
        obs = pd.DataFrame(
            {"group": ["A"] * n_per + ["B"] * n_per + ["C"] * n_per},
            index=[f"s{i}" for i in range(3 * n_per)],
        )
        adata = ad.AnnData(
            X=X.astype(np.float64),
            obs=obs,
            var=pd.DataFrame(index=[f"g{i}" for i in range(p)]),
        )
        adata.layers["intensity_log2"] = adata.X.copy()

        anova = ap.diff_exp_anova(adata, condition_column="group")
        hits, bg = ap.anova_hits(anova, fdr_threshold=0.05)

        # Background is every tested feature (no NaNs here).
        assert len(bg) == p
        # Hits are a strict subset of background.
        assert set(hits).issubset(set(bg))
        # Signal features g0..g9 should dominate the hit list.
        signal_hits = [h for h in hits if int(h.lstrip("g")) < 10]
        assert len(signal_hits) >= 8, hits

    def test_raises_on_missing_fdr_column(self):
        import alphaphos as ap

        df = pd.DataFrame({"F": [1.0]}, index=["a"])
        with pytest.raises(KeyError, match="fdr_col"):
            ap.anova_hits(df)
