"""Inputs that used to give a wrong answer or a crash deep inside numpy.

Each test pins the behaviour chosen for one of them: refuse with a message
that names the problem, or handle it and say so in the result.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

pytest.importorskip("anndata")
import anndata as ad

from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.stats import (
    adjust_for_protein,
    calibration_check,
    diff_exp_anova,
    diff_exp_limma,
    diff_exp_limma_contrasts,
    on_off_detection,
    p_value_diagnostics,
)
from alphaphos.stats.linear_model import lm_fit
from alphaphos.stats.moderated import fit_f_dist
from alphaphos.stats.protein_adjust import match_sites_to_proteins


def _adata(X: np.ndarray, obs: pd.DataFrame) -> ad.AnnData:
    adata = ad.AnnData(X=np.nan_to_num(np.asarray(X, dtype=float), posinf=0.0, neginf=0.0), obs=obs)
    adata.var_names = [f"P{i:04d}|G{i}|S{i + 1}|M1" for i in range(adata.n_vars)]
    adata.layers[LAYER_INTENSITY_LOG2] = X
    return adata


def _two_groups(n_per_group: int = 3, n_features: int = 60, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {"cond": ["A"] * n_per_group + ["B"] * n_per_group},
        index=[f"s{i}" for i in range(2 * n_per_group)],
    )
    X = 20.0 + rng.normal(size=(2 * n_per_group, n_features)) * rng.uniform(
        0.3, 0.8, size=n_features
    )
    return _adata(X, obs)


def _nested(n_patients_per_group: int, replicates: int, seed: int = 0) -> ad.AnnData:
    """Patients nested in two groups, several replicates each, no group difference."""
    rng = np.random.default_rng(seed)
    rows = [
        (group, f"{group}{p}")
        for group in ("A", "B")
        for p in range(n_patients_per_group)
        for _ in range(replicates)
    ]
    obs = pd.DataFrame(rows, columns=["cond", "patient"])
    obs.index = [f"s{i}" for i in range(len(obs))]
    n_features = 300
    effect = {p: rng.normal(size=n_features) for p in obs["patient"].unique()}
    X = 20.0 + np.stack([effect[p] for p in obs["patient"]])
    X += rng.normal(size=X.shape) * 0.5
    return _adata(X, obs)


class TestConfoundedBlocks:
    def test_one_block_per_group_is_refused(self):
        adata = _nested(1, 4)
        with pytest.raises(ValueError, match="fully determined by the model terms"):
            diff_exp_limma_contrasts(
                adata,
                condition_column="cond",
                contrasts={"c": ("B", "A")},
                block_column="patient",
                block_model="random",
            )
        with pytest.raises(ValueError, match="fully determined by the model terms"):
            diff_exp_anova(
                adata, condition_column="cond", block_column="patient", block_model="random"
            )

    def test_block_equal_to_condition_is_refused(self):
        adata = _two_groups(4)
        with pytest.raises(ValueError, match="fully determined by the model terms"):
            diff_exp_limma_contrasts(
                adata,
                condition_column="cond",
                contrasts={"c": ("B", "A")},
                block_column="cond",
                block_model="random",
            )

    def test_few_blocks_are_fitted_with_a_warning(self, caplog):
        adata = _nested(2, 3)
        with caplog.at_level(logging.WARNING, logger="alphaphos"):
            tables = diff_exp_limma_contrasts(
                adata,
                condition_column="cond",
                contrasts={"c": ("B", "A")},
                block_column="patient",
                block_model="random",
            )
        assert "only 2 block-level degree(s) of freedom" in caplog.text
        assert tables["c"]["p_value"].notna().all()

    def test_enough_blocks_fit_quietly_and_stay_calibrated(self, caplog):
        adata = _nested(4, 2, seed=3)
        with caplog.at_level(logging.WARNING, logger="alphaphos"):
            table = diff_exp_limma_contrasts(
                adata,
                condition_column="cond",
                contrasts={"c": ("B", "A")},
                block_column="patient",
                block_model="random",
            )["c"]
        assert "block-level degree" not in caplog.text
        assert table.attrs["block_correlation"] > 0.5
        # No group difference was simulated.
        assert (table["p_value"] < 0.05).mean() < 0.10

    def test_paired_design_is_identifiable(self):
        # Every patient holds both conditions: blocks are not explained by the condition.
        rng = np.random.default_rng(1)
        obs = pd.DataFrame(
            {"cond": ["A", "B"] * 5, "patient": np.repeat([f"p{i}" for i in range(5)], 2)},
            index=[f"s{i}" for i in range(10)],
        )
        X = 20.0 + np.repeat(rng.normal(size=(5, 80)), 2, axis=0) + rng.normal(size=(10, 80)) * 0.4
        table = diff_exp_limma_contrasts(
            _adata(X, obs),
            condition_column="cond",
            contrasts={"c": ("B", "A")},
            block_column="patient",
            block_model="random",
        )["c"]
        assert table["p_value"].notna().all()


class TestContrastOfALevelWithItself:
    @pytest.mark.parametrize("missing", [0.0, 0.2])
    def test_refused_on_both_paths(self, missing):
        adata = _two_groups(4)
        if missing:
            X = adata.layers[LAYER_INTENSITY_LOG2]
            X[np.random.default_rng(0).random(X.shape) < missing] = np.nan
        with pytest.raises(ValueError, match="compares level 'A' with itself"):
            diff_exp_limma_contrasts(adata, condition_column="cond", contrasts={"AvsA": ("A", "A")})


class TestInfiniteAndSparseInput:
    @pytest.mark.parametrize("value", [np.inf, -np.inf])
    def test_infinite_values_are_refused_whatever_else_is_missing(self, value):
        for also_nan in (False, True):
            adata = _two_groups(3)
            X = adata.layers[LAYER_INTENSITY_LOG2]
            X[0, 0] = value
            if also_nan:
                X[1, 1] = np.nan
            for call in (
                lambda a: diff_exp_limma(a, condition_column="cond", comparison=("B", "A")),
                lambda a: diff_exp_limma_contrasts(
                    a, condition_column="cond", contrasts={"c": ("B", "A")}
                ),
                lambda a: diff_exp_anova(a, condition_column="cond"),
                lambda a: on_off_detection(a, condition_column="cond", comparison=("B", "A")),
            ):
                with pytest.raises(ValueError, match="infinite value"):
                    call(adata)

    def test_sparse_layer_is_refused_with_the_reason(self):
        adata = _two_groups(3)
        adata.layers[LAYER_INTENSITY_LOG2] = sparse.csr_matrix(adata.layers[LAYER_INTENSITY_LOG2])
        with pytest.raises(ValueError, match="sparse matrix cannot represent missing values"):
            diff_exp_limma(adata, condition_column="cond", comparison=("B", "A"))
        with pytest.raises(ValueError, match="sparse matrix cannot represent missing values"):
            on_off_detection(adata, condition_column="cond", comparison=("B", "A"))


class TestSingleFeature:
    def test_complete_matrix_with_one_feature_is_tested_without_moderation(self):
        rng = np.random.default_rng(0)
        obs = pd.DataFrame({"cond": list("AAABBB")}, index=[f"s{i}" for i in range(6)])
        X = 20.0 + rng.normal(size=(6, 1))
        table = diff_exp_limma(_adata(X, obs), condition_column="cond", comparison=("B", "A"))
        assert len(table) == 1
        assert table["log2fc"].iloc[0] == pytest.approx(X[3:, 0].mean() - X[:3, 0].mean())
        assert 0.0 < table["p_value"].iloc[0] <= 1.0


class TestOnOffArguments:
    def test_threshold_below_one_is_refused(self):
        adata = _two_groups(3)
        for bad in (0, -1):
            with pytest.raises(ValueError, match="min_observed_per_group must be >= 1"):
                on_off_detection(
                    adata,
                    condition_column="cond",
                    comparison=("B", "A"),
                    min_observed_per_group=bad,
                )

    def test_integer_levels_are_accepted(self):
        adata = _two_groups(3)
        adata.obs["cond"] = [0, 0, 0, 1, 1, 1]
        table = on_off_detection(
            adata, condition_column="cond", comparison=(1, 0), min_observed_per_group=2
        )
        assert (table["call"] == "both").all()
        assert table.attrs["provenance"]["treatment"] == "1"


class TestZeroVariances:
    def test_rounding_noise_counts_as_zero(self, caplog):
        # Given 70 constant features out of 100: their residuals are rounding
        # noise of order eps * 20, not exactly 0
        rng = np.random.default_rng(0)
        design = np.repeat(np.eye(2), 3, axis=0)
        Y = 20.0 + rng.normal(size=(6, 100)) * 0.4
        Y[:, :70] = rng.normal(20.0, 2.0, size=70)
        # When the model is fitted
        fit = lm_fit(Y, design)
        # Then their residual variances are exact zeros, the others are not
        assert (fit.sigma_sq[:70] == 0.0).all()
        assert (fit.sigma_sq[70:] > 0.0).all()
        with caplog.at_level(logging.WARNING, logger="alphaphos"):
            prior = fit_f_dist(fit.sigma_sq, residual_df=fit.df_residual)
        assert "More than half of residual variances are exactly zero" in caplog.text
        # And the prior scale is not rounding noise
        assert float(prior.prior_variance) > 1e-8

    def test_a_few_huge_variances_do_not_turn_the_others_into_zeros(self, caplog):
        # Given 197 ordinary variances and three 1e25 times larger
        rng = np.random.default_rng(3)
        variances = np.concatenate([rng.chisquare(4, size=197) / 4, np.full(3, 1e25)])
        # When the prior is fitted
        with caplog.at_level(logging.WARNING, logger="alphaphos"):
            prior = fit_f_dist(variances, residual_df=4.0)
        # Then no variance is treated as zero, and the prior scale is not
        # pulled down to the zero floor (1e-5 * median; it was ~5e-8 when the
        # ordinary variances were taken for zeros)
        assert "exactly zero" not in caplog.text
        assert "Zero sample variances" not in caplog.text
        assert float(prior.prior_variance) > 1e-3

    def test_constant_features_are_not_significant(self):
        rng = np.random.default_rng(1)
        obs = pd.DataFrame({"cond": list("AAAABBBB")}, index=[f"s{i}" for i in range(8)])
        X = 20.0 + rng.normal(size=(8, 100)) * 0.5
        X[:, :70] = np.round(rng.normal(20.0, 2.0, size=70), 2)  # 70 constant features
        X[rng.random(X.shape) < 0.1] = np.nan
        table = diff_exp_limma(_adata(X, obs), condition_column="cond", comparison=("B", "A"))
        constant = table.iloc[:70]
        tested = constant["p_value"].notna()
        assert tested.any()
        assert (constant.loc[tested, "p_value"] > 0.5).all()


class TestTrendCovariateScale:
    """The trend depends on the covariate only up to an affine change of units."""

    @pytest.mark.parametrize("method", ["moments", "ml"])
    def test_the_prior_does_not_change_with_the_covariate_units(self, method):
        # Given variances with an intensity trend, and the covariate once in
        # its own units and once as 1e9 * covariate + 1e10
        rng = np.random.default_rng(4)
        covariate = rng.normal(20.0, 2.0, size=500)
        scale = 0.1 + 0.4 * np.exp(-(covariate - 14.0) / 4.0)
        true_variances = scale * 5.0 / rng.chisquare(5, size=500)  # prior df 5
        variances = true_variances * rng.chisquare(4, size=500) / 4
        # When the prior is fitted on each
        a = fit_f_dist(variances, residual_df=4.0, covariate=covariate, method=method)
        b = fit_f_dist(variances, residual_df=4.0, covariate=1e9 * covariate + 1e10, method=method)
        # Then the two priors are the same (to the ML optimizer's tolerance)
        assert b.prior_df == pytest.approx(a.prior_df, rel=1e-6)
        np.testing.assert_allclose(b.prior_variance, a.prior_variance, rtol=1e-6)

    def test_extreme_covariate_values_match_inmoose(self):
        # Given a covariate with a few values 1e10 away from the others: the
        # spline basis is ill-conditioned unless it is rescaled
        pytest.importorskip("inmoose")
        from inmoose.limma import fitFDist

        rng = np.random.default_rng(5)
        covariate = rng.normal(20.0, 2.0, size=400)
        covariate[:3] = [-2e10, 1e10, 3e10]
        true_variances = 5.0 / rng.chisquare(5, size=400)  # prior df 5
        variances = true_variances * rng.chisquare(4, size=400) / 4
        # When both fit the trended prior
        ours = fit_f_dist(variances, residual_df=4.0, covariate=covariate)
        ref = fitFDist(variances.copy(), 4.0, covariate=covariate.copy())
        # Then they agree
        assert ours.prior_df == pytest.approx(float(ref["df2"]), rel=1e-8)
        np.testing.assert_allclose(ours.prior_variance, ref["scale"], rtol=1e-8)


class TestTrendCovariateWithTies:
    """A trend covariate that takes few values (a count, a rounded intensity)."""

    @pytest.mark.parametrize("method", ["moments", "ml"])
    def test_a_knot_on_the_boundary_does_not_break_the_trend(self, method):
        # Given a covariate whose median is its maximum: the interior knot of
        # the spline falls on the boundary knot
        rng = np.random.default_rng(2)
        covariate = np.repeat([1.0, 2.0, 3.0], [5, 10, 45])
        scale = 0.1 * covariate
        variances = scale * rng.chisquare(6, size=covariate.size) / 6

        # When the prior with a trend is fitted
        prior = fit_f_dist(variances, residual_df=6.0, covariate=covariate, method=method)

        # Then it is finite, one value per level, and follows the trend
        fitted = np.asarray(prior.prior_variance)
        assert np.isfinite(fitted).all()
        assert np.isfinite(prior.prior_df) or prior.prior_df == np.inf
        per_level = [np.unique(np.round(fitted[covariate == c], 12)) for c in (1.0, 2.0, 3.0)]
        assert all(level.size == 1 for level in per_level)
        assert per_level[0][0] < per_level[2][0]

    def test_two_values_give_a_linear_trend(self):
        rng = np.random.default_rng(3)
        covariate = np.repeat([0.0, 1.0], [40, 40])
        variances = np.where(covariate == 0.0, 0.05, 0.5) * rng.chisquare(8, size=80) / 8
        prior = fit_f_dist(variances, residual_df=8.0, covariate=covariate, method="ml")
        fitted = np.asarray(prior.prior_variance)
        assert np.isfinite(fitted).all()
        assert fitted[0] < fitted[-1]


class TestDiagnosticsArguments:
    def test_values_outside_the_unit_interval_are_not_p_values(self):
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            p_value_diagnostics(pd.DataFrame({"p_value": [0.2, 1.4, 0.5]}))
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            p_value_diagnostics(pd.DataFrame({"p_value": [-0.1, 0.4]}))

    def test_number_of_permutations_must_be_an_integer(self):
        adata = _two_groups(3)
        for bad in (5.5, True):
            with pytest.raises(ValueError, match="n_permutations must be an integer"):
                calibration_check(
                    adata, condition_column="cond", comparison=("B", "A"), n_permutations=bad
                )


class TestProteinMatching:
    def test_isoform_falls_back_to_the_canonical_accession(self):
        proteins = pd.Index(["P11111", "P22222-2", "P33333;P44444"])
        sites = pd.Index(
            [
                "P11111-2|GENE1|S10|M1",  # isoform site, canonical protein row
                "P22222-2|GENE2|S5|M1",  # exact isoform row
                "P22222|GENE2|T7|M1",  # canonical site, only an isoform row
                "P44444-3|GENE4|Y9|M1",  # isoform of a group member
                "P99999-2|GENE9|S1|M1",  # nothing
            ]
        )
        matched = match_sites_to_proteins(sites, proteins)
        assert matched.tolist() == ["P11111", "P22222-2", "P22222-2", "P33333;P44444", None]

    def test_exact_isoform_row_wins_over_the_canonical_row(self):
        proteins = pd.Index(["P11111", "P11111-2"])
        matched = match_sites_to_proteins(pd.Index(["P11111-2|G|S1|M1"]), proteins)
        assert matched.tolist() == ["P11111-2"]

    def test_site_with_zero_standard_error_is_not_tested(self):
        columns = {"log2fc": [1.0, 0.5], "se": [0.0, 0.2], "df_moderated": [8.0, 8.0]}
        phospho = pd.DataFrame(
            {**columns, "p_value": [np.nan, 0.03], "fdr": [np.nan, 0.03]},
            index=["P1|G|S1|M1", "P2|G|S2|M1"],
        )
        protein = pd.DataFrame(
            {
                "log2fc": [0.1, 0.1],
                "se": [0.1, 0.1],
                "df_moderated": [8.0, 8.0],
                "p_value": [0.4, 0.4],
                "fdr": [0.4, 0.4],
            },
            index=["P1", "P2"],
        )
        out = adjust_for_protein(phospho, protein)
        assert out["regulation_class"].tolist()[0] == "not_tested"
        assert out["matched_protein"].tolist() == ["P1", "P2"]
        assert out["regulation_class"].tolist()[1] != "not_tested"


class TestImputedInput:
    """Imputed values enter a test like measurements, so the result has to say so."""

    @staticmethod
    def _with_holes(n_per_group: int = 4, n_features: int = 80, seed: int = 0) -> ad.AnnData:
        adata = _two_groups(n_per_group, n_features, seed)
        X = adata.layers[LAYER_INTENSITY_LOG2].copy()
        rng = np.random.default_rng(seed + 1)
        X[rng.random(X.shape) < 0.2] = np.nan
        X[0, :] = np.where(np.isnan(X).all(axis=0), 20.0, X[0, :])  # no empty feature
        adata.layers[LAYER_INTENSITY_LOG2] = X
        adata.X = X.copy()
        return adata

    def test_result_and_methods_text_state_the_imputation(self):
        from alphaphos.preprocess.impute import impute_hybrid
        from alphaphos.stats import methods_text

        adata = self._with_holes()
        n_missing = int(np.isnan(adata.layers[LAYER_INTENSITY_LOG2]).sum())
        impute_hybrid(adata)
        result = diff_exp_limma_contrasts(adata, condition_column="cond", contrasts=[("A", "B")])
        found = result["A_vs_B"].attrs["imputation"]
        assert found["methods"] == ("hybrid",)
        assert found["n_imputed_values"] == n_missing
        assert found["fraction_imputed"] == pytest.approx(n_missing / adata.X.size)
        text = methods_text(result, references=False)
        assert f"Missing values had been imputed before the test ({n_missing:,} values" in text
        assert "entered the model like measured values" in text
        assert "were not imputed" not in text
        assert "had no missing values" not in text

    def test_unimputed_matrix_is_described_as_measured(self):
        from alphaphos.stats import methods_text

        result = diff_exp_limma_contrasts(
            self._with_holes(), condition_column="cond", contrasts=[("A", "B")]
        )
        assert result["A_vs_B"].attrs["imputation"] is None
        text = methods_text(result, references=False)
        assert "missing values were not imputed" in text
        assert "had been imputed" not in text

    def test_layer_kept_from_before_the_imputation_counts_as_measured(self):
        from alphaphos.preprocess.impute import impute_knn_site_based

        adata = self._with_holes()
        adata.layers["measured"] = adata.layers[LAYER_INTENSITY_LOG2].copy()
        impute_knn_site_based(adata)
        kwargs = {"condition_column": "cond", "missing": "observed"}
        on_measured = diff_exp_anova(adata, layer="measured", **kwargs)
        on_imputed = diff_exp_anova(adata, **kwargs)
        assert on_measured.attrs["imputation"] is None
        assert on_imputed.attrs["imputation"]["methods"] == ("knn_site_based",)

    def test_share_refers_to_the_samples_of_the_comparison(self):
        from alphaphos.preprocess.impute import impute_knn_site_based

        adata = self._with_holes(n_per_group=4)
        adata.obs["cond"] = ["A", "A", "A", "A", "B", "B", "C", "C"]
        before = np.isnan(adata.layers[LAYER_INTENSITY_LOG2])
        impute_knn_site_based(adata)
        result = diff_exp_limma(adata, condition_column="cond", comparison=("B", "C"))
        assert result.attrs["imputation"]["n_imputed_values"] == int(before[4:].sum())
        assert result.attrs["imputation"]["fraction_imputed"] == pytest.approx(before[4:].mean())

    def test_detection_table_is_the_same_before_and_after_imputation_in_place(self):
        from alphaphos.preprocess.impute import impute_hybrid

        adata = self._with_holes()
        kwargs = {"condition_column": "cond", "comparison": ("A", "B"), "min_observed_per_group": 3}
        before = on_off_detection(adata, **kwargs)
        n_missing = int(np.isnan(adata.layers[LAYER_INTENSITY_LOG2]).sum())
        impute_hybrid(adata)
        after = on_off_detection(adata, **kwargs)
        pd.testing.assert_frame_equal(after, before)
        assert after.attrs["provenance"]["n_imputed_values_not_counted"] == n_missing
        assert before.attrs["provenance"]["n_imputed_values_not_counted"] == 0
        assert (before["call"] != "both").any()  # the comparison would be vacuous otherwise

    def test_protein_adjusted_table_carries_both_records(self):
        from alphaphos.preprocess.impute import impute_knn_site_based
        from alphaphos.stats import methods_text

        sites = self._with_holes(seed=3)
        proteins = self._with_holes(seed=4)
        proteins.var_names = [name.split("|")[0] for name in sites.var_names]
        impute_knn_site_based(proteins)
        kwargs = {"condition_column": "cond", "contrasts": [("A", "B")]}
        site_tables = diff_exp_limma_contrasts(sites, **kwargs)
        protein_tables = diff_exp_limma_contrasts(proteins, **kwargs)
        adjusted = adjust_for_protein(site_tables["A_vs_B"], protein_tables["A_vs_B"])
        assert adjusted.attrs["imputation"] is None
        assert adjusted.attrs["imputation_protein"]["methods"] == ("knn_site_based",)
        text = methods_text(adjusted, references=False)
        assert "Missing protein values had been imputed before the test" in text
        assert "of the protein matrix" in text
