"""Tests for kinase activity with a null distribution measured on the data.

The experiments are simulated: sites of one kinase share a sample-level
factor (``rho``), which is what makes the plain test too generous.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

pytest.importorskip("anndata")
import anndata as ad

from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.enrichment import kinase_activity, kinase_activity_calibrated
from alphaphos.enrichment.ksea._scores import collapse_variants, substrate_counts, ulm_scores
from alphaphos.enrichment.ksea.calibrated import _unit_level_df
from alphaphos.stats import diff_exp

SET_SIZE = 20


def _experiment(
    seed: int = 0,
    *,
    n_per_group: int = 5,
    n_sites: int = 600,
    n_kinases: int = 8,
    rho: float = 0.0,
    effect: float = 0.0,
    missing: float = 0.2,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Two groups of samples; kinase ``K00`` responds by ``effect``."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    obs = pd.DataFrame(
        {"cond": ["case"] * n_per_group + ["ctrl"] * n_per_group},
        index=[f"s{i:02d}" for i in range(n)],
    )
    X = 20.0 + rng.normal(size=n_sites) * 1.5 + rng.normal(size=(n, n_sites)) * 0.5
    source, target = [], []
    for k in range(n_kinases):
        members = np.arange(k * SET_SIZE, (k + 1) * SET_SIZE)
        if rho:
            X[:, members] += rng.normal(size=(n, 1)) * 0.5 * np.sqrt(rho / (1.0 - rho))
        source += [f"K{k:02d}"] * SET_SIZE
        target += [f"P{m:05d}_S{m + 1}" for m in members]
    if effect:
        X[:n_per_group, :SET_SIZE] += effect
    if missing:
        X[rng.random(X.shape) < missing] = np.nan
    adata = ad.AnnData(X=np.nan_to_num(X), obs=obs)
    adata.var_names = [f"P{i:05d}|G{i}|S{i + 1}|M1" for i in range(n_sites)]
    adata.layers[LAYER_INTENSITY_LOG2] = X
    return adata, pd.DataFrame({"source": source, "target": target, "weight": 1.0})


def _patients(seed: int = 0, *, n_patients_per_group: int = 4, n_sites: int = 500):
    """Two samples (regions) per patient; the condition is a property of the patient."""
    rng = np.random.default_rng(seed)
    rows = [
        (cond, f"{cond}_p{p}", region)
        for cond in ("case", "ctrl")
        for p in range(n_patients_per_group)
        for region in ("r1", "r2")
    ]
    obs = pd.DataFrame(rows, columns=["cond", "patient", "region"])
    obs.index = [f"s{i:02d}" for i in range(len(obs))]
    X = 20.0 + rng.normal(size=n_sites) * 1.5 + rng.normal(size=(len(obs), n_sites)) * 0.4
    patient_effect = {p: rng.normal(size=n_sites) * 0.4 for p in obs["patient"].unique()}
    X += np.stack([patient_effect[p] for p in obs["patient"]])
    X[rng.random(X.shape) < 0.15] = np.nan
    adata = ad.AnnData(X=np.nan_to_num(X), obs=obs)
    adata.var_names = [f"P{i:05d}|G{i}|S{i + 1}|M1" for i in range(n_sites)]
    adata.layers[LAYER_INTENSITY_LOG2] = X
    members = np.arange(8 * SET_SIZE)
    net = pd.DataFrame(
        {
            "source": [f"K{m // SET_SIZE:02d}" for m in members],
            "target": [f"P{m:05d}_S{m + 1}" for m in members],
            "weight": 1.0,
        }
    )
    return adata, net


def _run(adata, net, **kwargs):
    kwargs.setdefault("condition_column", "cond")
    kwargs.setdefault("contrast", ("case", "ctrl"))
    return kinase_activity(adata, network=net, **kwargs)


# ---------------------------------------------------------------------------
# The score is the plain one; only the reference changes
# ---------------------------------------------------------------------------


class TestScoreIsThePlainScore:
    @pytest.mark.parametrize("stat_col", ["t_stat", "log2fc"])
    def test_score_and_naive_p_equal_kinase_activity(self, stat_col):
        # Given an experiment and its differential test
        adata, net = _experiment(seed=1, rho=0.3, effect=0.6)
        table = diff_exp(adata, condition_column="cond", contrasts=("case", "ctrl"))

        # When both functions score the kinases
        plain = kinase_activity(table, stat_col=stat_col, network=net).set_index("kinase")
        calibrated = _run(adata, net, stat_col=stat_col).set_index("kinase")

        # Then score, plain p-value and substrate counts agree
        assert set(plain.index) == set(calibrated.index)
        plain = plain.loc[calibrated.index]
        np.testing.assert_allclose(calibrated["score"], plain["score"], rtol=1e-12)
        np.testing.assert_allclose(calibrated["p_value_naive"], plain["p_value"], rtol=1e-12)
        assert (calibrated["n_substrates"] == plain["n_substrates"]).all()

    def test_result_has_one_row_per_kinase_sorted_by_p(self):
        adata, net = _experiment(seed=2)
        result = _run(adata, net)
        assert list(result.columns) == [
            "kinase",
            "score",
            "null_sd",
            "null_sd_moderated",
            "score_calibrated",
            "df",
            "p_value",
            "fdr",
            "p_value_naive",
            "fdr_naive",
            "n_substrates",
            "n_null",
            "direction",
        ]
        assert result["kinase"].is_unique and len(result) == 8
        assert result["p_value"].is_monotonic_increasing
        assert (result["direction"] == np.where(result["score"] >= 0, "up", "down")).all()
        np.testing.assert_allclose(
            result["score_calibrated"], result["score"] / result["null_sd"], rtol=1e-12
        )
        np.testing.assert_allclose(
            result["p_value"],
            2 * stats.t.sf(np.abs(result["score_calibrated"]), result["df"]),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            result["fdr"], stats.false_discovery_control(result["p_value"]), rtol=1e-12
        )


class TestOneFunction:
    """``kinase_activity`` on the samples: ``null=`` picks the reference."""

    def test_the_samples_default_to_the_relabelled_null(self):
        adata, net = _experiment(seed=2)
        result = _run(adata, net, n_permutations=20)
        assert "null_sd" in result.columns
        assert result.attrs["provenance"]["null"] == "relabel"

    @pytest.mark.parametrize("method", ["ulm", "mlm"])
    def test_independent_null_is_the_table_route(self, method):
        # Given an experiment
        adata, net = _experiment(seed=3, rho=0.3, effect=0.6)
        # When kinase_activity runs on the samples with the independent null,
        # and on the table of the same test
        direct = _run(adata, net, null="independent", method=method)
        table = diff_exp(adata, condition_column="cond", contrasts=("case", "ctrl"))
        via_table = kinase_activity(table, network=net, method=method)
        # Then the results are identical; the provenance adds the test
        pd.testing.assert_frame_equal(direct, via_table)
        assert direct.attrs["provenance"]["treatment"] == "case"
        assert direct.attrs["provenance"]["null"] == "independent"

    def test_mlm_with_the_relabelled_null(self):
        adata, net = _experiment(seed=4, rho=0.3, effect=0.6)
        relabel = _run(adata, net, method="mlm", n_permutations=30).set_index("kinase")
        independent = _run(adata, net, method="mlm", null="independent").set_index("kinase")
        np.testing.assert_allclose(
            relabel["score"], independent.loc[relabel.index, "score"], rtol=1e-12
        )
        np.testing.assert_allclose(
            relabel["p_value_naive"], independent.loc[relabel.index, "p_value"], rtol=1e-12
        )
        assert np.isfinite(relabel["null_sd"]).all()
        assert relabel.attrs["provenance"]["method"] == "mlm"

    def test_refusals(self):
        adata, net = _experiment(seed=0)
        with pytest.raises(ValueError, match="needs condition_column= and contrast="):
            kinase_activity(adata, network=net)
        with pytest.raises(ValueError, match=r"one \(treatment, control\) pair"):
            _run(adata, net, contrast=[("case", "ctrl"), ("ctrl", "case")])
        with pytest.raises(ValueError, match="need null='relabel'"):
            _run(adata, net, null="independent", moderate=True)
        with pytest.raises(ValueError, match="key_column applies to a result table"):
            _run(adata, net, key_column="site")

    def test_too_few_relabelings_point_to_the_independent_null(self):
        adata, net = _experiment(seed=0, n_per_group=2, missing=0.0)
        with pytest.raises(ValueError, match="null='independent'"):
            _run(adata, net)
        assert len(_run(adata, net, null="independent")) == 8


class TestDeprecatedAlias:
    def test_kinase_activity_calibrated_warns_and_is_the_relabelled_null(self):
        adata, net = _experiment(seed=5, rho=0.2)
        with pytest.warns(DeprecationWarning, match="kinase_activity_calibrated is deprecated"):
            old = kinase_activity_calibrated(
                adata,
                condition_column="cond",
                comparison=("case", "ctrl"),
                network=net,
                n_permutations=20,
            )
        new = _run(adata, net, null="relabel", n_permutations=20)
        pd.testing.assert_frame_equal(old, new)


# ---------------------------------------------------------------------------
# What the null spread measures
# ---------------------------------------------------------------------------


class TestNullSpread:
    def test_independent_sites_give_a_null_sd_near_one(self):
        # Given sites that are independent: the plain test is right
        sds = []
        for seed in range(4):
            adata, net = _experiment(seed=seed, n_kinases=20, n_sites=1000)
            sds.append(_run(adata, net, n_permutations=60)["null_sd"].to_numpy())
        # Then the measured spread of the score is the one the plain test assumes
        assert np.median(np.concatenate(sds)) == pytest.approx(1.0, abs=0.15)

    def test_correlated_substrates_inflate_the_null_sd(self):
        # Given substrates that move together between samples
        adata, net = _experiment(seed=3, rho=0.4, n_kinases=20, n_sites=1000)
        result = _run(adata, net, n_permutations=60)
        # Then the score varies far more than the plain test assumes, and the
        # calibrated p-value says so
        assert result["null_sd"].median() > 2.0
        assert (result["p_value"] > result["p_value_naive"]).mean() > 0.9
        assert result.attrs["provenance"]["median_null_sd"] == pytest.approx(
            result["null_sd"].median()
        )

    def test_a_real_effect_does_not_inflate_its_own_null(self):
        # Given a kinase whose substrates all respond
        adata, net = _experiment(seed=4, effect=1.5, n_kinases=20, n_sites=1000)
        result = _run(adata, net, n_permutations=60).set_index("kinase")
        # Then its score is large, and its null spread is that of the others:
        # the effect was taken out before relabelling
        assert result.loc["K00", "score"] > 10
        assert result.loc["K00", "null_sd"] < 2.0
        assert result.index[0] == "K00"
        assert result.loc["K00", "direction"] == "up"

    def test_null_level_holds_with_correlated_substrates(self):
        # Given no difference between the groups and correlated substrate sets
        p_calibrated, p_naive = [], []
        for seed in range(6):
            adata, net = _experiment(seed=10 + seed, rho=0.3, n_kinases=25, n_sites=1000)
            result = _run(adata, net, n_permutations=40, seed=seed)
            p_calibrated.append(result["p_value"].to_numpy())
            p_naive.append(result["p_value_naive"].to_numpy())
        # Then the plain test calls several times too many kinases and the
        # calibrated one does not
        assert np.mean(np.concatenate(p_naive) < 0.05) > 0.25
        assert np.mean(np.concatenate(p_calibrated) < 0.05) < 0.10


# ---------------------------------------------------------------------------
# Degrees of freedom
# ---------------------------------------------------------------------------


class TestDegreesOfFreedom:
    def test_all_relabelings_give_the_unit_level_df(self):
        # Given 5 vs 5 samples: 125 distinct relabelings, 8 residual df
        adata, net = _experiment(seed=5)
        result = _run(adata, net, n_permutations=500)
        record = result.attrs["provenance"]
        assert record["scheme"] == "samples"
        assert record["n_distinct_relabelings"] == 125
        assert record["n_relabelings_used"] == 125
        assert record["df_units"] == 8
        # Then every one of them is used and the df are those of the samples
        np.testing.assert_allclose(result["df"], 8.0)

    def test_a_sample_of_relabelings_costs_a_little(self):
        adata, net = _experiment(seed=5)
        result = _run(adata, net, n_permutations=20)
        expected = 1.0 / (1.0 / 8.0 + (1.0 - 20.0 / 125.0) / 20.0)
        np.testing.assert_allclose(result["df"], expected)
        assert (result["n_null"] == 20).all()

    def test_whole_patients_are_relabelled(self):
        # Given 4 vs 4 patients with two samples each
        adata, net = _patients(seed=6)
        result = _run(adata, net, covariates=["region"], unit_column="patient")
        record = result.attrs["provenance"]
        # Then the units are the patients: 34 relabelings, 6 df
        assert record["scheme"] == "units"
        assert record["unit_column"] == "patient"
        assert record["n_distinct_relabelings"] == 34
        assert record["df_units"] == 6
        np.testing.assert_allclose(result["df"], 6.0)

    def test_block_column_names_the_units_by_default(self):
        adata, net = _patients(seed=6)
        result = _run(
            adata, net, covariates=["region"], block_column="patient", block_model="random"
        )
        record = result.attrs["provenance"]
        assert record["unit_column"] == "patient" and record["scheme"] == "units"
        assert record["block_model"] == "random"
        assert 0.2 < record["block_correlation"] < 0.8

    def test_score_needed_is_the_bonferroni_quantile(self):
        adata, net = _experiment(seed=5)
        result = _run(adata, net, n_permutations=500)
        needed = result.attrs["provenance"]["score_needed_for_fdr_0.05"]
        assert needed == pytest.approx(stats.t.isf(0.05 / len(result) / 2, 8.0))


class TestUnitLevelDf:
    def test_samples(self):
        design = np.column_stack([np.ones(10), np.repeat([0.0, 1.0], 5)])
        assert _unit_level_df(design, None, "samples") == 8

    def test_between_units_counts_units(self):
        design = np.column_stack([np.ones(16), np.repeat([0.0, 1.0], 8), np.tile([0.0, 1.0], 8)])
        units = np.repeat(np.arange(8), 2)
        # The region column is constant between units: 8 units - 2 group means.
        assert _unit_level_df(design, units, "units") == 6

    def test_between_units_loses_a_df_to_a_unit_level_covariate(self):
        age = np.repeat(np.arange(8.0) ** 2, 2)
        design = np.column_stack([np.ones(16), np.repeat([0.0, 1.0], 8), age])
        assert _unit_level_df(design, np.repeat(np.arange(8), 2), "units") == 5

    def test_within_units_removes_the_unit_means(self):
        # 6 pairs, treatment within the pair: 12 samples - 6 pair means - 1 effect.
        design = np.column_stack([np.ones(12), np.tile([0.0, 1.0], 6)])
        assert _unit_level_df(design, np.repeat(np.arange(6), 2), "within_units") == 5


# ---------------------------------------------------------------------------
# Borrowing between kinases
# ---------------------------------------------------------------------------


class TestModeration:
    def test_off_by_default(self):
        adata, net = _experiment(seed=7, rho=0.3)
        result = _run(adata, net)
        assert result.attrs["provenance"]["moderate"] is False
        assert result.attrs["provenance"]["prior_df"] is None
        np.testing.assert_array_equal(result["null_sd_moderated"], result["null_sd"])

    def test_shrinks_towards_the_other_kinases_and_adds_df(self):
        adata, net = _experiment(seed=7, rho=0.3, n_kinases=20, n_sites=1000)
        plain = _run(adata, net).set_index("kinase")
        shrunk = _run(adata, net, moderate=True).set_index("kinase").loc[plain.index]
        record = shrunk.attrs["provenance"]
        assert record["moderate"] is True and record["prior_df"] > 0
        # The same scores and own variances ...
        np.testing.assert_allclose(shrunk["score"], plain["score"])
        np.testing.assert_allclose(shrunk["null_sd"], plain["null_sd"])
        # ... a narrower spread of variances, and more degrees of freedom
        assert shrunk["null_sd_moderated"].std() < plain["null_sd"].std()
        assert (shrunk["df"] > plain["df"]).all()
        np.testing.assert_allclose(
            shrunk["score_calibrated"], shrunk["score"] / shrunk["null_sd_moderated"]
        )

    def test_kinases_of_one_size_do_not_break_the_trend(self):
        # Every substrate set has the same size: the trend covariate is constant.
        adata, net = _experiment(seed=8, rho=0.2, missing=0.0)
        result = _run(adata, net, moderate=True)
        assert result["p_value"].notna().all()
        assert result["n_substrates"].nunique() == 1


# ---------------------------------------------------------------------------
# Behaviour around the call
# ---------------------------------------------------------------------------


class TestCallContract:
    def test_same_seed_same_result_and_input_untouched(self):
        adata, net = _experiment(seed=9, rho=0.2)
        before = adata.layers[LAYER_INTENSITY_LOG2].copy()
        obs_columns = list(adata.obs.columns)
        layers = list(adata.layers)  # anndata >= 0.13 also lists X, as None
        first = _run(adata, net, n_permutations=20, seed=3)
        second = _run(adata, net, n_permutations=20, seed=3)
        other = _run(adata, net, n_permutations=20, seed=4)
        pd.testing.assert_frame_equal(first, second)
        assert not np.allclose(
            first["null_sd"], other.set_index("kinase").loc[first["kinase"]]["null_sd"]
        )
        np.testing.assert_array_equal(adata.layers[LAYER_INTENSITY_LOG2], before)
        assert list(adata.obs.columns) == obs_columns
        assert list(adata.layers) == layers

    def test_only_the_two_levels_are_used(self):
        adata, net = _experiment(seed=9)
        extra = adata[:3].copy()
        extra.obs["cond"] = "other"
        extra.obs_names = [f"x{i}" for i in range(3)]
        extra.layers[LAYER_INTENSITY_LOG2] = extra.layers[LAYER_INTENSITY_LOG2] + 5.0
        both = ad.concat([adata, extra])
        pd.testing.assert_frame_equal(_run(both, net), _run(adata, net))

    def test_log_names_what_a_kinase_needs(self, caplog):
        adata, net = _experiment(seed=9)
        with caplog.at_level(logging.INFO, logger="alphaphos"):
            _run(adata, net)
        assert "a single kinase needs |score_calibrated| >" in caplog.text

    def test_package_log_level_is_restored(self):
        adata, net = _experiment(seed=9)
        package_logger = logging.getLogger("alphaphos")
        previous = package_logger.level
        package_logger.setLevel(logging.DEBUG)
        try:
            _run(adata, net)
            assert package_logger.level == logging.DEBUG
        finally:
            package_logger.setLevel(previous)


class TestRefusals:
    def test_too_few_relabelings(self):
        # 2 vs 2 samples can be relabelled in 2 ways.
        adata, net = _experiment(seed=0, n_per_group=2, missing=0.0)
        with pytest.raises(ValueError, match="at least 5 distinct relabelings"):
            _run(adata, net)

    def test_arguments(self):
        adata, net = _experiment(seed=0)
        with pytest.raises(ValueError, match="stat_col must be"):
            _run(adata, net, stat_col="p_value")
        with pytest.raises(ValueError, match="n_permutations must be an integer"):
            _run(adata, net, n_permutations=20.5)
        with pytest.raises(ValueError, match="n_permutations must be >= 5"):
            _run(adata, net, n_permutations=3)
        with pytest.raises(ValueError, match="must be different levels"):
            _run(adata, net, contrast=("case", "case"))
        with pytest.raises(ValueError, match=r"level\(s\) \['treated'\] not in"):
            _run(adata, net, contrast=("treated", "ctrl"))
        with pytest.raises(KeyError, match="unit_column 'animal' not in adata.obs"):
            _run(adata, net, unit_column="animal")
        with pytest.raises(ValueError, match="block_model='random' needs block_column"):
            _run(adata, net, block_model="random")

    def test_network_without_overlap(self):
        adata, net = _experiment(seed=0)
        other = net.assign(target=[f"Q{i}_S1" for i in range(len(net))])
        with pytest.raises(ValueError, match="No overlap between"):
            _run(adata, other)

    def test_no_kinase_with_enough_substrates(self):
        adata, net = _experiment(seed=0)
        with pytest.raises(ValueError, match="No kinase has 50 tested substrates"):
            _run(adata, net, min_substrates=50)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class TestCollapseVariants:
    def test_largest_magnitude_wins_and_keeps_its_sign(self):
        values = np.array([[1.0, -3.0, 2.0, np.nan, 0.5], [np.nan, np.nan, -1.0, 4.0, 0.0]])
        group = np.array([0, 0, 1, 1, -1])  # two site ids; the last key has none
        out = collapse_variants(values, group, 3)
        np.testing.assert_array_equal(out[:, 0], [-3.0, np.nan])
        np.testing.assert_array_equal(out[:, 1], [2.0, 4.0])
        assert np.isnan(out[:, 2]).all()  # a site id without any key

    def test_zero_is_a_tested_value(self):
        values = np.array([[0.0, np.nan], [np.nan, np.nan]])
        out = collapse_variants(values, np.array([0, 0]), 1)
        assert out[0, 0] == 0.0 and np.isnan(out[1, 0])

    def test_matches_the_plain_function_on_multiplicity_variants(self):
        # Given a site quantified as M1 and M2 with opposite, unequal statistics
        rng = np.random.default_rng(0)
        sites = [f"P{i:03d}_S{i + 1}" for i in range(40)]
        keys = [f"P{i:03d}|G{i}|S{i + 1}|M1" for i in range(40)]
        keys += [f"P{i:03d}|G{i}|S{i + 1}|M2" for i in range(10)]
        table = pd.DataFrame({"t_stat": rng.normal(size=len(keys))}, index=keys)
        net = pd.DataFrame({"source": "K", "target": sites[:15], "weight": 1.0})
        plain = kinase_activity(table, stat_col="t_stat", network=net)

        group = np.r_[np.arange(40), np.arange(10)]
        per_site = collapse_variants(table["t_stat"].to_numpy()[None, :], group, 40)
        membership = sparse.csr_matrix((np.arange(40) < 15).astype(float)[:, None])
        scores = ulm_scores(per_site, membership)
        n_substrates = substrate_counts(per_site, membership)
        assert scores[0, 0] == pytest.approx(float(plain["score"].iloc[0]), rel=1e-12)
        assert n_substrates[0, 0] == 15


class TestUlmScores:
    def test_is_the_t_value_of_the_slope(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(3, 200))
        values[1, rng.random(200) < 0.3] = np.nan
        membership = np.zeros((200, 2))
        membership[:25, 0] = 1.0
        membership[40:90, 1] = rng.uniform(0.5, 2.0, size=50)  # weighted network
        scores = ulm_scores(values, sparse.csr_matrix(membership))
        n_substrates = substrate_counts(values, sparse.csr_matrix(membership))
        for row in range(3):
            tested = np.isfinite(values[row])
            for kinase in range(2):
                fit = stats.linregress(membership[tested, kinase], values[row, tested])
                assert scores[row, kinase] == pytest.approx(fit.slope / fit.stderr, rel=1e-10)
                assert n_substrates[row, kinase] == (membership[tested, kinase] != 0).sum()

    def test_kinase_without_tested_substrate_has_no_score(self):
        values = np.r_[np.full(10, np.nan), np.arange(30.0)][None, :]
        membership = sparse.csr_matrix((np.arange(40) < 10).astype(float)[:, None])
        scores = ulm_scores(values, membership)
        assert np.isnan(scores[0, 0]) and substrate_counts(values, membership)[0, 0] == 0
