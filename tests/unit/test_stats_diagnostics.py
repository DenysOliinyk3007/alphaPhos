"""Tests for the p-value diagnostics and the permuted-label calibration check."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("anndata")
import anndata as ad

from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.stats import calibration_check, p_value_diagnostics
from alphaphos.stats.diagnostics import _relabelings


def _table(p: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"p_value": p})


class TestPValueDiagnostics:
    def test_uniform_p_values(self):
        p = np.random.default_rng(0).random(5000)
        out = p_value_diagnostics(_table(p))
        assert out["shape"] == "uniform"
        assert out["n_tested"] == 5000
        assert out["frac_below_0.05"] == pytest.approx(0.05, abs=0.01)
        assert out["pi0_raw"] == pytest.approx(1.0, abs=0.05)
        assert out["pi0"] <= 1.0

    def test_signal_and_null_proportion(self):
        rng = np.random.default_rng(1)
        p = np.concatenate([rng.random(4000), rng.beta(0.05, 5.0, size=1000)])
        out = p_value_diagnostics(_table(p))
        assert out["shape"] == "signal"
        # 80 % of the features are nulls.
        assert out["pi0"] == pytest.approx(0.8, abs=0.04)
        assert out["frac_below_0.05"] > 0.2

    def test_excess_of_large_p_values_is_flagged(self):
        p = np.random.default_rng(2).beta(2.0, 1.0, size=5000)
        out = p_value_diagnostics(_table(p))
        assert out["shape"] == "excess_large"
        assert out["pi0_raw"] > 1.2
        assert out["pi0"] == 1.0

    def test_few_features_get_no_call(self):
        out = p_value_diagnostics(_table(np.random.default_rng(3).random(50)))
        assert out["shape"] == "too_few"
        assert math.isfinite(out["pi0"])

    def test_untested_features_are_ignored(self):
        p = np.random.default_rng(4).random(400)
        p[::4] = np.nan
        out = p_value_diagnostics(_table(p), n_bins=10)
        assert out["n_tested"] == 300
        assert len(out["histogram"]) == 10
        assert len(out["bin_edges"]) == 11
        assert sum(out["histogram"]) == 300

    def test_nothing_tested(self):
        out = p_value_diagnostics(_table(np.full(5, np.nan)))
        assert out["n_tested"] == 0
        assert out["shape"] == "too_few"
        assert math.isnan(out["pi0"])

    def test_other_column_and_bad_arguments(self):
        table = pd.DataFrame({"detection_p_value": np.random.default_rng(5).random(200)})
        assert p_value_diagnostics(table, p_col="detection_p_value")["n_tested"] == 200
        with pytest.raises(KeyError, match="p_value"):
            p_value_diagnostics(table)
        with pytest.raises(ValueError, match="pi0_lambda"):
            p_value_diagnostics(table, p_col="detection_p_value", pi0_lambda=1.0)


def _as_set(flags: np.ndarray) -> frozenset[int]:
    return frozenset(np.flatnonzero(flags).tolist())


class TestRelabelings:
    def test_three_vs_three_samples_has_nine(self):
        real = np.array([True, True, True, False, False, False])
        scheme, n_available, out = _relabelings(real, None, 50, np.random.default_rng(0))
        assert scheme == "samples"
        # C(6, 3) = 20 labellings = 10 mirror pairs, one of them the real one.
        assert n_available == 9
        assert len(out) == 9
        sets = {_as_set(f) for f in out}
        assert len(sets) == 9
        assert all(f.sum() == 3 for f in out)
        assert _as_set(real) not in sets
        assert _as_set(~real) not in sets
        # No labelling and its mirror image are both present.
        assert all(_as_set(~f) not in sets for f in out)

    def test_unequal_group_sizes(self):
        real = np.array([True, True, False, False, False, False])
        _, n_available, out = _relabelings(real, None, 50, np.random.default_rng(0))
        assert n_available == math.comb(6, 2) - 1
        assert len(out) == 14
        assert all(f.sum() == 2 for f in out)
        assert _as_set(real) not in {_as_set(f) for f in out}

    def test_no_more_than_requested_and_reproducible(self):
        real = np.repeat([True, False], 5)
        _, n_available, first = _relabelings(real, None, 7, np.random.default_rng(3))
        _, _, second = _relabelings(real, None, 7, np.random.default_rng(3))
        assert n_available == math.comb(10, 5) // 2 - 1
        assert len(first) == 7
        assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    def test_whole_units_move_together(self):
        units = np.repeat(["a", "b", "c", "d", "e"], 3)
        real = np.isin(units, ["a", "b"])
        scheme, n_available, out = _relabelings(real, units, 50, np.random.default_rng(0))
        assert scheme == "units"
        assert n_available == math.comb(5, 2) - 1
        assert len(out) == 9
        for flags in out:
            per_unit = pd.Series(flags).groupby(units).nunique()
            assert (per_unit == 1).all()
            assert pd.Series(flags).groupby(units).first().sum() == 2

    def test_labels_swap_within_units(self):
        units = np.repeat(["a", "b", "c", "d"], 2)
        real = np.tile([True, False], 4)
        scheme, n_available, out = _relabelings(real, units, 50, np.random.default_rng(0))
        assert scheme == "within_units"
        assert n_available == 2**3 - 1
        assert len(out) == 7
        sets = {_as_set(f) for f in out}
        assert len(sets) == 7
        assert _as_set(real) not in sets
        assert _as_set(~real) not in sets
        for flags in out:
            # One treatment and one control sample in every unit, as before.
            assert (pd.Series(flags).groupby(units).sum() == 1).all()

    def test_units_of_both_kinds_are_refused(self):
        units = np.array(["a", "a", "b", "b", "c", "c"])
        real = np.array([True, False, True, True, False, False])
        with pytest.raises(ValueError, match="between units or within units"):
            _relabelings(real, units, 5, np.random.default_rng(0))

    def test_large_designs_are_sampled(self):
        real = np.repeat([True, False], 12)
        _, n_available, out = _relabelings(real, None, 25, np.random.default_rng(0))
        assert n_available == math.comb(24, 12) // 2 - 1
        assert len(out) == 25
        sets = {_as_set(f) for f in out}
        assert len(sets) == 25
        assert _as_set(real) not in sets
        assert _as_set(~real) not in sets
        assert all(f.sum() == 12 for f in out)

    def test_many_paired_units_are_sampled(self):
        units = np.repeat(np.arange(20), 2)
        real = np.tile([True, False], 20)
        _, n_available, out = _relabelings(real, units, 10, np.random.default_rng(0))
        assert n_available == 2**19 - 1
        assert len({_as_set(f) for f in out}) == 10

    def test_one_paired_unit_allows_nothing(self):
        units = np.array(["a", "a"])
        _, n_available, out = _relabelings(
            np.array([True, False]), units, 5, np.random.default_rng(0)
        )
        assert n_available == 0
        assert out == []


def _cohort(
    seed: int = 0,
    *,
    n_features: int = 800,
    n_patients: int = 6,
    samples_per_patient: int = 3,
    patient_sd: float = 0.0,
    effect: float = 0.0,
    missing: float = 0.2,
) -> ad.AnnData:
    """Two groups of patients, several samples each, optional patient effect."""
    rng = np.random.default_rng(seed)
    rows = [
        (group, f"{group}_p{p}", f"r{r}")
        for group in ("case", "ctrl")
        for p in range(n_patients)
        for r in range(samples_per_patient)
    ]
    obs = pd.DataFrame(rows, columns=["condition", "patient", "region"])
    obs.index = [f"s{i:03d}" for i in range(len(obs))]
    X = rng.normal(20.0, 1.5, size=n_features) + rng.normal(size=(len(obs), n_features)) * 0.5
    if patient_sd:
        shift = {p: rng.normal(size=n_features) * patient_sd for p in obs["patient"].unique()}
        X += np.stack([shift[p] for p in obs["patient"]])
    if effect:
        X[(obs["condition"] == "case").to_numpy(), :80] += effect
    if missing:
        X[rng.random(X.shape) < missing] = np.nan
    adata = ad.AnnData(X=np.nan_to_num(X), obs=obs)
    adata.var_names = [f"P{i:04d}|G{i}|S{i + 1}|M1" for i in range(n_features)]
    adata.layers[LAYER_INTENSITY_LOG2] = X
    return adata


class TestCalibrationCheck:
    def test_independent_samples_are_calibrated(self):
        adata = _cohort(samples_per_patient=1, n_patients=8)
        before = adata.layers[LAYER_INTENSITY_LOG2].copy()
        obs_columns = list(adata.obs.columns)
        out = calibration_check(
            adata, condition_column="condition", comparison=("case", "ctrl"), n_permutations=15
        )
        assert out.attrs["scheme"] == "samples"
        assert out.attrs["unit_column"] is None
        assert list(out.columns) == [
            "n_tested",
            "frac_p_below_0.05",
            "frac_p_below_0.01",
            "n_fdr_hits",
        ]
        assert len(out) == 15
        summary = out.attrs["summary"]
        assert summary["n_permutations"] == 15
        assert 0.03 < summary["mean_frac_p_below_0.05"] < 0.07
        assert summary["median_fdr_hits"] == 0
        # The caller's data are untouched.
        np.testing.assert_array_equal(adata.layers[LAYER_INTENSITY_LOG2], before)
        assert list(adata.obs.columns) == obs_columns

    def test_pseudo_replication_is_exposed_and_the_block_model_removes_it(self):
        adata = _cohort(seed=1, patient_sd=0.7)
        common = {
            "condition_column": "condition",
            "comparison": ("case", "ctrl"),
            "unit_column": "patient",
            "n_permutations": 10,
        }
        naive = calibration_check(adata, **common)
        assert naive.attrs["scheme"] == "units"
        assert naive.attrs["unit_column"] == "patient"
        assert naive.attrs["n_distinct_available"] == math.comb(12, 6) // 2 - 1
        # Samples of a patient tested as replicates: far more than 5 % of p < 0.05.
        assert naive.attrs["summary"]["mean_frac_p_below_0.05"] > 0.15
        assert naive.attrs["summary"]["share_with_fdr_hits"] > 0.5

        blocked = calibration_check(adata, block_column="patient", block_model="random", **common)
        assert blocked.attrs["scheme"] == "units"
        assert 0.02 < blocked.attrs["summary"]["mean_frac_p_below_0.05"] < 0.08
        assert blocked.attrs["summary"]["median_fdr_hits"] == 0

    def test_sample_relabelling_cannot_see_pseudo_replication(self):
        # Documented blind spot: without unit_column each patient is spread over both labels.
        adata = _cohort(seed=1, patient_sd=0.7)
        out = calibration_check(
            adata, condition_column="condition", comparison=("case", "ctrl"), n_permutations=8
        )
        assert out.attrs["scheme"] == "samples"
        assert out.attrs["summary"]["mean_frac_p_below_0.05"] < 0.08

    def test_unit_column_defaults_to_block_column(self):
        adata = _cohort(seed=2, patient_sd=0.5, n_features=300)
        out = calibration_check(
            adata,
            condition_column="condition",
            comparison=("case", "ctrl"),
            block_column="patient",
            block_model="random",
            n_permutations=4,
        )
        assert out.attrs["unit_column"] == "patient"
        assert out.attrs["scheme"] == "units"

    def test_paired_design_swaps_within_units(self):
        adata = _cohort(seed=3, patient_sd=0.7, samples_per_patient=2, n_features=400)
        # Region r1 vs r0 is measured in every patient: a paired comparison.
        out = calibration_check(
            adata,
            condition_column="region",
            comparison=("r1", "r0"),
            block_column="patient",
            n_permutations=10,
        )
        assert out.attrs["scheme"] == "within_units"
        assert out.attrs["n_distinct_available"] == 2**11 - 1
        assert 0.02 < out.attrs["summary"]["mean_frac_p_below_0.05"] < 0.09

    def test_real_labels_are_reported_next_to_the_permuted_ones(self):
        adata = _cohort(seed=4, samples_per_patient=1, n_patients=8, effect=2.0)
        out = calibration_check(
            adata, condition_column="condition", comparison=("case", "ctrl"), n_permutations=6
        )
        assert out.attrs["observed"]["n_fdr_hits"] >= 60
        assert out.attrs["summary"]["observed_fdr_hits"] == out.attrs["observed"]["n_fdr_hits"]
        assert out.attrs["fdr_threshold"] == 0.05

    def test_only_the_two_levels_are_used(self):
        adata = _cohort(seed=5, samples_per_patient=1, n_patients=6, n_features=200)
        extra = adata[adata.obs["condition"] == "ctrl"].copy()
        extra.obs["condition"] = "other"
        extra.obs_names = [f"x{i}" for i in range(extra.n_obs)]
        both = ad.concat([adata, extra])
        out = calibration_check(
            both, condition_column="condition", comparison=("case", "ctrl"), n_permutations=3
        )
        assert out.attrs["n_distinct_available"] == math.comb(12, 6) // 2 - 1

    def test_relabelings_that_cannot_be_fitted_are_skipped(self):
        adata = _cohort(seed=6, samples_per_patient=1, n_patients=3, n_features=200, missing=0.0)
        # A covariate that coincides with one of the nine relabelings of 3 vs 3.
        adata.obs["batch"] = ["b1", "b1", "b2", "b2", "b2", "b1"]
        out = calibration_check(
            adata,
            condition_column="condition",
            comparison=("case", "ctrl"),
            covariates=["batch"],
            n_permutations=50,
        )
        assert out.attrs["n_distinct_available"] == 9
        assert out.attrs["n_skipped"] == 1
        assert len(out) == 8

    def test_argument_errors(self):
        adata = _cohort(samples_per_patient=1, n_patients=3, n_features=50)
        kwargs = {"condition_column": "condition", "comparison": ("case", "ctrl")}
        with pytest.raises(ValueError, match="different levels"):
            calibration_check(adata, condition_column="condition", comparison=("case", "case"))
        with pytest.raises(KeyError, match="condition_column"):
            calibration_check(adata, condition_column="nope", comparison=("case", "ctrl"))
        with pytest.raises(KeyError, match="block_column"):
            calibration_check(adata, block_column="nope", **kwargs)
        with pytest.raises(KeyError, match="unit_column"):
            calibration_check(adata, unit_column="nope", **kwargs)
        with pytest.raises(ValueError, match="n_permutations"):
            calibration_check(adata, n_permutations=0, **kwargs)
        with pytest.raises(ValueError, match="not in adata.obs"):
            calibration_check(adata, condition_column="condition", comparison=("case", "zzz"))

    def test_design_without_alternative_labelling(self):
        adata = _cohort(samples_per_patient=2, n_patients=1, n_features=50, missing=0.0)
        with pytest.raises(ValueError, match="no relabeling"):
            calibration_check(
                adata,
                condition_column="condition",
                comparison=("case", "ctrl"),
                unit_column="patient",
            )
