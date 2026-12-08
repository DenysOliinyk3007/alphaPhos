"""The calibration benchmark in ``docs/benchmark`` runs.

The calibration numbers of the documentation come from that script. These
tests run each of its three experiments on a small problem, so that a change
of the package API cannot break it silently. They check that the script
works, not the numbers it gives.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "docs" / "benchmark" / "calibration_benchmark.py"


@pytest.fixture(scope="module")
def bench():
    if not SCRIPT.exists():
        pytest.skip("docs/benchmark is not part of this installation")
    spec = importlib.util.spec_from_file_location("calibration_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSimulatedSites:
    def test_shape_missing_values_and_true_effects(self, bench):
        # Given a simulation with 10 % changed sites
        rng = np.random.default_rng(0)
        # When the data set is drawn
        Y, obs, truth = bench.simulate_sites(
            rng, n_per_group=4, n_features=500, mnar=True, mcar=0.10, effect_frac=0.10
        )
        # Then it has two groups, missing values and the requested number of effects
        assert Y.shape == (8, 500)
        assert obs["condition"].value_counts().to_dict() == {"ctrl": 4, "trt": 4}
        assert 0.15 < np.isnan(Y).mean() < 0.6
        assert truth.sum() == 50

    def test_higher_detection_limit_costs_the_treatment_group_more_values(self, bench):
        # Given the same seed with and without a shifted detection limit
        def missing_per_group(shift):
            Y, obs, _ = bench.simulate_sites(
                np.random.default_rng(1),
                n_per_group=6,
                n_features=3000,
                mnar=True,
                mcar=0.0,
                mnar_shift=shift,
            )
            treated = (obs["condition"] == "trt").to_numpy()
            return np.isnan(Y[treated]).mean(), np.isnan(Y[~treated]).mean()

        # When the limit of the treatment group is one log2 unit higher
        same_trt, same_ctrl = missing_per_group(0.0)
        shifted_trt, shifted_ctrl = missing_per_group(1.0)
        # Then only that group loses more values
        assert abs(same_trt - same_ctrl) < 0.02
        assert shifted_trt > shifted_ctrl + 0.05
        assert shifted_ctrl == pytest.approx(same_ctrl, abs=1e-12)

    def test_every_analysis_returns_a_table_over_all_features(self, bench):
        # Given one small data set
        Y, obs, _ = bench.simulate_sites(
            np.random.default_rng(2), n_per_group=4, n_features=400, mnar=True, mcar=0.10
        )
        # When all analyses of the benchmark are run
        tables = bench.de_methods(Y, obs)
        # Then each one gives p-values and FDR for the features, in the order of the matrix
        assert {
            "observed_min2",
            "impute_hybrid_70any",
            "impute_knn_70any",
            "observed_only_hybrid",
            "observed_only_None",
        } <= set(tables)
        for name, table in tables.items():
            assert len(table) == 400, name
            assert {"p_value", "fdr"} <= set(table.columns), name
            assert table["p_value"].notna().sum() > 20, name

    def test_scenarios_are_valid_arguments_of_the_simulation(self, bench):
        for name, spec in bench.DE_SCENARIOS.items():
            small = {**spec, "n_per_group": min(spec["n_per_group"], 3)}
            Y, _, _ = bench.simulate_sites(np.random.default_rng(3), n_features=50, **small)
            assert Y.shape == (2 * small["n_per_group"], 50), name


class TestSimulatedKinases:
    def test_the_kinase_test_per_data_set(self, bench):
        # Given a small experiment with correlated substrate sets
        adata, network = bench.simulate_kinases(0, n_per_group=4, n_sites=700, n_kinases=8)
        assert set(network.columns) == {"source", "target", "weight"}
        # When the kinase test of the benchmark is run
        tables = bench._kinase_tables(
            adata, network, condition_column="cond", contrast=("case", "ctrl")
        )
        # Then the plain test is reported
        for name, p_col, q_col in bench.KINASE_TESTS:
            assert {"kinase", p_col, q_col} <= set(tables[name].columns), name
            assert tables[name][p_col].between(0, 1).all(), name


class TestHalfSplits:
    @pytest.mark.parametrize(("n_units", "expected"), [(4, 3), (6, 10), (8, 35), (5, 10)])
    def test_number_of_distinct_splits(self, bench, n_units, expected):
        units = [f"u{i}" for i in range(n_units)]
        splits = bench.half_splits(units, None, np.random.default_rng(0))
        assert len(splits) == expected
        # a split and its complement are the same comparison
        as_sets = {frozenset(s) for s in splits}
        assert len(as_sets) == expected
        if n_units % 2 == 0:
            assert not any(frozenset(units) - s in as_sets for s in as_sets)

    def test_max_splits_takes_a_reproducible_sample(self, bench):
        units = [f"u{i}" for i in range(8)]
        first = bench.half_splits(units, 12, np.random.default_rng(0))
        again = bench.half_splits(units, 12, np.random.default_rng(0))
        assert len(first) == 12
        assert first == again


class TestNullSplits:
    @staticmethod
    def _cohort(path: Path) -> None:
        """Two disease groups, six patients each, two tissue regions per patient."""
        rng = np.random.default_rng(5)
        rows = [
            {"disease": disease, "patient": f"{disease}_{p}", "region": region}
            for disease in ("A", "B")
            for p in range(6)
            for region in ("r1", "r2")
        ]
        obs = pd.DataFrame(rows, index=[f"s{i}" for i in range(len(rows))])
        n_features = 300
        patient_effect = {
            p: rng.normal(scale=0.4, size=n_features) for p in obs["patient"].unique()
        }
        Y = rng.normal(20.0, 1.5, size=n_features) + rng.normal(
            scale=0.4, size=(len(obs), n_features)
        )
        Y += np.stack([patient_effect[p] for p in obs["patient"]])
        Y[rng.random(Y.shape) < 0.2] = np.nan
        adata = ad.AnnData(X=np.nan_to_num(Y), obs=obs)
        adata.var_names = [f"P{i:05d}|G{i}|S{i + 1}|M1" for i in range(n_features)]
        adata.layers["intensity_log2"] = Y
        adata.write_h5ad(path)

    @pytest.mark.parametrize("covariate", [["region"], None])
    def test_cohort_mode_writes_the_summary(self, bench, tmp_path, covariate):
        # Given a cohort file with several samples per patient
        cohort = tmp_path / "cohort.h5ad"
        out = tmp_path / "out.json"
        self._cohort(cohort)
        args = argparse.Namespace(
            h5ad=str(cohort),
            out=str(out),
            group_column="disease",
            unit_column="patient",
            covariate=covariate,
            levels=None,
            max_splits=2,
            network=None,
        )
        # When the null comparisons are run
        bench.run_null_splits(args)
        # Then every analysis is summarised over 2 splits of each of the 2 levels
        result = json.loads(out.read_text())
        assert len(result["splits"]) == 4
        assert {
            "samples_independent",
            "random_block",
            "samples_independent_imputed_dense",
            "one_value_per_unit",
            "random_block_dense",
        } <= set(result["summary"])
        for name, summary in result["summary"].items():
            assert 0.0 <= summary["fpr@0.05"] <= 1.0, name
            assert summary["n_tested_per_split"] > 50, name
        correlations = [row["block_correlation"] for row in result["splits"]]
        assert all(0.0 < c < 1.0 for c in correlations)


class TestMeaNull:
    def test_every_variant_on_one_table(self, bench):
        # Given a result table and the motif windows of its sites
        pytest.importorskip("kinase_library")
        rng = np.random.default_rng(3)
        aa = list("ACDEFGHIKLMNPQRSTVWY")
        n = 300
        keys = [f"P{i:05d}|G{i}|S{i + 1}|M1" for i in range(n)]
        windows = pd.Series(
            {
                key: "_" + "".join(rng.choice(aa, 7)) + "*S*" + "".join(rng.choice(aa, 7)) + "_"
                for key in keys
            }
        )
        table = pd.DataFrame(
            {"log2fc": rng.normal(size=n), "t_stat": rng.normal(size=n)}, index=keys
        )
        # When the MEA variants of the benchmark are run
        tables = bench._mea_tables(table, windows, permutation_num=20, threads=1)
        # Then each reports a p-value and an FDR per Ser/Thr kinase
        assert set(tables) == {name for name, _ in bench.MEA_TESTS}
        for name, res in tables.items():
            assert len(res) > 100, name
            assert res["p_value"].dropna().between(0, 1).all(), name
