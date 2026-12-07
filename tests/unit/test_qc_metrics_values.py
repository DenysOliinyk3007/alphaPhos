"""Hand-computed value tests for the tidy-table functions in :mod:`alphaphos.qc.metrics`.

``test_qc.py`` checks shapes and invariants on a random AnnData; here every
expected number is derived by hand from a tiny matrix.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphaphos.qc.metrics import (
    compute_classI_comparison,
    compute_contaminant_breakdown,
    compute_imputation_summary,
    compute_localization_distribution,
    compute_missingness,
    compute_multiplicity_distribution,
    compute_n_classI_per_sample,
    compute_per_condition_cv_by_aa,
    compute_pipeline_waterfall,
    compute_replicate_correlation,
    compute_sample_dendrogram_order,
    compute_sty_ratio,
)

NAN = np.nan


@pytest.fixture
def adata() -> ad.AnnData:
    X = np.array(
        [
            [1.0, 2.0, NAN, 3.0, NAN],
            [1.0, NAN, 2.0, 3.0, 4.0],
            [2.0, 2.0, 2.0, NAN, NAN],
            [2.0, 2.0, NAN, 1.0, 4.0],
        ]
    )
    loc = np.array(
        [
            [0.9, 0.8, NAN, 0.5, NAN],
            [0.75, NAN, 0.7, 0.99, 0.1],
            [0.2, 0.3, 0.4, NAN, NAN],
            [0.8, 0.9, NAN, 0.95, 0.85],
        ]
    )
    a = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"condition": ["A", "A", "B", "B"]}, index=["s0", "s1", "s2", "s3"]),
        var=pd.DataFrame(
            {"site_aa": ["S", "S", "T", "Y", "S"], "multiplicity": [1, 1, 2, 3, 5]},
            index=[f"f{i}" for i in range(5)],
        ),
    )
    a.layers["localization"] = loc
    return a


class TestPipelineWaterfall:
    def test_drop_counts_and_percentages_per_stage(self):
        a = ad.AnnData(X=np.zeros((2, 7)))
        a.uns["source_attrs"] = {
            "n_rows_loaded": 1000,
            "n_rows_returned": 800,
            "n_rows_after_contaminant_filter": 790,
            "n_rows_after_top_n": 700,
        }
        w = compute_pipeline_waterfall(a)
        assert w["stage"].tolist() == [
            "loaded",
            "after_qvalue_and_decoys",
            "after_contaminants",
            "after_top_n_attribution",
            "after_collapse_to_sites",
        ]
        assert w["n_rows"].tolist() == [1000, 800, 790, 700, 7]
        assert w["dropped_from_prev"].tolist() == [0, 200, 10, 90, 0]
        assert w["pct_dropped_from_prev"].tolist() == [0.0, 20.0, 1.25, 11.39, 0.0]

    def test_absent_stage_is_skipped_and_drop_is_vs_last_present_stage(self):
        a = ad.AnnData(X=np.zeros((2, 3)))
        a.uns["source_attrs"] = {"n_rows_loaded": 1000, "n_rows_after_top_n": 500}
        w = compute_pipeline_waterfall(a)
        assert w["stage"].tolist() == [
            "loaded",
            "after_top_n_attribution",
            "after_collapse_to_sites",
        ]
        assert w["dropped_from_prev"].tolist() == [0, 500, 0]
        assert w["pct_dropped_from_prev"].tolist() == [0.0, 50.0, 0.0]

    def test_without_source_attrs_only_the_site_count_remains(self):
        w = compute_pipeline_waterfall(ad.AnnData(X=np.zeros((2, 9))))
        assert w["stage"].tolist() == ["after_collapse_to_sites"]
        assert w["n_rows"].tolist() == [9]


class TestStyRatio:
    def test_counts_and_percent_of_detected_sites(self, adata):
        df = compute_sty_ratio(adata)
        s0 = df[df["sample"] == "s0"].set_index("site_aa")
        # s0 detects f0 (S), f1 (S), f3 (Y)
        assert s0["n"].to_dict() == {"S": 2, "T": 0, "Y": 1}
        assert s0["pct"].to_dict() == {"S": 66.67, "T": 0.0, "Y": 33.33}
        s2 = df[df["sample"] == "s2"].set_index("site_aa")
        # s2 detects f0 (S), f1 (S), f2 (T)
        assert s2["n"].to_dict() == {"S": 2, "T": 1, "Y": 0}

    def test_sample_with_no_detections_gets_zero_percent_not_nan(self, adata):
        adata.X[0, :] = NAN
        df = compute_sty_ratio(adata)
        s0 = df[df["sample"] == "s0"]
        assert s0["n"].tolist() == [0, 0, 0]
        assert s0["pct"].tolist() == [0.0, 0.0, 0.0]

    def test_long_format_has_three_rows_per_sample(self, adata):
        df = compute_sty_ratio(adata)
        assert len(df) == 12
        assert df["sample"].tolist()[:3] == ["s0", "s0", "s0"]

    def test_without_site_aa_returns_empty_table_with_columns(self, adata):
        del adata.var["site_aa"]
        df = compute_sty_ratio(adata)
        assert df.empty
        assert list(df.columns) == ["sample", "site_aa", "n", "pct"]


class TestMultiplicity:
    def test_four_or_more_is_pooled_into_3plus(self, adata):
        df = compute_multiplicity_distribution(adata)
        s1 = df[df["sample"] == "s1"].set_index("multiplicity")
        # s1 detects f0 (1), f2 (2), f3 (3), f4 (5)
        assert s1["n"].to_dict() == {"1": 1, "2": 1, "3+": 2}
        assert s1["pct"].to_dict() == {"1": 25.0, "2": 25.0, "3+": 50.0}

    def test_non_numeric_multiplicity_is_ignored(self, adata):
        adata.var["multiplicity"] = ["1", "x", "2", "3", "5"]
        df = compute_multiplicity_distribution(adata)
        s1 = df[df["sample"] == "s1"].set_index("multiplicity")
        # f1 -> 'x' -> 0 and is not detected in s1 anyway; check s0 (f1 detected)
        s0 = df[df["sample"] == "s0"].set_index("multiplicity")
        assert s0["n"].to_dict() == {"1": 1, "2": 0, "3+": 1}
        assert s1["n"].to_dict() == {"1": 1, "2": 1, "3+": 2}

    def test_without_multiplicity_column_returns_empty_table(self, adata):
        del adata.var["multiplicity"]
        df = compute_multiplicity_distribution(adata)
        assert df.empty
        assert list(df.columns) == ["sample", "multiplicity", "n", "pct"]


class TestMissingness:
    def test_counts_and_percentages(self, adata):
        df = compute_missingness(adata)
        assert df["sample"].tolist() == ["s0", "s1", "s2", "s3"]
        assert df["n_missing"].tolist() == [2, 1, 2, 1]
        assert df["n_total"].tolist() == [5, 5, 5, 5]
        assert df["pct_missing"].tolist() == [40.0, 20.0, 40.0, 20.0]
        assert df["condition"].tolist() == ["A", "A", "B", "B"]

    def test_no_condition_column_when_obs_lacks_it(self, adata):
        del adata.obs["condition"]
        assert "condition" not in compute_missingness(adata).columns


class TestLocalization:
    def test_distribution_lists_every_observed_cell_once(self, adata):
        df = compute_localization_distribution(adata)
        assert len(df) == int((~np.isnan(adata.layers["localization"])).sum()) == 14
        assert df[df["sample"] == "s0"]["loc_prob"].tolist() == [0.9, 0.8, 0.5]

    def test_distribution_without_layer_is_empty(self, adata):
        del adata.layers["localization"]
        df = compute_localization_distribution(adata)
        assert df.empty
        assert list(df.columns) == ["sample", "loc_prob"]

    def test_n_classI_cutoff_is_inclusive(self, adata):
        df = compute_n_classI_per_sample(adata)
        assert df["n_classI"].tolist() == [2, 2, 0, 4]  # s1: 0.75 counts, 0.7 does not
        assert df["n_present"].tolist() == [3, 4, 3, 4]
        assert df["fraction_classI"].tolist() == [0.6667, 0.5, 0.0, 1.0]

    def test_n_classI_custom_cutoff(self, adata):
        df = compute_n_classI_per_sample(adata, classI_cutoff=0.9)
        assert df["n_classI"].tolist() == [1, 1, 0, 2]

    def test_n_classI_without_layer_is_empty(self, adata):
        del adata.layers["localization"]
        assert compute_n_classI_per_sample(adata).empty

    def test_classI_comparison_counts_cells_per_policy(self, adata):
        df = compute_classI_comparison(adata)
        counts = dict(zip(df["policy"], df["n_cells"], strict=True))
        # binary: 2 + 2 + 0 + 4 = 8 ; present in X: 3 + 4 + 3 + 4 = 14
        assert counts["per_cell_binary (loc >= cutoff)"] == 8
        assert counts["condition_aware (present in adata.X)"] == 14

    def test_classI_comparison_without_layer_has_only_condition_aware_row(self, adata):
        del adata.layers["localization"]
        df = compute_classI_comparison(adata)
        assert df["policy"].tolist() == ["condition_aware (present in adata.X)"]
        assert df["n_cells"].tolist() == [14]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
class TestCvByAa:
    @staticmethod
    def _cv_adata() -> ad.AnnData:
        # condition A: replicates a1, a2 ; condition B: b1, b2 ; condition C: single replicate
        X = np.array(
            [
                [1.0, 5.0, 1.0],
                [3.0, 5.0, NAN],
                [2.0, 6.0, 4.0],
                [2.0, 6.0, 4.0],
                [9.0, 9.0, 9.0],
            ]
        )
        return ad.AnnData(
            X=X,
            obs=pd.DataFrame(
                {"condition": ["A", "A", "B", "B", "C"]}, index=["a1", "a2", "b1", "b2", "c1"]
            ),
            var=pd.DataFrame({"site_aa": ["S", "T", "X"]}, index=["f0", "f1", "f2"]),
        )

    def test_cv_is_computed_in_linear_space(self):
        df = compute_per_condition_cv_by_aa(self._cv_adata())
        a_s = df[(df["condition"] == "A") & (df["site_aa"] == "S")]["cv"].iloc[0]
        lin = np.array([2.0, 8.0])
        assert a_s == pytest.approx(lin.std(ddof=1) / lin.mean())  # 0.8485

    def test_identical_replicates_give_zero_cv(self):
        df = compute_per_condition_cv_by_aa(self._cv_adata())
        b = df[df["condition"] == "B"].set_index("site_aa")["cv"]
        assert b["S"] == 0.0
        assert b["T"] == 0.0

    def test_non_sty_sites_single_replicate_conditions_and_undefined_cv_are_dropped(self):
        df = compute_per_condition_cv_by_aa(self._cv_adata())
        assert set(df["site_aa"]) == {"S", "T"}  # site_aa 'X' is skipped
        assert "C" not in set(df["condition"])  # one replicate -> no CV
        # f1 in A has two observed replicates -> present; nothing else is missing
        assert len(df) == 4

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_site_observed_in_a_single_replicate_has_no_cv(self):
        a = self._cv_adata()
        a.X[1, 0] = NAN  # site f0 now has one observation in condition A
        df = compute_per_condition_cv_by_aa(a)
        assert df[(df["condition"] == "A") & (df["site_aa"] == "S")].empty

    def test_missing_columns_give_empty_table(self):
        a = self._cv_adata()
        del a.obs["condition"]
        df = compute_per_condition_cv_by_aa(a)
        assert df.empty
        assert list(df.columns) == ["condition", "site_aa", "cv"]


class TestReplicateCorrelation:
    def test_matches_numpy_pearson(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(3, 15))
        a = ad.AnnData(X=X, obs=pd.DataFrame(index=["a", "b", "c"]))
        corr = compute_replicate_correlation(a)
        np.testing.assert_allclose(corr.to_numpy(), np.corrcoef(X), atol=1e-12)
        assert corr.index.tolist() == corr.columns.tolist() == ["a", "b", "c"]

    def test_uses_only_sites_observed_in_both_samples(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(2, 30))
        X[0, :5] = NAN
        a = ad.AnnData(X=X, obs=pd.DataFrame(index=["a", "b"]))
        r = compute_replicate_correlation(a).loc["a", "b"]
        assert r == pytest.approx(np.corrcoef(X[0, 5:], X[1, 5:])[0, 1])

    def test_diagonal_is_one(self):
        rng = np.random.default_rng(3)
        a = ad.AnnData(X=rng.normal(size=(4, 12)), obs=pd.DataFrame(index=list("abcd")))
        assert np.allclose(np.diag(compute_replicate_correlation(a).to_numpy()), 1.0)


class TestDendrogramOrder:
    def test_similar_samples_end_up_adjacent(self):
        rng = np.random.default_rng(0)
        base1, base2 = rng.normal(0, 5, 20), rng.normal(0, 5, 20)
        X = np.vstack([base1, base2, base1 + 0.01, base2 + 0.01])
        a = ad.AnnData(X=X, obs=pd.DataFrame(index=["p1", "q1", "p2", "q2"]))
        order = compute_sample_dendrogram_order(a)
        assert sorted(order) == ["p1", "p2", "q1", "q2"]
        pos = {s: i for i, s in enumerate(order)}
        assert abs(pos["p1"] - pos["p2"]) == 1
        assert abs(pos["q1"] - pos["q2"]) == 1

    def test_missing_values_do_not_break_the_ordering(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4, 10))
        X[1, 3] = NAN
        a = ad.AnnData(X=X, obs=pd.DataFrame(index=list("abcd")))
        assert sorted(compute_sample_dendrogram_order(a)) == list("abcd")

    def test_single_sample_keeps_its_name(self):
        a = ad.AnnData(X=np.ones((1, 3)), obs=pd.DataFrame(index=["only"]))
        assert compute_sample_dendrogram_order(a) == ["only"]


class TestContaminantBreakdown:
    def test_counts_rows_per_gene_for_pure_contaminant_groups_only(self):
        psm = pd.DataFrame(
            {
                "PG.ProteinGroups": [
                    "CON__A",
                    "CON__A",
                    "Cont_B",
                    "P12345",  # real protein
                    "CON__A;P12345",  # mixed group is not counted
                    "CON__C",
                ],
                "PG.Genes": ["KRT1", "KRT1", "ALB", "TP53", "KRT1", None],
            }
        )
        out = compute_contaminant_breakdown(psm)
        assert list(out.columns) == ["gene", "n_rows"]
        assert out.set_index("gene")["n_rows"].to_dict() == {"KRT1": 2, "ALB": 1, "(no_gene)": 1}
        assert out["gene"].iloc[0] == "KRT1"  # most frequent first

    def test_no_contaminants_gives_empty_table(self):
        psm = pd.DataFrame({"PG.ProteinGroups": ["P1"], "PG.Genes": ["G1"]})
        out = compute_contaminant_breakdown(psm)
        assert out.empty
        assert list(out.columns) == ["gene", "n_rows"]

    def test_missing_columns_give_empty_table(self):
        assert compute_contaminant_breakdown(pd.DataFrame({"PG.ProteinGroups": ["CON__A"]})).empty

    def test_only_top_fifteen_genes_are_reported(self):
        psm = pd.DataFrame(
            {
                "PG.ProteinGroups": [f"CON__{i}" for i in range(20)],
                "PG.Genes": [f"G{i}" for i in range(20)],
            }
        )
        assert len(compute_contaminant_breakdown(psm)) == 15

    def test_input_is_not_modified(self):
        psm = pd.DataFrame({"PG.ProteinGroups": ["CON__A"], "PG.Genes": ["KRT1"]})
        before = psm.copy()
        compute_contaminant_breakdown(psm)
        pd.testing.assert_frame_equal(psm, before)


class TestImputationSummary:
    def test_counts_cells_per_sample_and_strategy(self):
        audit = pd.DataFrame(
            {
                "sample_idx": [0, 0, 0, 1],
                "site_idx": [1, 2, 3, 1],
                "strategy": ["MAR_KNN", "MAR_KNN", "MNAR_Gaussian", "MAR_KNN"],
            }
        )
        out = compute_imputation_summary(audit)
        assert list(out.columns) == ["sample_idx", "strategy", "n"]
        assert out.to_dict("records") == [
            {"sample_idx": 0, "strategy": "MAR_KNN", "n": 2},
            {"sample_idx": 0, "strategy": "MNAR_Gaussian", "n": 1},
            {"sample_idx": 1, "strategy": "MAR_KNN", "n": 1},
        ]

    @pytest.mark.parametrize(
        "audit", [None, pd.DataFrame(columns=["sample_idx", "site_idx", "strategy"])]
    )
    def test_empty_or_missing_audit_gives_empty_table(self, audit):
        out = compute_imputation_summary(audit)
        assert out.empty
        assert list(out.columns) == ["sample_idx", "strategy", "n"]
