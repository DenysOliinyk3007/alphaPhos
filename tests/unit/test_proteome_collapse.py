"""Tests for :func:`alphaphos.proteome.collapse_proteome` (precursor -> protein roll-up)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaphos.proteome import collapse_proteome

QUANT = "FG.MS2Quantity"


def _prec(rows: list[tuple[str, str, float]], genes: dict[str, str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["R.FileName", "PG.ProteinGroups", QUANT])
    if genes is not None:
        df["PG.Genes"] = df["PG.ProteinGroups"].map(genes)
    df.attrs["resolved_quant_column"] = QUANT
    return df


@pytest.fixture
def prec() -> pd.DataFrame:
    # sample s1: PG A has 4 precursors (1, 2, 4, 8) ; PG B has one (16)
    # sample s2: PG A has two (3, 5)               ; PG B absent
    return _prec(
        [
            ("s1", "A", 1.0),
            ("s1", "A", 2.0),
            ("s1", "A", 4.0),
            ("s1", "A", 8.0),
            ("s1", "B", 16.0),
            ("s2", "A", 3.0),
            ("s2", "A", 5.0),
        ],
        genes={"A": "GA", "B": "GB"},
    )


def _x(adata, sample: str, pg: str) -> float:
    return float(adata[sample, pg].X[0, 0])


class TestAggregation:
    def test_sum_is_log2_of_summed_precursors(self, prec):
        a = collapse_proteome(prec)
        assert a.shape == (2, 2)
        assert _x(a, "s1", "A") == pytest.approx(np.log2(15.0))
        assert _x(a, "s2", "A") == pytest.approx(np.log2(8.0))
        assert _x(a, "s1", "B") == pytest.approx(4.0)

    def test_median(self, prec):
        a = collapse_proteome(prec, aggregation_method="median")
        assert _x(a, "s1", "A") == pytest.approx(np.log2(3.0))  # median(1, 2, 4, 8)
        assert _x(a, "s2", "A") == pytest.approx(np.log2(4.0))  # median(3, 5)

    def test_top3_sums_the_three_most_intense(self, prec):
        a = collapse_proteome(prec, aggregation_method="top3")
        assert _x(a, "s1", "A") == pytest.approx(np.log2(14.0))  # 8 + 4 + 2
        assert _x(a, "s2", "A") == pytest.approx(np.log2(8.0))  # fewer than three -> sum all

    def test_absent_protein_in_a_sample_is_nan(self, prec):
        a = collapse_proteome(prec)
        assert np.isnan(_x(a, "s2", "B"))
        assert a.uns["alphaphos_proteome"]["stats"]["n_missing_cells"] == 1

    def test_non_positive_and_nan_precursors_are_excluded(self):
        df = _prec([("s1", "A", 4.0), ("s1", "A", 0.0), ("s1", "A", -3.0), ("s1", "A", np.nan)])
        a = collapse_proteome(df)
        assert _x(a, "s1", "A") == pytest.approx(2.0)
        assert a.uns["alphaphos_proteome"]["stats"]["n_precursor_rows_used_for_agg"] == 1

    def test_protein_with_only_invalid_quant_is_absent(self):
        df = _prec([("s1", "A", 4.0), ("s1", "B", 0.0)])
        a = collapse_proteome(df)
        assert a.var_names.tolist() == ["A"]

    def test_string_quantities_are_coerced(self):
        df = _prec([("s1", "A", 4.0)])
        df[QUANT] = ["4.0"]
        assert _x(collapse_proteome(df), "s1", "A") == pytest.approx(2.0)

    def test_x_equals_intensity_log2_layer(self, prec):
        a = collapse_proteome(prec)
        np.testing.assert_array_equal(a.X, a.layers["intensity_log2"])
        assert a.X is not a.layers["intensity_log2"]

    def test_input_dataframe_is_not_modified(self, prec):
        before = prec.copy()
        collapse_proteome(prec, aggregation_method="top3", min_precursors=2)
        pd.testing.assert_frame_equal(prec, before)
        assert prec.attrs["resolved_quant_column"] == QUANT


class TestVarAndObs:
    def test_var_carries_ids_and_genes(self, prec):
        a = collapse_proteome(prec)
        assert a.var.index.name == "PG_ProteinGroups"
        assert a.var["PG_ProteinGroups"].tolist() == a.var_names.tolist()
        assert a.var.loc["A", "PG_Genes"] == "GA"
        assert a.var.loc["B", "PG_Genes"] == "GB"

    def test_no_gene_column_when_input_has_none(self):
        a = collapse_proteome(_prec([("s1", "A", 2.0)]))
        assert "PG_Genes" not in a.var.columns

    def test_first_non_null_gene_is_kept_per_protein(self):
        df = _prec([("s1", "A", 2.0), ("s2", "A", 2.0)])
        df["PG.Genes"] = [None, "G_late"]
        a = collapse_proteome(df)
        assert a.var.loc["A", "PG_Genes"] == "G_late"

    def test_condition_df_joined_by_sample(self, prec):
        cond = pd.DataFrame({"sample": ["s2", "s1", "s9"], "condition": ["ctrl", "egf", "x"]})
        a = collapse_proteome(prec, condition_df=cond)
        assert a.obs.loc["s1", "condition"] == "egf"
        assert a.obs.loc["s2", "condition"] == "ctrl"
        assert "s9" not in a.obs_names
        stats = a.uns["alphaphos_proteome"]["stats"]
        assert stats["n_samples_matched_condition"] == 2
        assert stats["n_samples_unmatched_in_condition_df"] == 0
        assert stats["n_condition_rows_unmatched_in_report"] == 1

    def test_unmatched_report_samples_get_nan_condition(self, prec):
        cond = pd.DataFrame({"sample": ["s1"], "condition": ["egf"]})
        a = collapse_proteome(prec, condition_df=cond)
        assert pd.isna(a.obs.loc["s2", "condition"])
        assert a.uns["alphaphos_proteome"]["stats"]["n_samples_unmatched_in_condition_df"] == 1

    def test_condition_df_needs_sample_column(self, prec):
        with pytest.raises(ValueError, match="'sample' column"):
            collapse_proteome(prec, condition_df=pd.DataFrame({"name": ["s1"]}))


class TestProvenance:
    def test_audit_record(self, prec):
        prec.attrs["path"] = "report.parquet"
        prec.attrs["n_rows_final"] = 7
        a = collapse_proteome(prec, aggregation_method="median", min_precursors=None)
        rec = a.uns["alphaphos_proteome"]
        assert rec["reader"] == "long+collapse"
        assert rec["aggregation_method"] == "median"
        assert rec["quant_column"] == QUANT
        assert rec["source_path"] == "report.parquet"
        assert rec["stats"]["n_samples"] == 2
        assert rec["stats"]["n_proteins"] == 2
        assert rec["stats"]["n_precursor_rows_input"] == 7
        assert rec["stats"]["n_precursor_rows_used_for_agg"] == 7
        assert rec["stats"]["missing_frac"] == pytest.approx(0.25)

    def test_quant_column_argument_overrides_attrs(self, prec):
        prec["Other"] = prec[QUANT] * 2
        a = collapse_proteome(prec, quant_column="Other")
        assert a.uns["alphaphos_proteome"]["quant_column"] == "Other"
        assert _x(a, "s1", "B") == pytest.approx(5.0)  # log2(32)


class TestErrors:
    def test_no_quant_column_anywhere(self, prec):
        prec.attrs.clear()
        with pytest.raises(ValueError, match="no quant column provided"):
            collapse_proteome(prec)

    def test_missing_required_column(self, prec):
        with pytest.raises(ValueError, match="missing required column 'R.FileName'"):
            collapse_proteome(prec.drop(columns="R.FileName"))

    def test_quant_column_not_in_frame(self, prec):
        with pytest.raises(ValueError, match="missing required column 'nope'"):
            collapse_proteome(prec, quant_column="nope")

    def test_unknown_aggregation_method(self, prec):
        with pytest.raises(ValueError, match="aggregation_method must be one of"):
            collapse_proteome(prec, aggregation_method="mean")  # type: ignore[arg-type]


class TestMinPrecursors:
    def test_protein_below_threshold_in_every_sample_is_removed(self, prec):
        # B has a single precursor in s1 and none in s2; A has 4 and 2.
        a = collapse_proteome(prec, min_precursors=2)
        assert a.var_names.tolist() == ["A"]
        assert a.uns["alphaphos_proteome"]["min_precursors"] == 2

    def test_protein_meeting_threshold_in_all_samples_is_kept(self, prec):
        a = collapse_proteome(prec, min_precursors=1)
        assert sorted(a.var_names) == ["A", "B"]

    def test_only_valid_precursors_count_towards_threshold(self):
        df = _prec([("s1", "A", 5.0), ("s1", "A", 0.0), ("s1", "A", np.nan)])
        a = collapse_proteome(df, min_precursors=1)
        assert a.n_vars == 1
        assert collapse_proteome(df, min_precursors=2).n_vars == 0
