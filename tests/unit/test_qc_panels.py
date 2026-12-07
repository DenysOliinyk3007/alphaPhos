"""Tests for the Plotly QC panel builders in :mod:`alphaphos.qc.panels`.

Only figure data and layout are inspected; nothing is rendered or written.
Metric tables are built by hand so that expected bars, colours and titles can
be derived without calling the compute functions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

from alphaphos.qc import panels
from alphaphos.qc._palettes import (
    QC_FLAG_COLOUR,
    QC_NEUTRAL_COLOUR,
    QC_REFERENCE_LINE_GREY,
)


def _indexed(rows: dict[str, list], index: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows, index=pd.Index(index, name="sample"))
    return df


def _counts_df(with_order: bool = True) -> pd.DataFrame:
    # Deliberately NOT in alphabetical order, to test the sorting.
    df = _indexed(
        {
            "n_psms": [900, 1000, 100],
            "n_unique_precursors": [90, 100, 10],
            "n_unique_proteins": [30, 33, 5],
            "depth_z_score": [-0.2, 0.0, -9.0],
            "is_flagged": [False, False, True],
        },
        ["run_b", "run_a", "run_c"],
    )
    if with_order:
        df["injection_order"] = [3.0, 1.0, 2.0]
    df.attrs["provenance"] = {"cohort_median_unique_precursors": 90.0}
    return df


def _contam_df(with_order: bool = True) -> pd.DataFrame:
    df = _indexed(
        {
            "contaminant_fraction": [0.02, 0.30, 0.05],
            "contaminant_intensity": [2.0, 30.0, 5.0],
            "total_intensity": [100.0, 100.0, 100.0],
            "n_contaminant_precursors": [2, 30, 5],
            "n_total_precursors": [100, 100, 100],
            "is_flagged": [False, True, False],
        },
        ["s2", "s3", "s1"],
    )
    if with_order:
        df["injection_order"] = [2.0, 3.0, 1.0]
    df.attrs["provenance"] = {"cohort_median_fraction": 0.05}
    return df


def _tic_df(with_order: bool = True) -> pd.DataFrame:
    df = _indexed(
        {
            "total_intensity": [2.0**30, 2.0**31, 2.0**20],
            "log2_total_intensity": [30.0, 31.0, 20.0],
            "median_precursor_intensity": [1e5, 1e5, 1e3],
            "n_precursors_with_intensity": [100, 110, 90],
            "tic_z_score": [-0.5, 0.0, -8.0],
            "is_flagged": [False, False, True],
        },
        ["b", "a", "c"],
    )
    if with_order:
        df["injection_order"] = [2.0, 1.0, 3.0]
    df.attrs["provenance"] = {"cohort_median_log2_total_intensity": 30.0}
    return df


def _drift_df(with_order: bool = True, spearman_p: float = 0.001) -> pd.DataFrame:
    df = _indexed(
        {
            "median_offset": [0.1, -0.2, 2.5, 0.0],
            "iqr_offset": [0.1, 0.1, 0.2, 0.1],
            "gradient_slope": [0.0, 0.0, 0.01, 0.0],
            "n_shared_precursors": [50, 50, 50, 50],
            "is_flagged": [False, False, True, False],
        },
        ["r1", "r2", "r3", "r4"],
    )
    if with_order:
        df["injection_order"] = [1.0, 2.0, 3.0, 4.0]
    df.attrs["provenance"] = {
        "spearman_r_order_vs_offset": 0.5,
        "spearman_p_value": spearman_p,
        "pearson_r_order_vs_offset": 0.25,
    }
    return df


def _hline_ys(fig) -> list[float]:
    return sorted(s.y0 for s in fig.layout.shapes if s.type == "line")


class TestResolveSampleLabels:
    index = pd.Index(["a", "b", "c"])

    def test_none_returns_none(self):
        assert panels._resolve_sample_labels(None, self.index) is None

    def test_dict_maps_and_keeps_unmapped_names(self):
        out = panels._resolve_sample_labels({"a": "ctrl", "b": "egf"}, self.index)
        assert out == ["ctrl", "egf", "c"]

    def test_series_is_mapped_by_sample_name(self):
        out = panels._resolve_sample_labels(pd.Series({"c": "x"}), self.index)
        assert out == ["a", "b", "x"]

    def test_dataframe_uses_condition_column(self):
        meta = pd.DataFrame({"sample": ["a", "b"], "condition": ["ctrl", "egf"]})
        out = panels._resolve_sample_labels(meta, self.index)
        assert out == ["ctrl", "egf", "c"]

    def test_dataframe_custom_condition_column(self):
        meta = pd.DataFrame({"sample": ["a"], "group": ["G1"]})
        out = panels._resolve_sample_labels(meta, self.index, condition_column="group")
        assert out == ["G1", "b", "c"]

    def test_dataframe_without_sample_column_raises(self):
        with pytest.raises(ValueError, match="'sample' column"):
            panels._resolve_sample_labels(pd.DataFrame({"condition": ["x"]}), self.index)

    def test_dataframe_without_condition_column_raises(self):
        with pytest.raises(ValueError, match="missing condition column 'condition'"):
            panels._resolve_sample_labels(pd.DataFrame({"sample": ["a"]}), self.index)


class TestPsmCountsSummary:
    def test_bars_are_alphabetical_with_matching_values(self):
        fig = panels.panel_psm_counts_summary(counts_df=_counts_df())
        bar = fig.data[0]
        assert list(bar.x) == ["run_a", "run_b", "run_c"]
        assert list(bar.y) == [100, 90, 10]

    def test_flagged_sample_gets_flag_colour(self):
        fig = panels.panel_psm_counts_summary(counts_df=_counts_df())
        assert list(fig.data[0].marker.color) == [
            QC_NEUTRAL_COLOUR,
            QC_NEUTRAL_COLOUR,
            QC_FLAG_COLOUR,
        ]

    def test_metric_selects_the_plotted_column(self):
        fig = panels.panel_psm_counts_summary(counts_df=_counts_df(), metric="n_psms")
        assert list(fig.data[0].y) == [1000, 900, 100]
        assert fig.layout.yaxis.title.text == "n psms"

    def test_unknown_metric_lists_available_count_columns(self):
        with pytest.raises(KeyError, match="n_psms"):
            panels.panel_psm_counts_summary(counts_df=_counts_df(), metric="bogus")

    def test_cohort_median_line_only_for_precursor_metric(self):
        with_line = panels.panel_psm_counts_summary(counts_df=_counts_df())
        without = panels.panel_psm_counts_summary(counts_df=_counts_df(), metric="n_psms")
        assert _hline_ys(with_line) == [90.0]
        assert "cohort median = 90" in with_line.layout.annotations[0].text
        assert _hline_ys(without) == []

    def test_title_counts_samples_and_flags(self):
        fig = panels.panel_psm_counts_summary(counts_df=_counts_df())
        assert "3 samples, 1 flagged" in fig.layout.title.text

    def test_sample_labels_become_tick_text(self):
        fig = panels.panel_psm_counts_summary(
            counts_df=_counts_df(), sample_labels={"run_a": "ctrl", "run_b": "egf"}
        )
        assert list(fig.layout.xaxis.tickvals) == ["run_a", "run_b", "run_c"]
        assert list(fig.layout.xaxis.ticktext) == ["ctrl", "egf", "run_c"]
        assert fig.layout.xaxis.title.text == "condition"

    def test_without_labels_axis_title_is_sample(self):
        fig = panels.panel_psm_counts_summary(counts_df=_counts_df())
        assert fig.layout.xaxis.title.text == "sample"

    def test_size_arguments_reach_layout(self):
        fig = panels.panel_psm_counts_summary(counts_df=_counts_df(), width=500, height=250)
        assert (fig.layout.width, fig.layout.height) == (500, 250)

    def test_input_table_is_not_modified(self):
        df = _counts_df()
        before = df.copy()
        panels.panel_psm_counts_summary(counts_df=df)
        pd.testing.assert_frame_equal(df, before)

    def test_requires_counts_df_or_psm_df(self):
        with pytest.raises(ValueError, match="either counts_df"):
            panels.panel_psm_counts_summary()

    def test_psm_df_path_computes_counts(self):
        psm = pd.DataFrame(
            {
                "R.FileName": ["a", "a", "a", "b", "b"],
                "EG.PrecursorId": ["p1", "p1", "p2", "p1", "p3"],
                "PG.ProteinGroups": ["P1", "P1", "P2", "P1", "P3"],
            }
        )
        fig = panels.panel_psm_counts_summary(psm)
        # unique precursors: a -> {p1, p2} = 2 ; b -> {p1, p3} = 2
        assert list(fig.data[0].x) == ["a", "b"]
        assert list(fig.data[0].y) == [2, 2]


class TestPsmCountsByOrder:
    def test_bars_follow_injection_order(self):
        fig = panels.panel_psm_counts_by_order(counts_df=_counts_df())
        bar = fig.data[0]
        assert list(bar.x) == [1.0, 2.0, 3.0]
        assert list(bar.y) == [100, 10, 90]  # run_a, run_c, run_b

    def test_flag_colours_follow_the_reordering(self):
        fig = panels.panel_psm_counts_by_order(counts_df=_counts_df())
        assert list(fig.data[0].marker.color) == [
            QC_NEUTRAL_COLOUR,
            QC_FLAG_COLOUR,
            QC_NEUTRAL_COLOUR,
        ]

    def test_missing_injection_order_column_raises(self):
        with pytest.raises(ValueError, match="needs injection_order"):
            panels.panel_psm_counts_by_order(counts_df=_counts_df(with_order=False))

    def test_all_nan_injection_order_raises(self):
        df = _counts_df()
        df["injection_order"] = np.nan
        with pytest.raises(ValueError, match="needs injection_order"):
            panels.panel_psm_counts_by_order(counts_df=df)

    def test_samples_without_injection_order_are_dropped(self):
        df = _counts_df()
        df.loc["run_c", "injection_order"] = np.nan
        fig = panels.panel_psm_counts_by_order(counts_df=df)
        assert list(fig.data[0].x) == [1.0, 3.0]
        assert "2 samples" in fig.layout.title.text

    def test_hover_mentions_condition_when_labels_given(self):
        fig = panels.panel_psm_counts_by_order(
            counts_df=_counts_df(), sample_labels={"run_a": "ctrl"}
        )
        assert "condition: ctrl" in fig.data[0].hovertext[0]

    def test_unknown_metric_raises(self):
        with pytest.raises(KeyError, match="metric='nope'"):
            panels.panel_psm_counts_by_order(counts_df=_counts_df(), metric="nope")


class TestContaminantFraction:
    def test_summary_bars_and_flag_colours(self):
        fig = panels.panel_contaminant_fraction_summary(contam_df=_contam_df())
        bar = fig.data[0]
        assert list(bar.x) == ["s1", "s2", "s3"]
        assert list(bar.y) == [0.05, 0.02, 0.30]
        assert list(bar.marker.color) == [QC_NEUTRAL_COLOUR, QC_NEUTRAL_COLOUR, QC_FLAG_COLOUR]

    def test_summary_threshold_line_uses_argument(self):
        fig = panels.panel_contaminant_fraction_summary(
            contam_df=_contam_df(), flag_fraction_threshold=0.25
        )
        assert _hline_ys(fig) == [0.25]
        assert fig.layout.shapes[0].line.color == QC_REFERENCE_LINE_GREY
        assert "flag threshold = 0.25" in fig.layout.annotations[0].text

    def test_summary_cohort_median_annotated(self):
        fig = panels.panel_contaminant_fraction_summary(contam_df=_contam_df())
        texts = [a.text for a in fig.layout.annotations]
        assert "cohort median = 0.050" in texts

    def test_summary_without_median_provenance_has_no_median_annotation(self):
        df = _contam_df()
        df.attrs = {}
        fig = panels.panel_contaminant_fraction_summary(contam_df=df)
        assert not any("cohort median" in a.text for a in fig.layout.annotations)

    def test_summary_requires_a_source(self):
        with pytest.raises(ValueError, match="either contam_df"):
            panels.panel_contaminant_fraction_summary()

    def test_by_order_sorted_by_injection_order(self):
        fig = panels.panel_contaminant_fraction_by_order(contam_df=_contam_df())
        assert list(fig.data[0].x) == [1.0, 2.0, 3.0]
        assert list(fig.data[0].y) == [0.05, 0.02, 0.30]

    def test_by_order_without_order_raises(self):
        with pytest.raises(ValueError, match="needs injection_order"):
            panels.panel_contaminant_fraction_by_order(contam_df=_contam_df(with_order=False))

    def test_by_order_requires_a_source(self):
        with pytest.raises(ValueError, match="either contam_df"):
            panels.panel_contaminant_fraction_by_order()


class TestRunTic:
    def test_summary_plots_log2_total_intensity(self):
        fig = panels.panel_run_tic_summary(tic_df=_tic_df())
        assert list(fig.data[0].x) == ["a", "b", "c"]
        assert list(fig.data[0].y) == [31.0, 30.0, 20.0]
        assert list(fig.data[0].marker.color)[2] == QC_FLAG_COLOUR

    def test_summary_median_reference_line(self):
        fig = panels.panel_run_tic_summary(tic_df=_tic_df())
        assert _hline_ys(fig) == [30.0]
        assert "cohort log2 median = 30.00" in fig.layout.annotations[0].text

    def test_summary_without_provenance_draws_no_reference_line(self):
        df = _tic_df()
        df.attrs = {}
        assert _hline_ys(panels.panel_run_tic_summary(tic_df=df)) == []

    def test_summary_requires_a_source(self):
        with pytest.raises(ValueError, match="either tic_df"):
            panels.panel_run_tic_summary()

    def test_by_order_sorted_by_injection_order(self):
        fig = panels.panel_run_tic_by_order(tic_df=_tic_df())
        assert list(fig.data[0].x) == [1.0, 2.0, 3.0]
        assert list(fig.data[0].y) == [31.0, 30.0, 20.0]

    def test_by_order_without_order_raises(self):
        with pytest.raises(ValueError, match="needs injection_order"):
            panels.panel_run_tic_by_order(tic_df=_tic_df(with_order=False))

    def test_by_order_requires_a_source(self):
        with pytest.raises(ValueError, match="either tic_df"):
            panels.panel_run_tic_by_order()


class TestRetentionTimeDrift:
    def test_summary_points_and_flag_colours(self):
        fig = panels.panel_retention_time_drift_summary(drift_df=_drift_df())
        trace = fig.data[0]
        assert list(trace.x) == ["r1", "r2", "r3", "r4"]
        assert list(trace.y) == [0.1, -0.2, 2.5, 0.0]
        assert trace.marker.color[2] == QC_FLAG_COLOUR
        assert trace.mode == "markers"

    def test_summary_reference_lines_at_zero_and_plus_minus_threshold(self):
        fig = panels.panel_retention_time_drift_summary(
            drift_df=_drift_df(), offset_flag_threshold=1.5
        )
        assert _hline_ys(fig) == [-1.5, 0.0, 1.5]

    def test_summary_requires_a_source(self):
        with pytest.raises(ValueError, match="either drift_df"):
            panels.panel_retention_time_drift_summary()

    def test_by_order_adds_fit_line_when_spearman_significant(self):
        # offsets are not exactly linear, so compare against numpy's own fit
        df = _drift_df(spearman_p=0.001)
        fig = panels.panel_retention_time_drift_by_order(drift_df=df)
        assert len(fig.data) == 2
        slope, intercept = np.polyfit([1, 2, 3, 4], [0.1, -0.2, 2.5, 0.0], 1)
        fit = fig.data[1]
        assert list(fit.x) == [1.0, 4.0]
        assert np.allclose(fit.y, [slope + intercept, 4 * slope + intercept])

    def test_by_order_no_fit_line_when_spearman_not_significant(self):
        fig = panels.panel_retention_time_drift_by_order(drift_df=_drift_df(spearman_p=0.2))
        assert len(fig.data) == 1

    def test_by_order_annotates_correlations(self):
        fig = panels.panel_retention_time_drift_by_order(drift_df=_drift_df())
        text = fig.layout.annotations[0].text
        assert "+0.500" in text
        assert "p = 1.00e-03" in text
        assert "Pearson r = +0.250" in text

    def test_by_order_sorted_by_injection_order(self):
        df = _drift_df()
        df["injection_order"] = [4.0, 3.0, 2.0, 1.0]
        fig = panels.panel_retention_time_drift_by_order(drift_df=df)
        assert list(fig.data[0].x) == [1.0, 2.0, 3.0, 4.0]
        assert list(fig.data[0].y) == [0.0, 2.5, -0.2, 0.1]

    def test_by_order_without_order_raises(self):
        with pytest.raises(ValueError, match="needs injection_order"):
            panels.panel_retention_time_drift_by_order(drift_df=_drift_df(with_order=False))

    def test_by_order_requires_a_source(self):
        with pytest.raises(ValueError, match="either drift_df"):
            panels.panel_retention_time_drift_by_order()
