"""Tests for the ``quantification_normalization`` collapse setting.

Spectronaut and DIA-NN write a raw and a normalised quantity column for the
same signal.  ``quantification_normalization`` selects the kind:

- ``None`` (default): the normalised column; one ``UserWarning`` per call when
  the raw column differs from it.
- ``"raw"`` / ``"normalized"``: only columns of that kind; raise when the
  report has none (no fallback to the other kind).

Both :func:`alphaphos.collapse_sites` and :func:`alphaphos.collapse_precursors`
share the selection (``_collapse/shared.py``), so each case runs on both.
DIA-NN goes through ``collapse_sites`` only: ``collapse_precursors`` is
Spectronaut-only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import alphaphos as ap
from alphaphos.io.schemas import resolve_quant_column
from alphaphos.preprocess._collapse.shared import compare_raw_normalized
from tests.unit.test_collapse_end_to_end import _make_synthetic_conditions
from tests.unit.test_collapse_end_to_end import _make_synthetic_psm as _make_sites_psm
from tests.unit.test_collapse_precursors import _make_synthetic_psm as _make_precursor_psm

# Per-run factor normalised / raw.  Different per run, so the raw and the
# normalised matrices differ after the collapse.
_RUN_FACTOR = {"ctrl_1": 1.25, "ctrl_2": 0.8, "trt_1": 1.1, "trt_2": 0.9}

_DIFFER_MSG = "their values differ"

_LEVEL_COLUMNS = {
    "MS2": ("FG.MS2RawQuantity", "FG.MS2Quantity"),
    "MS1": ("FG.MS1RawQuantity", "FG.MS1Quantity"),
}


def _add_sn_columns(df: pd.DataFrame, level: str, *, normalised: bool = True) -> pd.DataFrame:
    """Add the raw and the normalised Spectronaut column of ``level``.

    ``normalised=False``: both columns are equal (normalisation off in the
    search).
    """
    raw_col, norm_col = _LEVEL_COLUMNS[level]
    df = df.copy()
    raw = df["EG.TotalQuantity (Settings)"].astype(float) * 3.0
    df[raw_col] = raw
    factor = df["R.FileName"].map(_RUN_FACTOR) if normalised else 1.0
    df[norm_col] = raw * factor
    return df


def _collapse(kind: str, df: pd.DataFrame, advanced: dict) -> object:
    if kind == "sites":
        return ap.collapse_sites(
            df,
            condition_df=_make_synthetic_conditions(),
            advanced={"localization_strategy": "per_run", **advanced},
        )
    return ap.collapse_precursors(df, advanced=advanced)


def _psm(kind: str) -> pd.DataFrame:
    return _make_sites_psm() if kind == "sites" else _make_precursor_psm()


def _differ_warnings(record) -> list:
    return [
        w for w in record if issubclass(w.category, UserWarning) and _DIFFER_MSG in str(w.message)
    ]


def _assert_same_matrix(a, b) -> None:
    assert list(a.var_names) == list(b.var_names)
    assert list(a.obs_names) == list(b.obs_names)
    np.testing.assert_array_equal(np.asarray(a.X), np.asarray(b.X))


KINDS = ["sites", "precursors"]
LEVELS = ["MS2", "MS1"]


# ---------------------------------------------------------------------------
# Spectronaut, MS2 and MS1, both collapse functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("level", LEVELS)
class TestSpectronaut:
    def test_raw_equals_drop_column_workaround(self, kind, level):
        # Given a report with both columns, and the old workaround: drop the
        # normalised column so that only the raw column is left.
        df = _add_sn_columns(_psm(kind), level)
        raw_col, norm_col = _LEVEL_COLUMNS[level]
        # When the raw setting and the workaround run
        raw = _collapse(
            kind, df, {"quantification_level": level, "quantification_normalization": "raw"}
        )
        with pytest.warns(UserWarning, match="no normalised quantity column"):
            workaround = _collapse(
                kind, df.drop(columns=[norm_col]), {"quantification_level": level}
            )
        # Then the matrices are identical and the raw column was used
        _assert_same_matrix(raw, workaround)
        stats = raw.uns["alphaphos"]["stats"]
        assert stats["quantification_column_used"] == raw_col
        assert stats["quantification_column_kind"] == "raw"
        assert stats["quantification_level_used"] == level

    def test_raw_without_raw_column_raises(self, kind, level):
        # Given a report with only the normalised column
        raw_col, _ = _LEVEL_COLUMNS[level]
        df = _add_sn_columns(_psm(kind), level).drop(columns=[raw_col])
        # When / Then "raw" raises and does not use the normalised column
        with pytest.raises(ValueError, match="No raw quantification column"):
            _collapse(
                kind, df, {"quantification_level": level, "quantification_normalization": "raw"}
            )

    def test_normalized_without_normalized_column_raises(self, kind, level):
        _, norm_col = _LEVEL_COLUMNS[level]
        df = _add_sn_columns(_psm(kind), level).drop(columns=[norm_col])
        with pytest.raises(ValueError, match="No normalized quantification column"):
            _collapse(
                kind,
                df,
                {"quantification_level": level, "quantification_normalization": "normalized"},
            )

    def test_normalized_equals_default(self, kind, level):
        df = _add_sn_columns(_psm(kind), level)
        _, norm_col = _LEVEL_COLUMNS[level]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            default = _collapse(kind, df, {"quantification_level": level})
        normalized = _collapse(
            kind, df, {"quantification_level": level, "quantification_normalization": "normalized"}
        )
        _assert_same_matrix(default, normalized)
        assert default.uns["alphaphos"]["stats"]["quantification_column_used"] == norm_col
        assert normalized.uns["alphaphos"]["stats"]["quantification_column_kind"] == "normalized"

    def test_raw_and_normalized_differ_when_normalisation_was_on(self, kind, level):
        df = _add_sn_columns(_psm(kind), level)
        raw = _collapse(
            kind, df, {"quantification_level": level, "quantification_normalization": "raw"}
        )
        normalized = _collapse(
            kind, df, {"quantification_level": level, "quantification_normalization": "normalized"}
        )
        assert not np.allclose(np.asarray(raw.X), np.asarray(normalized.X), equal_nan=True)

    def test_default_warns_once_when_columns_differ(self, kind, level):
        df = _add_sn_columns(_psm(kind), level)
        raw_col, norm_col = _LEVEL_COLUMNS[level]
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _collapse(kind, df, {"quantification_level": level})
        hits = _differ_warnings(record)
        assert len(hits) == 1
        message = str(hits[0].message)
        assert norm_col in message
        assert raw_col in message
        assert "quantification_normalization" in message
        assert "'raw'" in message

    @pytest.mark.parametrize("setting", ["raw", "normalized"])
    def test_explicit_setting_does_not_warn(self, kind, level, setting):
        df = _add_sn_columns(_psm(kind), level)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _collapse(
                kind, df, {"quantification_level": level, "quantification_normalization": setting}
            )

    def test_columns_equal_all_settings_identical(self, kind, level):
        # Given a search with normalisation off: both columns are equal
        df = _add_sn_columns(_psm(kind), level, normalised=False)
        results = {}
        # When the three settings run, without any UserWarning
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for setting in (None, "raw", "normalized"):
                results[setting] = _collapse(
                    kind,
                    df,
                    {"quantification_level": level, "quantification_normalization": setting},
                )
        # Then the matrices are identical and stats say the columns do not differ
        _assert_same_matrix(results[None], results["raw"])
        _assert_same_matrix(results[None], results["normalized"])
        for adata in results.values():
            stats = adata.uns["alphaphos"]["stats"]
            assert stats["raw_normalized_differ"] is False
            assert stats["raw_normalized_columns"] == list(_LEVEL_COLUMNS[level])

    def test_stats_and_pipeline_params_record_the_setting(self, kind, level):
        df = _add_sn_columns(_psm(kind), level)
        adata = _collapse(
            kind, df, {"quantification_level": level, "quantification_normalization": "raw"}
        )
        uns = adata.uns["alphaphos"]
        assert uns["pipeline_params"]["quantification_normalization"] == "raw"
        stats = uns["stats"]
        assert stats["quantification_normalization_requested"] == "raw"
        assert stats["quantification_level_requested"] == level
        assert stats["quantification_column_used"] == _LEVEL_COLUMNS[level][0]
        assert stats["raw_normalized_differ"] is True
        assert stats["normalization_factor_min"] == pytest.approx(0.8)
        assert stats["normalization_factor_max"] == pytest.approx(1.25)
        # One factor per run in the fixture: no spread within a run.
        assert stats["normalization_within_run_iqr_log2_max"] == pytest.approx(0.0, abs=1e-9)
        assert stats["normalization_floored_fraction"] == 0.0


@pytest.mark.parametrize("kind", KINDS)
class TestSpectronautChain:
    def test_raw_with_auto_level_raises(self, kind):
        # The Spectronaut "auto" columns have unknown kind.
        df = _add_sn_columns(_psm(kind), "MS2")
        with pytest.raises(ValueError, match="No raw quantification column"):
            _collapse(
                kind, df, {"quantification_level": "auto", "quantification_normalization": "raw"}
            )

    def test_raw_falls_back_to_raw_column_of_next_level(self, kind):
        # Given MS2 has only the normalised column, MS1 has a raw column
        df = _add_sn_columns(_psm(kind), "MS1").drop(columns=["FG.MS1Quantity"])
        df["FG.MS2Quantity"] = df["FG.MS1RawQuantity"] * 2.0
        # When "raw" asks for MS2
        with pytest.warns(UserWarning, match="quantification_level='MS2' unavailable"):
            adata = _collapse(
                kind, df, {"quantification_level": "MS2", "quantification_normalization": "raw"}
            )
        # Then the raw MS1 column is used, never FG.MS2Quantity
        stats = adata.uns["alphaphos"]["stats"]
        assert stats["quantification_column_used"] == "FG.MS1RawQuantity"
        assert stats["quantification_level_used"] == "MS1"

    def test_invalid_value_raises(self, kind):
        df = _add_sn_columns(_psm(kind), "MS2")
        with pytest.raises(ValueError, match="quantification_normalization must be one of"):
            _collapse(kind, df, {"quantification_normalization": "normalised"})

    def test_auto_column_has_unknown_kind_and_no_warning(self, kind):
        df = _psm(kind)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            adata = _collapse(kind, df, {"quantification_level": "auto"})
        stats = adata.uns["alphaphos"]["stats"]
        assert stats["quantification_column_kind"] is None
        assert stats["raw_normalized_differ"] is None


# ---------------------------------------------------------------------------
# DIA-NN (collapse_sites)
# ---------------------------------------------------------------------------


def _diann_psm(tmp_path, *, normalised: bool = True, drop: tuple[str, ...] = ()) -> pd.DataFrame:
    """A DIA-NN 2.x-style report (no Ms1.Translated) read with read_diann."""
    runs = ["ctrl_1", "ctrl_2", "trt_1", "trt_2"]
    peptides = [
        ("AAS(UniMod:21)PLK", "[P12345:S100]", "AAS(UniMod:21){1.000000}PLK2", "GENE1", "P12345"),
        (
            "PEPT(UniMod:21)IDEK",
            "[P22222:T50]",
            "PEPT(UniMod:21){1.000000}IDEK2",
            "GENE2",
            "P22222",
        ),
    ]
    rows = []
    for i, run in enumerate(runs):
        f = _RUN_FACTOR[run] if normalised else 1.0
        for j, (seq, sites, occ, gene, pg) in enumerate(peptides):
            ms2 = 1000.0 * (j + 1) + 10 * i
            ms1 = 700.0 * (j + 1) + 10 * i
            rows.append(
                {
                    "Run": run,
                    "Modified.Sequence": seq,
                    "Precursor.Charge": 2,
                    "Precursor.Quantity": ms2,
                    "Precursor.Normalised": ms2 * f,
                    "Ms1.Area": ms1,
                    "Ms1.Normalised": ms1 * f,
                    "Protein.Sites": sites,
                    "PTM.Site.Confidence": 0.99,
                    "Site.Occupancy.Probabilities": occ,
                    "Genes": gene,
                    "Protein.Group": pg,
                    "PG.Q.Value": 0.001,
                    "Global.PG.Q.Value": 0.001,
                    "Lib.PG.Q.Value": 0.005,
                    "Quantity.Quality": 0.9,
                    "PG.MaxLFQ.Quality": 0.9,
                }
            )
    path = tmp_path / "diann.parquet"
    pd.DataFrame(rows).drop(columns=list(drop)).to_parquet(path, index=False)
    return ap.read_diann(path)


def _collapse_diann(psm: pd.DataFrame, advanced: dict):
    return ap.collapse_sites(
        psm,
        condition_df=_make_synthetic_conditions(),
        advanced={
            "search_engine": "Diann",
            "localization_strategy": "per_run",
            "cutoff": 0.5,
            **advanced,
        },
    )


_DIANN_COLUMNS = {
    "MS1": ("Ms1.Area", "Ms1.Normalised"),
    "MS2": ("Precursor.Quantity", "Precursor.Normalised"),
}


@pytest.mark.parametrize("level", ["MS1", "MS2"])
class TestDiann:
    def test_default_is_normalised_and_warns_once(self, tmp_path, level):
        psm = _diann_psm(tmp_path)
        raw_col, norm_col = _DIANN_COLUMNS[level]
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            adata = _collapse_diann(psm, {"quantification_level": level})
        assert len(_differ_warnings(record)) == 1
        stats = adata.uns["alphaphos"]["stats"]
        assert stats["quantification_column_used"] == norm_col
        assert stats["raw_normalized_columns"] == [raw_col, norm_col]
        assert stats["raw_normalized_differ"] is True
        assert stats["normalization_factor_min"] == pytest.approx(0.8)
        assert stats["normalization_factor_max"] == pytest.approx(1.25)

    def test_raw_equals_drop_column_workaround(self, tmp_path, level):
        raw_col, norm_col = _DIANN_COLUMNS[level]
        raw = _collapse_diann(
            _diann_psm(tmp_path),
            {"quantification_level": level, "quantification_normalization": "raw"},
        )
        with pytest.warns(UserWarning, match="no normalised quantity column"):
            workaround = _collapse_diann(
                _diann_psm(tmp_path, drop=(norm_col,)), {"quantification_level": level}
            )
        _assert_same_matrix(raw, workaround)
        assert raw.uns["alphaphos"]["stats"]["quantification_column_used"] == raw_col

    def test_raw_without_raw_column_raises(self, tmp_path, level):
        # read_diann requires Precursor.Quantity, so drop the raw columns from
        # the PSM frame (a frame built outside read_diann).
        psm = _diann_psm(tmp_path).drop(columns=["Ms1.Area", "Precursor.Quantity"])
        with pytest.raises(ValueError, match="No raw quantification column"):
            _collapse_diann(
                psm, {"quantification_level": level, "quantification_normalization": "raw"}
            )

    def test_normalized_equals_default(self, tmp_path, level):
        psm = _diann_psm(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            default = _collapse_diann(psm, {"quantification_level": level})
        normalized = _collapse_diann(
            psm, {"quantification_level": level, "quantification_normalization": "normalized"}
        )
        _assert_same_matrix(default, normalized)

    def test_columns_equal_all_settings_identical(self, tmp_path, level):
        psm = _diann_psm(tmp_path, normalised=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            results = {
                s: _collapse_diann(
                    psm, {"quantification_level": level, "quantification_normalization": s}
                )
                for s in (None, "raw", "normalized")
            }
        _assert_same_matrix(results[None], results["raw"])
        _assert_same_matrix(results[None], results["normalized"])
        assert all(
            r.uns["alphaphos"]["stats"]["raw_normalized_differ"] is False for r in results.values()
        )


def test_diann_raw_ms1_without_ms1_area_falls_back_to_raw_auto(tmp_path):
    # Given a report without Ms1.Area: the raw column of the next level is
    # Precursor.Quantity ("auto"), never Ms1.Normalised.
    psm = _diann_psm(tmp_path, drop=("Ms1.Area",))
    with pytest.warns(UserWarning, match="quantification_level='MS1' unavailable"):
        adata = _collapse_diann(
            psm, {"quantification_level": "MS1", "quantification_normalization": "raw"}
        )
    stats = adata.uns["alphaphos"]["stats"]
    assert stats["quantification_column_used"] == "Precursor.Quantity"
    assert stats["quantification_level_used"] == "auto"


def test_diann_1x_ms1_translated_is_a_raw_fallback():
    # A DIA-NN 1.x report with Ms1.Translated but no Ms1.Area.
    available = {"Ms1.Translated", "Ms1.Normalised", "Precursor.Quantity"}
    assert resolve_quant_column(
        available, engine="Diann", requested_level="MS1", normalization="raw"
    ) == ("Ms1.Translated", "MS1")
    assert resolve_quant_column(available, engine="Diann", requested_level="MS1") == (
        "Ms1.Normalised",
        "MS1",
    )


# ---------------------------------------------------------------------------
# compare_raw_normalized
# ---------------------------------------------------------------------------


class TestCompareRawNormalized:
    def test_floored_rows_are_counted_and_excluded(self):
        df = pd.DataFrame(
            {
                "R.FileName": ["a", "a", "a", "b", "b", "b"],
                "raw": [100.0, 200.0, 0.5, 100.0, 200.0, 400.0],
                # Row 2: Spectronaut floors the normalised value at 1.0.
                "norm": [200.0, 400.0, 1.0, 50.0, 100.0, 200.0],
            }
        )
        out = compare_raw_normalized(df, "raw", "norm")
        assert out["raw_normalized_differ"] is True
        assert out["normalization_factor_min"] == pytest.approx(0.5)
        assert out["normalization_factor_max"] == pytest.approx(2.0)
        assert out["normalization_within_run_iqr_log2_max"] == pytest.approx(0.0, abs=1e-12)
        assert out["normalization_floored_fraction"] == pytest.approx(1 / 6)

    def test_within_run_spread_is_reported(self):
        # Retention-time-dependent normalisation: the ratio changes within a run.
        df = pd.DataFrame(
            {
                "R.FileName": ["a"] * 4,
                "raw": [100.0, 100.0, 100.0, 100.0],
                "norm": [100.0, 100.0, 200.0, 200.0],
            }
        )
        out = compare_raw_normalized(df, "raw", "norm")
        assert out["normalization_within_run_iqr_log2_max"] == pytest.approx(1.0)

    def test_equal_columns(self):
        df = pd.DataFrame({"R.FileName": ["a", "b"], "raw": [10.0, 20.0], "norm": [10.0, 20.0]})
        out = compare_raw_normalized(df, "raw", "norm")
        assert out["raw_normalized_differ"] is False
        assert "normalization_factor_min" not in out
