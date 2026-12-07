"""Tests for :func:`alphaphos.proteome.read_spectronaut_long`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from alphaphos.proteome import read_spectronaut_long
from alphaphos.proteome.io_long import _resolve_quant_column, _to_dotted

QUANT = "FG.MS2Quantity"


def _rows() -> pd.DataFrame:
    """Six precursor rows covering every filter."""
    return pd.DataFrame(
        {
            "R.FileName": ["s1", "s1", "s1", "s2", "s2", "s2"],
            "PG.ProteinGroups": ["P1", "P2", "P3", "P1", "CON__X", "P1;CON__Y"],
            "PG.Genes": ["G1", "G2", "G3", "G1", "CX", "G1;CY"],
            "PG.Qvalue": [0.001, 0.001, 0.5, 0.001, 0.001, 0.001],
            "EG.PrecursorId": ["a1", "b1", "c1", "a1", "x1", "a2"],
            "EG.Qvalue": ["0.001", "0.2", "0.001", "0.001", "0.001", "0.001"],
            "EG.IsDecoy": [False, False, False, True, False, False],
            "PEP.StrippedSequence": ["AAA", "BBB", "CCC", "AAA", "XXX", "AAK"],
            QUANT: [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )


def _write_tsv(path: Path, df: pd.DataFrame, underscored: bool = False) -> Path:
    if underscored:
        df = df.rename(columns=lambda c: c.replace(".", "_", 1).replace(" (", "_("))
    df.to_csv(path, sep="\t", index=False)
    return path


@pytest.fixture
def tsv(tmp_path) -> Path:
    return _write_tsv(tmp_path / "report.tsv", _rows())


class TestToDotted:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("R_FileName", "R.FileName"),
            ("EG_TotalQuantity_(Settings)", "EG.TotalQuantity (Settings)"),
            ("R.FileName", "R.FileName"),
            ("_hidden", "_hidden"),
            ("plain", "plain"),
        ],
    )
    def test_names(self, raw, expected):
        assert _to_dotted(raw) == expected


class TestResolveQuantColumn:
    def test_prefers_requested_level(self):
        cols = {"FG.MS1Quantity": "a", "FG.MS2Quantity": "b"}
        assert _resolve_quant_column(cols, requested_level="MS2") == ("FG.MS2Quantity", "MS2")

    def test_ms2_falls_back_to_ms1_then_auto(self):
        assert _resolve_quant_column({"FG.MS1Quantity": "a"}, requested_level="MS2") == (
            "FG.MS1Quantity",
            "MS1",
        )
        assert _resolve_quant_column({"PG.Quantity": "a"}, requested_level="MS2") == (
            "PG.Quantity",
            "auto",
        )

    def test_ms1_never_falls_back_to_ms2(self):
        with pytest.raises(ValueError, match="None of the candidate quant columns"):
            _resolve_quant_column({"FG.MS2Quantity": "a"}, requested_level="MS1")

    def test_auto_prefers_total_quantity_setting(self):
        cols = {"FG.Quantity": "a", "EG.TotalQuantity (Settings)": "b"}
        assert _resolve_quant_column(cols, requested_level="auto")[0] == (
            "EG.TotalQuantity (Settings)"
        )

    def test_unknown_level_is_rejected(self):
        with pytest.raises(ValueError, match="quantification_level must be one of"):
            _resolve_quant_column({"FG.MS2Quantity": "a"}, requested_level="MS3")


class TestReadSpectronautLong:
    def test_default_filters_leave_only_clean_rows(self, tsv):
        df = read_spectronaut_long(tsv)
        # s1/b1: EG.Qvalue 0.2 ; s1/c1: PG.Qvalue 0.5 ; s2/a1: decoy ;
        # s2/x1: only a contaminant.  "P1;CON__Y" is mixed and survives.
        assert df["EG.PrecursorId"].tolist() == ["a1", "a2"]
        assert df[QUANT].tolist() == [10.0, 60.0]

    def test_audit_counts_follow_each_stage(self, tsv):
        a = read_spectronaut_long(tsv).attrs
        assert a["n_rows_loaded"] == 6
        assert a["n_rows_after_decoy"] == 5
        assert a["n_rows_after_pg_q"] == 4  # row s1/c1 (PG.Qvalue 0.5) dropped
        assert a["n_rows_after_eg_q"] == 3  # row s1/b1 (EG.Qvalue 0.2) dropped
        assert a["n_rows_after_contaminants"] == 2
        assert a["n_rows_final"] == 2

    def test_provenance_fields(self, tsv):
        a = read_spectronaut_long(tsv).attrs
        assert a["resolved_quant_column"] == QUANT
        assert a["requested_quant_level"] == "MS2"
        assert a["quant_level_used"] == "MS2"
        assert a["precursor_id_column"] == "EG.PrecursorId"
        assert a["path"] == str(tsv)

    def test_unused_columns_are_dropped_on_read(self, tmp_path):
        extra = _rows().assign(Irrelevant=1, **{"FG.MS1Quantity": 5.0})
        df = read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", extra))
        assert "Irrelevant" not in df.columns
        assert "FG.MS1Quantity" not in df.columns  # MS2 requested, MS1 not kept

    def test_disabling_filters_keeps_everything(self, tsv):
        df = read_spectronaut_long(
            tsv,
            pg_qvalue_max=None,
            eg_qvalue_max=None,
            drop_decoys=False,
            drop_contaminants=False,
        )
        assert len(df) == 6
        assert df.attrs["n_rows_final"] == 6

    def test_qvalue_cutoffs_are_inclusive_and_configurable(self, tsv):
        df = read_spectronaut_long(tsv, eg_qvalue_max=0.2, pg_qvalue_max=0.5)
        assert "b1" in df["EG.PrecursorId"].tolist()  # EG.Qvalue == 0.2 kept
        assert "c1" in df["EG.PrecursorId"].tolist()  # PG.Qvalue == 0.5 kept

    def test_custom_contaminant_prefix(self, tsv):
        df = read_spectronaut_long(tsv, contaminant_prefixes=("ZZZ_",))
        # CON__X is no longer a prefix match and not in the bundled FASTA
        assert "x1" in df["EG.PrecursorId"].tolist()

    def test_underscored_spectronaut_headers_are_normalised(self, tmp_path):
        path = _write_tsv(tmp_path / "u.tsv", _rows(), underscored=True)
        df = read_spectronaut_long(path)
        assert {"R.FileName", "PG.ProteinGroups", QUANT} <= set(df.columns)
        assert len(df) == 2

    def test_parquet_matches_tsv(self, tmp_path, tsv):
        pq_path = tmp_path / "report.parquet"
        _rows().to_parquet(pq_path)
        a = read_spectronaut_long(tsv).reset_index(drop=True)
        b = read_spectronaut_long(pq_path).reset_index(drop=True)
        # EG.Qvalue is a string column in the parquet file: both come out as numbers.
        pd.testing.assert_frame_equal(a, b)
        assert b["EG.Qvalue"].dtype == float
        assert a.attrs["n_rows_final"] == b.attrs["n_rows_final"]

    def test_string_decoy_flags_are_parsed(self, tmp_path):
        # Given a parquet export that stores the decoy flag as text
        rows = _rows()
        rows["EG.IsDecoy"] = rows["EG.IsDecoy"].map({False: "False", True: "True"})
        path = tmp_path / "report.parquet"
        rows.to_parquet(path)

        # When it is read
        df = read_spectronaut_long(path)

        # Then "False" is not a decoy: the same two rows survive as with booleans
        assert sorted(df["EG.PrecursorId"]) == ["a1", "a2"]
        assert df.attrs["n_rows_after_decoy"] == 5

    def test_unreadable_decoy_flag_is_an_error(self, tmp_path):
        rows = _rows()
        rows["EG.IsDecoy"] = ["no", "no", "no", "yes", "no", "no"]
        with pytest.raises(ValueError, match="Unrecognized values in 'EG.IsDecoy'"):
            read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows))

    def test_rows_without_a_q_value_do_not_pass_and_are_counted(self, tmp_path, caplog):
        # Given one row without a protein-group Q-value and one whose precursor
        # Q-value is not a number
        rows = _rows()
        rows["PG.Qvalue"] = [None, 0.001, 0.5, 0.001, 0.001, 0.001]
        rows["EG.Qvalue"] = ["0.001", "0.2", "0.001", "0.001", "0.001", "n. def."]

        # When the default Q-value filters run
        with caplog.at_level("WARNING", logger="alphaphos"):
            df = read_spectronaut_long(
                _write_tsv(tmp_path / "r.tsv", rows), drop_contaminants=False
            )

        # Then neither row passes, as in the phospho reader, and the loss is reported
        assert "a1" not in df.loc[df["R.FileName"] == "s1", "EG.PrecursorId"].tolist()
        assert "a2" not in df["EG.PrecursorId"].tolist()
        assert df.attrs["n_rows_without_pg_qvalue"] == 1
        assert df.attrs["n_rows_without_eg_qvalue"] == 1
        assert "1 row(s) without a PG.Qvalue and 1 without an EG.Qvalue" in caplog.text

    def test_rows_without_a_q_value_stay_when_the_filter_is_off(self, tmp_path, caplog):
        rows = _rows()
        rows["PG.Qvalue"] = [None, 0.001, 0.5, 0.001, 0.001, 0.001]
        with caplog.at_level("WARNING", logger="alphaphos"):
            df = read_spectronaut_long(
                _write_tsv(tmp_path / "r.tsv", rows),
                pg_qvalue_max=None,
                eg_qvalue_max=None,
                drop_contaminants=False,
            )
        assert len(df) == 5  # only the decoy is gone
        assert df["PG.Qvalue"].isna().sum() == 1
        assert df.attrs["n_rows_without_pg_qvalue"] == 0
        assert "without a PG.Qvalue" not in caplog.text

    def test_decoy_column_with_missing_values_is_not_dropped(self, tmp_path):
        rows = _rows()
        rows["EG.IsDecoy"] = [None, False, False, True, False, False]
        df = read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows))
        assert "a1" in df["EG.PrecursorId"].tolist()  # NaN decoy flag -> kept

    def test_quant_level_falls_back_and_records_level_used(self, tmp_path):
        rows = _rows().rename(columns={QUANT: "FG.MS1Quantity"})
        df = read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows), quantification_level="MS2")
        assert df.attrs["resolved_quant_column"] == "FG.MS1Quantity"
        assert df.attrs["requested_quant_level"] == "MS2"
        assert df.attrs["quant_level_used"] == "MS1"

    def test_precursor_id_falls_back_to_modified_sequence(self, tmp_path):
        rows = _rows().rename(columns={"EG.PrecursorId": "EG.ModifiedSequence"})
        df = read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows))
        assert df.attrs["precursor_id_column"] == "EG.ModifiedSequence"

    def test_missing_precursor_id_columns_raise(self, tmp_path):
        rows = _rows().drop(columns=["EG.PrecursorId"])
        with pytest.raises(ValueError, match="candidate precursor-id columns"):
            read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows))

    def test_missing_required_column_names_it(self, tmp_path):
        rows = _rows().drop(columns=["R.FileName"])
        with pytest.raises(ValueError, match=r"Required columns missing.*R\.FileName"):
            read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows))

    def test_no_quant_column_raises(self, tmp_path):
        rows = _rows().drop(columns=[QUANT])
        with pytest.raises(ValueError, match="None of the candidate quant columns"):
            read_spectronaut_long(_write_tsv(tmp_path / "r.tsv", rows))

    def test_unsupported_extension_raises(self, tmp_path):
        bad = tmp_path / "report.csv"
        bad.write_text("a,b\n1,2\n")
        with pytest.raises(ValueError, match="Unsupported extension '.csv'"):
            read_spectronaut_long(bad)

    def test_invalid_quant_level_raises(self, tsv):
        with pytest.raises(ValueError, match="quantification_level must be one of"):
            read_spectronaut_long(tsv, quantification_level="MS3")
