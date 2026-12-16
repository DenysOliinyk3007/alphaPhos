"""Unit tests for :mod:`alphaphos.io.schemas`.

The schema dictionaries are the single source of truth for
"which columns belong to which search engine at which quant level".
These tests lock in the shape so accidental edits are caught fast.
"""

from __future__ import annotations

import pytest

from alphaphos.io import schemas


class TestSchemaShape:
    def test_required_present_for_SN(self):
        assert "SN" in schemas.REQUIRED_COLUMNS
        req = schemas.REQUIRED_COLUMNS["SN"]
        # Non-negotiable columns for the pipeline
        for col in (
            "R.FileName",
            "EG.PrecursorId",
            "PEP.PeptidePosition",
            "EG.PTMAssayProbability",
            "PG.Genes",
            "PG.ProteinGroups",
        ):
            assert col in req, (
                f"required column {col!r} missing from schemas.REQUIRED_COLUMNS['SN']"
            )

    def test_optional_has_loc_string(self):
        # The per-position loc column is optional but hugely valuable when present.
        assert "EG.PTMLocalizationProbabilities" in schemas.OPTIONAL_COLUMNS["SN"]

    def test_quant_candidates_have_three_levels(self):
        assert set(schemas.QUANT_COLUMN_CANDIDATES["SN"]) == {"auto", "MS1", "MS2"}

    def test_ms2_has_at_least_one_candidate(self):
        assert len(schemas.QUANT_COLUMN_CANDIDATES["SN"]["MS2"]) >= 1

    def test_fallback_chains_default(self):
        # MS2 is the default -> deepest chain
        assert schemas.FALLBACK_CHAINS["MS2"] == ("MS2", "MS1", "auto")
        assert schemas.FALLBACK_CHAINS["MS1"] == ("MS1", "auto")
        assert schemas.FALLBACK_CHAINS["auto"] == ("auto",)

    def test_engine_default_levels(self):
        # SN follows the convention (MS2); DIA-NN is deliberately MS1-first.
        assert schemas.DEFAULT_QUANT_LEVEL == {"SN": "MS2", "Diann": "MS1"}
        assert set(schemas.DEFAULT_QUANT_LEVEL) == set(schemas.QUANT_COLUMN_CANDIDATES)

    def test_diann_ms2_is_precursor_quantity(self):
        # "MS2" must mean MS2 on DIA-NN too (regression: the slot used to be empty,
        # so "MS2" silently resolved to Ms1.Translated).
        col, level = schemas.resolve_quant_column(
            available_columns={"Precursor.Quantity", "Ms1.Translated"},
            engine="Diann",
            requested_level="MS2",
        )
        assert (col, level) == ("Precursor.Quantity", "MS2")

    def test_diann_prefers_normalised_within_level(self):
        available = {"Precursor.Quantity", "Precursor.Normalised", "Ms1.Area", "Ms1.Normalised"}
        for level, expected in (("MS2", "Precursor.Normalised"), ("MS1", "Ms1.Normalised")):
            col, used = schemas.resolve_quant_column(
                available_columns=available, engine="Diann", requested_level=level
            )
            assert (col, used) == (expected, level)

    def test_every_kind_column_is_a_candidate(self):
        # QUANT_COLUMN_KIND must not name a column that no level can select.
        for engine, kinds in schemas.QUANT_COLUMN_KIND.items():
            candidates = {
                c for cols in schemas.QUANT_COLUMN_CANDIDATES[engine].values() for c in cols
            }
            assert set(kinds) <= candidates
            assert set(kinds.values()) <= {"raw", "normalized"}

    def test_every_level_with_a_normalised_column_lists_it_first(self):
        # The default (normalization=None) relies on this order.
        for engine, levels in schemas.QUANT_COLUMN_CANDIDATES.items():
            for level, cols in levels.items():
                kinds = [schemas.quant_column_kind(engine, c) for c in cols]
                if "normalized" in kinds and level != "auto":
                    assert kinds[0] == "normalized", (engine, level)


class TestAllNeededColumns:
    def test_union_contains_required(self):
        needed = schemas.all_needed_columns("SN")
        for c in schemas.REQUIRED_COLUMNS["SN"]:
            assert c in needed

    def test_union_contains_optional(self):
        needed = schemas.all_needed_columns("SN")
        for c in schemas.OPTIONAL_COLUMNS["SN"]:
            assert c in needed

    def test_union_contains_all_quant_candidates(self):
        needed = schemas.all_needed_columns("SN")
        for level_cols in schemas.QUANT_COLUMN_CANDIDATES["SN"].values():
            for c in level_cols:
                assert c in needed

    # test_unknown_engine_raises removed here (near-duplicate of the
    # TestResolveQuantColumn.test_unknown_engine_raises below).


class TestResolveQuantColumn:
    @pytest.mark.parametrize(
        ("available", "expected_col", "expected_level"),
        [
            (
                {"FG.MS2Quantity", "R.FileName"},
                "FG.MS2Quantity",
                "MS2",
            ),  # direct MS2 hit, no fallback
            (
                {"FG.MS1Quantity", "R.FileName"},
                "FG.MS1Quantity",
                "MS1",
            ),  # MS2 -> MS1 fallback
            (
                {"EG.TotalQuantity (Settings)"},
                "EG.TotalQuantity (Settings)",
                "auto",
            ),  # MS2 -> MS1 -> auto fallback
        ],
    )
    def test_ms2_request_fallback_chain(self, available, expected_col, expected_level):
        col, level = schemas.resolve_quant_column(
            available_columns=available, engine="SN", requested_level="MS2"
        )
        assert col == expected_col
        assert level == expected_level

    def test_prefers_first_candidate_within_level(self):
        # Both FG.MS2Quantity and FG.MS2RawQuantity present -> the ordered
        # first one wins.
        col, level = schemas.resolve_quant_column(
            available_columns={"FG.MS2Quantity", "FG.MS2RawQuantity"},
            engine="SN",
            requested_level="MS2",
        )
        assert col == "FG.MS2Quantity"
        assert level == "MS2"

    def test_auto_does_not_fall_back(self):
        # auto has no further fallback -> hard error if not found
        with pytest.raises(ValueError, match="No quantification column"):
            schemas.resolve_quant_column(
                available_columns={"R.FileName"},
                engine="SN",
                requested_level="auto",
            )

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="No quantification column"):
            schemas.resolve_quant_column(
                available_columns={"R.FileName"},
                engine="SN",
                requested_level="MS2",
            )

    def test_unknown_engine_raises(self):
        with pytest.raises(KeyError, match="Unknown engine"):
            schemas.resolve_quant_column(
                available_columns=set(),
                engine="Fragpipe",
                requested_level="MS2",
            )

    @pytest.mark.parametrize(
        ("normalization", "expected"),
        [(None, "FG.MS2Quantity"), ("normalized", "FG.MS2Quantity"), ("raw", "FG.MS2RawQuantity")],
    )
    def test_normalization_selects_the_kind(self, normalization, expected):
        col, level = schemas.resolve_quant_column(
            available_columns={"FG.MS2Quantity", "FG.MS2RawQuantity"},
            engine="SN",
            requested_level="MS2",
            normalization=normalization,
        )
        assert (col, level) == (expected, "MS2")

    def test_normalization_never_uses_the_other_kind(self):
        with pytest.raises(ValueError, match="does not fall back to a column of the other kind"):
            schemas.resolve_quant_column(
                available_columns={"FG.MS2Quantity", "EG.TotalQuantity (Settings)"},
                engine="SN",
                requested_level="MS2",
                normalization="raw",
            )

    def test_invalid_normalization_raises(self):
        with pytest.raises(ValueError, match="quantification_normalization must be one of"):
            schemas.resolve_quant_column(
                available_columns={"FG.MS2Quantity"},
                engine="SN",
                requested_level="MS2",
                normalization="normalised",
            )

    def test_raw_normalized_pair(self):
        assert schemas.raw_normalized_pair(
            {"FG.MS2Quantity", "FG.MS2RawQuantity"}, engine="SN", level="MS2"
        ) == ("FG.MS2RawQuantity", "FG.MS2Quantity")
        assert schemas.raw_normalized_pair({"FG.MS2Quantity"}, engine="SN", level="MS2") is None
        assert (
            schemas.raw_normalized_pair({"Ms1.Translated"}, engine="Fragpipe", level="MS1") is None
        )

    def test_unknown_level_raises(self):
        with pytest.raises(KeyError, match="Unknown quantification_level"):
            schemas.resolve_quant_column(
                available_columns=set(),
                engine="SN",
                requested_level="MS3",
            )
