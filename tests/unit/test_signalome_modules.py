"""Tests for :func:`alphaphos.signalome.modules.build_module_table`."""

from __future__ import annotations

import pandas as pd
import pytest

from alphaphos.signalome.modules import _normalize_weights, build_module_table


def _assignments(weights: list | None = None) -> pd.DataFrame:
    # protein -> module: PA, PB -> 1 ; PC, PD -> 2 ; PF -> 3 ; PE -> 0 (unassigned)
    df = pd.DataFrame(
        {
            "protein": ["PA", "PA", "PB", "PC", "PD", "PE", "PF"],
            "module_id": [1, 1, 1, 2, 2, 0, 3],
        },
        index=["s1", "s2", "s3", "s4", "s5", "s6", "s7"],
    )
    if weights is not None:
        df["top_kinase_weights"] = weights
    return df


SUBSTRATES = {
    "K1": ["s1", "s2", "s3", "s4"],  # proteins PA (twice), PB, PC
    "K2": ["s4", "s5"],  # PC, PD
    "K3": ["s6"],  # PE: unassigned protein
}


class TestCutoffBinary:
    def test_percent_shares_count_distinct_proteins(self):
        table = build_module_table(
            module_assignments=_assignments(),
            kinase_substrates=SUBSTRATES,
            kinase_order=["K1", "K2"],
        )
        # module 1: K1 -> {PA, PB} = 2, K2 -> 0.  module 2: K1 -> {PC} = 1, K2 -> {PC, PD} = 2.
        assert table.loc[1].tolist() == [100.0, 0.0]
        assert table.loc[2].tolist() == pytest.approx([33.333, 66.667])

    def test_axes_follow_kinase_order_and_unassigned_module_is_excluded(self):
        table = build_module_table(
            module_assignments=_assignments(),
            kinase_substrates=SUBSTRATES,
            kinase_order=["K2", "K1", "K3"],
        )
        assert table.columns.tolist() == ["K2", "K1", "K3"]
        assert table.index.tolist() == [1, 2, 3]
        assert table.index.name == "module_id"
        assert table.columns.name == "kinase"

    def test_module_without_support_is_all_zero_and_active_rows_sum_to_100(self):
        table = build_module_table(
            module_assignments=_assignments(),
            kinase_substrates=SUBSTRATES,
            kinase_order=["K1", "K2", "K3"],
        )
        assert table.loc[3].tolist() == [0.0, 0.0, 0.0]
        assert table.loc[[1, 2]].sum(axis=1).tolist() == pytest.approx([100.0, 100.0], abs=1e-2)

    def test_kinase_without_substrates_gets_a_zero_column(self):
        table = build_module_table(
            module_assignments=_assignments(),
            kinase_substrates=SUBSTRATES,
            kinase_order=["K1", "KX"],
        )
        assert table["KX"].tolist() == [0.0, 0.0, 0.0]

    def test_substrates_missing_from_assignments_are_ignored(self):
        table = build_module_table(
            module_assignments=_assignments(),
            kinase_substrates={"K1": ["s1", "not_a_site"]},
            kinase_order=["K1"],
        )
        assert table.loc[1, "K1"] == 100.0

    def test_values_are_rounded_to_three_decimals(self):
        table = build_module_table(
            module_assignments=_assignments(),
            kinase_substrates=SUBSTRATES,
            kinase_order=["K1", "K2"],
        )
        assert table.loc[2, "K1"] == 33.333

    def test_inputs_are_not_modified(self):
        assignments = _assignments()
        before = assignments.copy()
        substrates = {k: list(v) for k, v in SUBSTRATES.items()}
        build_module_table(
            module_assignments=assignments, kinase_substrates=substrates, kinase_order=["K1"]
        )
        pd.testing.assert_frame_equal(assignments, before)
        assert substrates == SUBSTRATES

    def test_no_assigned_modules_gives_empty_table_with_kinase_columns(self):
        assignments = _assignments()
        assignments["module_id"] = 0
        table = build_module_table(
            module_assignments=assignments, kinase_substrates=SUBSTRATES, kinase_order=["K1"]
        )
        assert table.shape == (0, 1)
        assert table.columns.tolist() == ["K1"]

    def test_empty_kinase_order_gives_rows_without_columns(self):
        table = build_module_table(
            module_assignments=_assignments(), kinase_substrates=SUBSTRATES, kinase_order=[]
        )
        assert table.index.tolist() == [1, 2, 3]
        assert table.shape[1] == 0


class TestWeightedTop:
    @staticmethod
    def _weights() -> list:
        return [
            [("K1", 1.0)],  # s1 / PA
            [("K1", 0.5), ("K2", 0.5)],  # s2 / PA (tie)
            {"K2": 1.0},  # s3 / PB
            None,  # s4 / PC: no kinase
            [("K1", 1.0)],  # s5 / PD
            [("K1", 1.0)],  # s6 / PE: unassigned
            [("KX", 1.0)],  # s7 / PF: kinase not in kinase_order
        ]

    def test_per_protein_max_then_per_module_sum_then_percent(self):
        table = build_module_table(
            module_assignments=_assignments(self._weights()),
            kinase_substrates={},
            kinase_order=["K1", "K2"],
            assignment_policy="weighted_top",
        )
        # module 1: K1 = max(PA: 1.0, 0.5) = 1.0 ; K2 = PA 0.5 + PB 1.0 = 1.5
        assert table.loc[1].tolist() == [40.0, 60.0]
        # module 2: only PD -> K1
        assert table.loc[2].tolist() == [100.0, 0.0]
        assert table.loc[3].tolist() == [0.0, 0.0]

    def test_zero_weights_are_ignored(self):
        weights = self._weights()
        weights[0] = [("K1", 0.0), ("K2", 1.0)]
        table = build_module_table(
            module_assignments=_assignments(weights),
            kinase_substrates={},
            kinase_order=["K1", "K2"],
            assignment_policy="weighted_top",
        )
        # PA now: K1 -> 0.5 (from s2), K2 -> max(1.0, 0.5) = 1.0 ; PB: K2 1.0
        assert table.loc[1].tolist() == pytest.approx([20.0, 80.0])

    def test_no_usable_weights_gives_all_zero_table(self):
        table = build_module_table(
            module_assignments=_assignments([None] * 7),
            kinase_substrates={},
            kinase_order=["K1"],
            assignment_policy="weighted_top",
        )
        assert table.to_numpy().tolist() == [[0.0], [0.0], [0.0]]

    def test_missing_weights_column_raises(self):
        with pytest.raises(ValueError, match="top_kinase_weights"):
            build_module_table(
                module_assignments=_assignments(),
                kinase_substrates={},
                kinase_order=["K1"],
                assignment_policy="weighted_top",
            )

    def test_malformed_weight_entry_names_the_site(self):
        weights = self._weights()
        weights[2] = [("K2", "heavy")]
        with pytest.raises(ValueError, match="float-compatible weights at site_id='s3'"):
            build_module_table(
                module_assignments=_assignments(weights),
                kinase_substrates={},
                kinase_order=["K2"],
                assignment_policy="weighted_top",
            )


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="assignment_policy must be one of"):
        build_module_table(
            module_assignments=_assignments(),
            kinase_substrates=SUBSTRATES,
            kinase_order=["K1"],
            assignment_policy="majority",
        )


class TestNormalizeWeights:
    def test_dict_and_pairs_are_equivalent(self):
        assert _normalize_weights({"K": 0.5}, site_id="s") == (("K", 0.5),)
        assert _normalize_weights([["K", "0.5"]], site_id="s") == (("K", 0.5),)

    def test_none_gives_no_pairs(self):
        assert _normalize_weights(None, site_id="s") == ()

    def test_non_positive_weights_are_dropped(self):
        assert _normalize_weights([("A", 0), ("B", -1), ("C", 2)], site_id="s") == (("C", 2.0),)

    def test_entry_that_is_not_a_pair_raises(self):
        with pytest.raises(ValueError, match=r"\(kinase, weight\) pairs at site_id='s9'"):
            _normalize_weights([("A", 1, 2)], site_id="s9")

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="must be dicts or"):
            _normalize_weights("K1", site_id="s")
