"""Well-ID run matching between a phospho and a proteome report."""

from __future__ import annotations

import pandas as pd
import pytest

import alphaphos as ap
from alphaphos.proteome.pairing import _pair_by_well

# Run names as Spectronaut writes them for a 9-well phospho / proteome pair.
PHOSPHO = [f"20261023_OA5_Eno10_Whisper80_SA_DeOl_DO018_phosphoproteome_A{i}" for i in range(1, 10)]
PROTEOME = [f"20261023_OA5_Eno10_Whisper80_SA_DeOl_DO018_proteome_A{i}" for i in range(1, 10)]


@pytest.mark.parametrize(
    ("name", "well"),
    [
        ("run_DO018_proteome_A1", "A1"),
        ("run_plate1_H12", "H12"),
        ("run_A1_rerun", "A1"),  # one trailing tag is allowed
        ("run_I1", None),  # rows stop at H
        ("run_A13", None),  # columns stop at 12
        ("run_withEGF_1000ng_01", None),
    ],
)
def test_well_id(name, well):
    assert ap.proteome.well_id(name) == well


def test_runs_match_by_well():
    assert ap.proteome.match_runs_by_well(PHOSPHO, PROTEOME) == dict(
        zip(PROTEOME, PHOSPHO, strict=True)
    )


def test_unmatched_and_ambiguous_wells_are_left_out():
    phospho = ["p_A1", "p_B1", "p2_B1", "p_withEGF_01"]  # B1 twice: ambiguous
    proteome = ["q_A1", "q_A2", "q_B1", "q_noid"]
    assert ap.proteome.match_runs_by_well(phospho, proteome) == {"q_A1": "p_A1"}


def test_strict_pairing_is_unchanged():
    assert _pair_by_well(pd.Index(PHOSPHO), pd.Index(PROTEOME)) == dict(
        zip(PHOSPHO, PROTEOME, strict=True)
    )
    with pytest.raises(ValueError, match="could not extract any"):
        _pair_by_well(pd.Index(["run_01"]), pd.Index(PROTEOME))
