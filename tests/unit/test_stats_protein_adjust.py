"""Tests for :mod:`alphaphos.stats.protein_adjust` (MSstatsPTM-style adjustment)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import alphaphos as ap
from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.stats.protein_adjust import (
    REGULATION_CLASSES,
    adjust_for_protein,
    diff_exp_protein_adjusted,
    match_sites_to_proteins,
)


def _table(index, log2fc, se, df, fdr=None) -> pd.DataFrame:
    log2fc = np.asarray(log2fc, dtype=float)
    se = np.asarray(se, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), log2fc.shape)
    t = log2fc / se
    p = 2 * stats.t.sf(np.abs(t), df)
    return pd.DataFrame(
        {
            "log2fc": log2fc,
            "se": se,
            "t_stat": t,
            "p_value": p,
            "fdr": p if fdr is None else np.asarray(fdr, dtype=float),
            "df_moderated": df,
        },
        index=index,
    )


class TestMatching:
    def test_accessions_and_groups(self):
        sites = pd.Index(["P1|G1|S10|M1", "P2;P3|G2|T5|M1", "P9|G9|S1|M1", "P4;P5|G4|Y7|M2"])
        proteins = pd.Index(["P1", "P3;P7", "P4;P5", "P5"])
        matched = match_sites_to_proteins(sites, proteins)
        # exact group first, then the first site accession found in any group
        assert matched.tolist() == ["P1", "P3;P7", None, "P4;P5"]

    def test_explicit_mapping(self):
        sites = pd.Index(["a", "b", "c"])
        matched = match_sites_to_proteins(
            sites, pd.Index(["X", "Y"]), site_to_protein={"a": "Y", "b": "missing"}
        )
        assert matched.tolist() == ["Y", None, None]


class TestAdjustForProtein:
    def test_formulas(self):
        """log2fc difference, pooled SE and Welch-Satterthwaite df (MSstatsPTM)."""
        sites = ["P1|G|S1|M1", "P2|G|S2|M1"]
        phospho = _table(sites, [2.0, 1.0], [0.3, 0.4], [10.0, 8.0])
        protein = _table(["P1", "P2"], [0.5, 1.2], [0.2, 0.1], [20.0, 6.0])
        out = adjust_for_protein(phospho, protein)
        np.testing.assert_allclose(out["log2fc"], [1.5, -0.2])
        se = np.sqrt(np.array([0.3, 0.4]) ** 2 + np.array([0.2, 0.1]) ** 2)
        np.testing.assert_allclose(out["se"], se)
        df = (np.array([0.09, 0.16]) + np.array([0.04, 0.01])) ** 2 / (
            np.array([0.09, 0.16]) ** 2 / np.array([10.0, 8.0])
            + np.array([0.04, 0.01]) ** 2 / np.array([20.0, 6.0])
        )
        np.testing.assert_allclose(out["df"], df)
        np.testing.assert_allclose(out["t_stat"], np.array([1.5, -0.2]) / se)
        np.testing.assert_allclose(out["p_value"], 2 * stats.t.sf(np.abs(out["t_stat"]), df))
        np.testing.assert_allclose(
            out["fdr"], stats.false_discovery_control(out["p_value"], method="bh")
        )
        # df lies between the smaller df and the sum, as Satterthwaite's must
        assert (out["df"] >= [10.0, 6.0]).all() and (out["df"] <= [30.0, 14.0]).all()
        assert out["matched_protein"].tolist() == ["P1", "P2"]
        np.testing.assert_allclose(out["log2fc_phospho"], [2.0, 1.0])
        np.testing.assert_allclose(out["log2fc_protein"], [0.5, 1.2])

    def test_infinite_df_is_gaussian(self):
        phospho = _table(["P1|G|S1|M1"], [1.0], [0.3], [np.inf])
        protein = _table(["P1"], [0.1], [0.4], [np.inf])
        out = adjust_for_protein(phospho, protein)
        assert np.isinf(out["df"].iloc[0])
        assert out["p_value"].iloc[0] == pytest.approx(2 * stats.norm.sf(0.9 / 0.5))
        mixed = adjust_for_protein(phospho, _table(["P1"], [0.1], [0.4], [5.0]))
        assert mixed["df"].iloc[0] == pytest.approx((0.09 + 0.16) ** 2 / (0.16**2 / 5.0))

    def test_regulation_classes(self):
        sites = [f"P{i}|G|S1|M1" for i in range(1, 8)]
        #            site-specific  protein-driven  unresolved  none   no-protein  untested  opposite
        phospho = _table(
            sites,
            [3.0, 1.0, 1.0, 0.05, 2.0, np.nan, 1.0],
            [0.2, 0.2, 0.2, 0.2, 0.2, np.nan, 0.2],
            20.0,
        )
        protein = _table(
            ["P1", "P2", "P3", "P4", "P6", "P7"],
            [0.0, 0.9, 0.6, 0.0, 1.0, -0.9],
            [0.2, 0.2, 0.9, 0.2, 0.2, 0.2],
            20.0,
        )
        out = adjust_for_protein(phospho, protein, alpha=0.05)
        assert out["regulation_class"].tolist() == [
            "site_specific",
            "protein_driven",
            "unresolved",
            "not_regulated",
            "no_protein",
            "not_tested",
            "site_specific",  # protein moves the other way: the site changes even more
        ]
        assert list(out["regulation_class"].cat.categories) == list(REGULATION_CLASSES)
        assert np.isnan(out.loc[sites[4], "p_value"]) and out.loc[sites[4], "fdr_phospho"] < 0.05
        assert out.attrs["regulation_class_counts"]["site_specific"] == 2
        assert out.attrs["n_adjusted"] == 5 and out.attrs["protein_adjusted"] is True

    def test_missing_columns_and_bad_arguments(self):
        phospho = _table(["P1|G|S1|M1"], [1.0], [0.3], [10.0])
        protein = _table(["P1"], [0.1], [0.4], [10.0])
        with pytest.raises(ValueError, match="df_moderated"):
            adjust_for_protein(phospho.drop(columns="df_moderated"), protein)
        with pytest.raises(ValueError, match="protein_result lacks"):
            adjust_for_protein(phospho, protein.drop(columns="se"))
        with pytest.raises(ValueError, match="alpha"):
            adjust_for_protein(phospho, protein, alpha=1.5)
        with pytest.raises(ValueError, match="unique"):
            adjust_for_protein(phospho, pd.concat([protein, protein]))


def _paired_data(seed: int = 0, n_proteins: int = 300, n_per_group: int = 6):
    """Proteins with two sites each; a protein change and a site-specific change."""
    rng = np.random.default_rng(seed)
    group = np.repeat(["ctrl", "trt"], n_per_group)
    is_trt = group == "trt"
    protein = (
        rng.normal(22.0, 1.0, size=n_proteins) + rng.normal(size=(group.size, n_proteins)) * 0.25
    )
    protein[np.ix_(is_trt, np.arange(0, 60))] += 1.0  # protein goes up
    occupancy = rng.normal(-3.0, 0.5, size=2 * n_proteins)
    parent = np.repeat(np.arange(n_proteins), 2)
    sites = protein[:, parent] + occupancy + rng.normal(size=(group.size, 2 * n_proteins)) * 0.25
    site_specific = (parent >= 60) & (parent < 120)
    sites[np.ix_(is_trt, np.flatnonzero(site_specific))] += 1.0  # occupancy goes up
    # independent proteome measurement of the same biology
    protein_measured = protein + rng.normal(size=protein.shape) * 0.15
    sites[rng.random(sites.shape) < 0.2] = np.nan
    protein_measured[rng.random(protein_measured.shape) < 0.1] = np.nan

    def build(X, names, prefix):
        obs = pd.DataFrame({"condition": group}, index=[f"{prefix}{i}" for i in range(group.size)])
        a = ad.AnnData(X=np.nan_to_num(X), obs=obs)
        a.var_names = names
        a.layers[LAYER_INTENSITY_LOG2] = X
        return a

    protein_names = [f"P{i:04d}" for i in range(n_proteins)]
    site_names = [f"P{p:04d}|G{p}|S{10 + j}|M1" for j, p in enumerate(parent)]
    phospho = build(sites, site_names, "phos")
    proteome = build(protein_measured, protein_names, "prot")
    return phospho, proteome, parent


class TestEndToEnd:
    def test_separates_protein_from_site_changes(self):
        phospho, proteome, parent = _paired_data()
        tables = diff_exp_protein_adjusted(
            phospho, proteome, condition_column="condition", contrasts=[("trt", "ctrl")]
        )
        assert list(tables) == ["trt_vs_ctrl"]
        out = tables["trt_vs_ctrl"]
        assert list(out.index) == list(phospho.var_names)
        protein_up = parent < 60
        site_up = (parent >= 60) & (parent < 120)
        unchanged = parent >= 120
        # as measured, both kinds of site go up ...
        assert (out.loc[protein_up, "fdr_phospho"] < 0.05).mean() > 0.9
        assert (out.loc[site_up, "fdr_phospho"] < 0.05).mean() > 0.9
        # ... after adjustment only the site-specific ones remain (at some cost
        # in power: the protein's uncertainty is added to the site's)
        assert (out.loc[site_up, "fdr"] < 0.05).mean() > 0.7
        assert (out.loc[protein_up, "fdr"] < 0.05).mean() < 0.05
        assert (out.loc[unchanged, "fdr"] < 0.05).mean() < 0.03
        assert abs(out.loc[protein_up, "log2fc"].median()) < 0.1
        assert out.loc[site_up, "log2fc"].median() == pytest.approx(1.0, abs=0.1)
        classes = out["regulation_class"]
        assert (classes[protein_up] == "protein_driven").mean() > 0.8
        assert (classes[site_up] == "site_specific").mean() > 0.7
        assert (classes[site_up] == "protein_driven").sum() == 0
        assert (classes[protein_up] == "site_specific").sum() == 0
        assert (classes[unchanged] == "not_regulated").mean() > 0.9
        assert out.attrs["treatment"] == "trt" and out.attrs["control"] == "ctrl"

    def test_null_is_calibrated_and_conservative_when_samples_are_shared(self):
        """Sites follow their protein exactly: the adjusted change is null."""
        phospho, proteome, parent = _paired_data(seed=3, n_proteins=1500)
        out = diff_exp_protein_adjusted(
            phospho, proteome, condition_column="condition", contrasts=[("trt", "ctrl")]
        )["trt_vs_ctrl"]
        null = (parent < 60) | (parent >= 120)
        p = out.loc[null, "p_value"].dropna()
        assert len(p) > 2000
        # The site and its protein share the sample-to-sample variation, which the
        # formula does not credit: never anti-conservative, somewhat conservative.
        assert (p < 0.05).mean() < 0.055
        assert (p < 0.05).mean() > 0.005

    def test_top_level_exports_and_table_level_use(self):
        phospho, proteome, _ = _paired_data(seed=1, n_proteins=80)
        kwargs = {"condition_column": "condition", "contrasts": [("trt", "ctrl")]}
        site_table = ap.diff_exp_limma_contrasts(phospho, **kwargs)["trt_vs_ctrl"]
        protein_table = ap.diff_exp_limma_contrasts(proteome, **kwargs)["trt_vs_ctrl"]
        by_hand = ap.adjust_for_protein(site_table, protein_table)
        wrapped = ap.diff_exp_protein_adjusted(phospho, proteome, **kwargs)["trt_vs_ctrl"]
        pd.testing.assert_frame_equal(by_hand, wrapped)
        unlabelled = proteome.copy()
        unlabelled.obs = unlabelled.obs.rename(columns={"condition": "group"})
        with pytest.raises(KeyError, match="adata_protein.obs"):
            ap.diff_exp_protein_adjusted(phospho, unlabelled, **kwargs)
