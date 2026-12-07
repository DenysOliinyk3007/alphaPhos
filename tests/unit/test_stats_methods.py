"""The methods paragraph must say what the test did -- no more, no less."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("anndata")
import anndata as ad

import alphaphos as ap
from alphaphos.constants import LAYER_INTENSITY_LOG2
from alphaphos.stats import methods_text


def _adata(*, missing: float = 0.3, seed: int = 0, n_features: int = 300) -> ad.AnnData:
    """Three groups x 4 patients x 2 regions."""
    rng = np.random.default_rng(seed)
    rows = [
        (group, f"{group}_p{p}", region)
        for group in ("ctrl", "low", "high")
        for p in range(4)
        for region in ("r1", "r2")
    ]
    obs = pd.DataFrame(rows, columns=["condition", "patient", "region"])
    obs.index = [f"s{i:02d}" for i in range(len(obs))]
    X = rng.normal(20.0, 1.5, size=n_features) + rng.normal(size=(len(obs), n_features)) * (
        rng.uniform(0.3, 0.9, size=n_features)
    )
    shift = {p: rng.normal(size=n_features) * 0.5 for p in obs["patient"].unique()}
    X += np.stack([shift[p] for p in obs["patient"]])
    X[(obs["condition"] == "high").to_numpy(), :30] += 2.0
    if missing:
        X[rng.random(X.shape) < missing] = np.nan
    adata = ad.AnnData(X=np.nan_to_num(X), obs=obs)
    adata.var_names = [f"P{i:04d}|G{i}|S{i + 1}|M1" for i in range(n_features)]
    adata.layers[LAYER_INTENSITY_LOG2] = X
    return adata


class TestTwoGroups:
    def test_observed_values_are_described_with_their_counts(self):
        adata = _adata()
        result = ap.diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        text = methods_text(result)
        assert "between high (n = 8) and ctrl (n = 8)" in text
        assert "missing values were not imputed" in text
        assert "fewer than 2 measurements" in text
        n_tested = int(result["p_value"].notna().sum())
        assert f"Tested phosphorylation sites: {n_tested:,} of 300." in text
        assert f"({result.attrs['n_values_set_aside']:,} values)" in text
        assert f"alphaPhos {ap.__version__}" in text
        assert "Benjamini-Hochberg" in text
        # Not a repeated-measures or protein-adjusted analysis.
        assert "correlation" not in text
        assert "MSstatsPTM" not in text

    def test_stricter_rule_is_reported(self):
        adata = _adata()
        result = ap.diff_exp_limma(
            adata, condition_column="condition", comparison=("high", "ctrl"), min_obs_per_group=4
        )
        assert "fewer than 4 measurements" in methods_text(result)

    def test_complete_matrix_does_not_claim_missing_value_handling(self):
        adata = _adata(missing=0.0)
        result = ap.diff_exp(adata, condition_column="condition", contrasts=("high", "ctrl"))
        text = methods_text(result, feature="protein")
        assert "the data matrix had no missing values" in text
        assert "not imputed" not in text
        # Since 0.25.2 no test runs on InMoose; the text names limma's procedure.
        assert "InMoose" not in text
        assert "The procedure is that of limma" in text
        assert "Differential abundance of proteins" in text

    def test_constant_prior_is_named(self):
        adata = _adata()
        result = ap.diff_exp_limma(
            adata,
            condition_column="condition",
            comparison=("high", "ctrl"),
            advanced={"trend": False},
        )
        text = methods_text(result)
        assert "common prior variance" in text
        assert "limma-trend" not in text


class TestSeveralContrasts:
    def test_random_block_reports_the_correlation(self):
        adata = _adata()
        tables = ap.diff_exp_limma_contrasts(
            adata,
            condition_column="condition",
            contrasts={"high_vs_ctrl": ("high", "ctrl"), "low_vs_ctrl": ("low", "ctrl")},
            covariates=["region"],
            block_column="patient",
            block_model="random",
        )
        text = methods_text(tables)
        rho = tables["high_vs_ctrl"].attrs["block_correlation"]
        assert f"(consensus estimate {rho:.2f})" in text
        assert "generalised least squares" in text
        assert "for 2 comparisons (high vs ctrl and low vs ctrl" in text
        assert "ctrl (n = 8), high (n = 8) and low (n = 8)" in text
        assert "terms 'condition' and 'region'" in text
        assert "of all 3 groups" in text
        assert "within each comparison" in text
        for name, table in tables.items():
            assert f"{name}: {int(table['p_value'].notna().sum()):,} of 300" in text

    def test_fixed_block_is_a_model_term(self):
        adata = _adata(missing=0.0)
        tables = ap.diff_exp_limma_contrasts(
            adata,
            condition_column="region",
            contrasts={"r2_vs_r1": ("r2", "r1")},
            block_column="patient",
        )
        text = methods_text(tables)
        assert "'patient' as a fixed blocking factor" in text
        assert "consensus" not in text
        assert "the data matrix had no missing values" in text

    def test_one_table_of_the_dict_can_be_described_alone(self):
        adata = _adata()
        tables = ap.diff_exp_limma_contrasts(
            adata, condition_column="condition", contrasts={"high_vs_ctrl": ("high", "ctrl")}
        )
        text = methods_text(tables["high_vs_ctrl"])
        assert "between high (n = 8) and ctrl (n = 8)" in text
        # The model was fitted to all three groups, which the text must say.
        assert "of all 3 groups" in text


class TestAnova:
    def test_partial_f_test_is_explained(self):
        adata = _adata(missing=0.5)
        result = ap.diff_exp_anova(adata, condition_column="condition")
        text = methods_text(result)
        assert "moderated F-test" in text
        assert "the 3 groups of 'condition'" in text
        assert "compared the groups in which it was measured" in text
        assert "Two-sided" not in text

    def test_complete_groups_only(self):
        adata = _adata(missing=0.5)
        result = ap.diff_exp_anova(adata, condition_column="condition", partial=False)
        assert "compared the groups in which it was measured" not in methods_text(result)


class TestProteinAdjusted:
    def test_adjustment_and_classes_are_described(self):
        adata = _adata()
        rng = np.random.default_rng(1)
        protein = ad.AnnData(X=np.zeros((adata.n_obs, 300)), obs=adata.obs.copy())
        protein.var_names = [f"P{i:04d}" for i in range(300)]
        protein.layers[LAYER_INTENSITY_LOG2] = (
            rng.normal(22.0, 1.0, size=300) + rng.normal(size=(adata.n_obs, 300)) * 0.4
        )
        tables = ap.diff_exp_protein_adjusted(
            adata,
            protein,
            condition_column="condition",
            contrasts={"high_vs_ctrl": ("high", "ctrl")},
            alpha=0.01,
        )
        text = methods_text(tables)
        assert "MSstatsPTM" in text
        assert "Welch-Satterthwaite" in text
        assert "FDR < 0.01" in text
        n_adjusted = tables["high_vs_ctrl"].attrs["n_adjusted"]
        assert f"with a tested protein: {n_adjusted:,}." in text
        assert "adjusted t-statistics" in text


class TestReferencesAndErrors:
    def test_only_cited_references_are_listed_in_order(self):
        adata = _adata()
        result = ap.diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        text = methods_text(result)
        body, listing = text.split("\n\nReferences\n")
        entries = listing.splitlines()
        assert [e.split("]")[0] + "]" for e in entries] == [
            f"[{i}]" for i in range(1, len(entries) + 1)
        ]
        for i in range(1, len(entries) + 1):
            assert f"[{i}]" in body
        assert not any("MSstatsPTM" in e or "within-array" in e for e in entries)
        assert "\n" not in methods_text(result, references=False)

    def test_table_without_record_is_refused(self):
        adata = _adata()
        result = ap.diff_exp_limma(adata, condition_column="condition", comparison=("high", "ctrl"))
        stripped = pd.DataFrame(result.to_numpy(), index=result.index, columns=result.columns)
        with pytest.raises(ValueError, match="no analysis record"):
            methods_text(stripped)
        with pytest.raises(ValueError, match="no result tables"):
            methods_text({})

    def test_tables_of_different_analyses_are_refused(self):
        adata = _adata()
        plain = ap.diff_exp_limma_contrasts(
            adata, condition_column="condition", contrasts={"a": ("high", "ctrl")}
        )
        blocked = ap.diff_exp_limma_contrasts(
            adata,
            condition_column="condition",
            contrasts={"b": ("low", "ctrl")},
            block_column="patient",
            block_model="random",
        )
        with pytest.raises(ValueError, match="block_column"):
            methods_text({**plain, **blocked})
