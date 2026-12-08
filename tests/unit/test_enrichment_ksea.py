"""Tests for alphaphos.enrichment.ksea.

Combines fast unit tests on synthetic inputs with a couple of
integration-style checks on the real EGF walkthrough result (skipped if
the walkthrough hasn't been run locally).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

from alphaphos.enrichment import (
    TEST_FIXTURE_PATH,
    kinase_activity,
    load_ptm_ks_network,
)
from alphaphos.enrichment.ksea._scores import collapse_variants, substrate_counts, ulm_scores
from alphaphos.enrichment.ksea.network import validate_network

REPO = Path(__file__).resolve().parents[2]
EGF_DIFF_EXP = REPO / "test_data" / "walkthrough_output" / "egf_diff_exp_result.tsv"
OMNIPATH_CACHE = REPO / "test_data" / "walkthrough_output" / "omnipath_ks_human.parquet"


# ---------------------------------------------------------------------------
# Network validation
# ---------------------------------------------------------------------------


class TestValidateNetwork:
    def test_accepts_minimal_schema(self):
        net = pd.DataFrame({"source": ["K1", "K1", "K2"], "target": ["S1", "S2", "S3"]})
        out = validate_network(net)
        assert "weight" in out.columns
        assert (out["weight"] == 1.0).all()

    def test_missing_columns_raises(self):
        with pytest.raises(ValueError, match="missing required columns"):
            validate_network(pd.DataFrame({"kinase": ["K1"], "site": ["S1"]}))

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_network(pd.DataFrame({"source": [], "target": [], "weight": []}))

    def test_non_dataframe_raises(self):
        with pytest.raises(ValueError, match="DataFrame"):
            validate_network({"source": ["K1"], "target": ["S1"]})

    def test_preserves_extra_columns(self):
        net = pd.DataFrame(
            {
                "source": ["K1"],
                "target": ["S1"],
                "confidence": ["high"],
                "n_sources": [3],
            }
        )
        out = validate_network(net)
        assert "confidence" in out.columns
        assert "n_sources" in out.columns


# ---------------------------------------------------------------------------
# PTM-DB network loader (needs mini fixture)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not TEST_FIXTURE_PATH.exists(),
    reason=f"PTM DB fixture missing at {TEST_FIXTURE_PATH}",
)
class TestLoadPtmKsNetwork:
    def test_returns_decoupler_schema(self):
        net = load_ptm_ks_network(db_path=TEST_FIXTURE_PATH, require_curated=False)
        assert not net.empty
        for col in ("source", "target", "weight"):
            assert col in net.columns
        assert net["weight"].dtype == float

    def test_deduplicated_on_source_target(self):
        net = load_ptm_ks_network(db_path=TEST_FIXTURE_PATH, require_curated=False)
        dup = net.duplicated(subset=["source", "target"]).sum()
        assert dup == 0

    def test_min_curation_confidence_filter(self):
        # 'high' should be strictly a subset of 'low'.
        net_low = load_ptm_ks_network(
            db_path=TEST_FIXTURE_PATH,
            require_curated=False,
            min_curation_confidence="low",
        )
        net_hi = load_ptm_ks_network(
            db_path=TEST_FIXTURE_PATH,
            require_curated=False,
            min_curation_confidence="high",
        )
        assert len(net_hi) <= len(net_low)


# ---------------------------------------------------------------------------
# kinase_activity — synthetic
# ---------------------------------------------------------------------------


class TestKinaseActivitySynthetic:
    """Hand-crafted BYO network + diff-exp with known expected direction."""

    def _make_synthetic_result(self, kinase_up: str, kinase_down: str, seed: int = 0):
        rng = np.random.default_rng(seed)
        substrates_up = [f"UP_S{i}" for i in range(30)]  # substrates of `kinase_up`
        substrates_down = [f"DN_S{i}" for i in range(30)]
        random_sites = [f"RND_S{i}" for i in range(200)]
        all_sites = substrates_up + substrates_down + random_sites
        # log2fc: +3 for kinase_up substrates, -3 for kinase_down, noise otherwise
        log2fc = (
            [3.0] * len(substrates_up)
            + [-3.0] * len(substrates_down)
            + list(rng.normal(0, 0.5, len(random_sites)))
        )
        diff_exp = pd.DataFrame({"log2fc": log2fc}, index=all_sites)
        net = pd.DataFrame(
            {
                "source": [kinase_up] * len(substrates_up)
                + [kinase_down] * len(substrates_down)
                + ["NOISE_K"] * 10,
                "target": substrates_up + substrates_down + random_sites[:10],
                "weight": 1.0,
            }
        )
        return diff_exp, net

    def test_ulm_recovers_expected_direction(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP", "KIN_DOWN")
        result = kinase_activity(
            diff_exp,
            stat_col="log2fc",
            network=net,
            method="ulm",
            min_substrates=5,
        )
        row_up = result[result["kinase"] == "KIN_UP"].iloc[0]
        row_dn = result[result["kinase"] == "KIN_DOWN"].iloc[0]
        assert row_up["score"] > 0 and row_up["direction"] == "up"
        assert row_dn["score"] < 0 and row_dn["direction"] == "down"
        assert row_up["fdr"] < 0.05
        assert row_dn["fdr"] < 0.05

    def test_mlm_also_recovers_direction(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP2", "KIN_DOWN2")
        result = kinase_activity(
            diff_exp,
            stat_col="log2fc",
            network=net,
            method="mlm",
            min_substrates=5,
        )
        assert (result["kinase"] == "KIN_UP2").any()
        assert (result["kinase"] == "KIN_DOWN2").any()
        row_up = result[result["kinase"] == "KIN_UP2"].iloc[0]
        row_dn = result[result["kinase"] == "KIN_DOWN2"].iloc[0]
        assert row_up["score"] > 0
        assert row_dn["score"] < 0

    def test_p_value_and_fdr_are_consistent(self):
        # Twelve kinases with random substrates: a spread of p-values, so BH changes them.
        rng = np.random.default_rng(11)
        sites = [f"P{i:05d}_S{i + 1}" for i in range(600)]
        diff_exp = pd.DataFrame({"log2fc": rng.normal(size=600)}, index=sites)
        net = pd.DataFrame(
            {
                "source": np.repeat([f"K{k:02d}" for k in range(12)], 25),
                "target": np.concatenate(
                    [rng.choice(sites, size=25, replace=False) for _ in range(12)]
                ),
                "weight": 1.0,
            }
        )
        for method in ("ulm", "mlm"):
            result = kinase_activity(
                diff_exp, network=net, method=method, min_substrates=5, stat_col="log2fc"
            )
            assert len(result) == 12
            expected = stats.false_discovery_control(result["p_value"].to_numpy(), method="bh")
            np.testing.assert_allclose(result["fdr"].to_numpy(), expected)
            assert (result["p_value"] <= result["fdr"]).all()
            # MLM used to hand the raw p on as "fdr".
            assert (result["p_value"] < result["fdr"]).any()

    def test_ulm_p_value_is_that_of_a_regression_over_all_sites(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP5", "KIN_DOWN5")
        result = kinase_activity(
            diff_exp, network=net, method="ulm", min_substrates=5, stat_col="log2fc"
        )
        row = result.set_index("kinase").loc["KIN_UP5"]
        member = diff_exp.index.isin(net.loc[net["source"] == "KIN_UP5", "target"]).astype(float)
        fit = stats.linregress(member, diff_exp["log2fc"].to_numpy())
        assert row["score"] == pytest.approx(fit.slope / fit.stderr, rel=1e-10)
        assert row["p_value"] == pytest.approx(fit.pvalue, rel=1e-10)

    def test_untested_sites_are_left_out_and_counted(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP6", "KIN_DOWN6")
        with_untested = diff_exp.copy()
        untested = with_untested.index[::7]
        with_untested.loc[untested, "log2fc"] = np.nan
        result = kinase_activity(
            with_untested, network=net, method="ulm", min_substrates=5, stat_col="log2fc"
        )
        reference = kinase_activity(
            diff_exp.drop(index=untested),
            network=net,
            method="ulm",
            min_substrates=5,
            stat_col="log2fc",
        )
        pd.testing.assert_frame_equal(result, reference)
        provenance = result.attrs["provenance"]
        assert provenance["n_input_sites"] == len(diff_exp)
        assert provenance["n_sites_tested"] == len(diff_exp) - len(untested)

    def test_mlm_fits_kinases_with_identical_substrates_once(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP7", "KIN_DOWN7")
        twin = net.loc[net["source"] == "KIN_UP7"].assign(source="KIN_TWIN")
        result = kinase_activity(
            diff_exp,
            network=pd.concat([net, twin]),
            method="mlm",
            min_substrates=5,
            stat_col="log2fc",
        ).set_index("kinase")
        assert result.loc["KIN_TWIN", "score"] == result.loc["KIN_UP7", "score"]
        assert result.loc["KIN_TWIN", "p_value"] == result.loc["KIN_UP7", "p_value"]
        assert result.loc["KIN_UP7", "score"] > 5
        assert result.attrs["provenance"]["identical_substrate_sets"] == [["KIN_TWIN", "KIN_UP7"]]
        # The twin does not disturb the others.
        alone = kinase_activity(
            diff_exp, network=net, method="mlm", min_substrates=5, stat_col="log2fc"
        ).set_index("kinase")
        assert result.loc["KIN_DOWN7", "score"] == pytest.approx(alone.loc["KIN_DOWN7", "score"])

    def test_mlm_refuses_sets_that_are_combinations_of_others(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP8", "KIN_DOWN8")
        union = net.loc[net["source"].isin(["KIN_UP8", "KIN_DOWN8"])].assign(source="KIN_BOTH")
        with pytest.raises(RuntimeError, match="ulm"):
            kinase_activity(
                diff_exp,
                network=pd.concat([net, union]),
                method="mlm",
                min_substrates=5,
                stat_col="log2fc",
            )

    def test_min_substrates_filter(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP3", "KIN_DOWN3")
        # NOISE_K has only 10 substrates in the network; asking for 20 min drops it
        r_low = kinase_activity(
            diff_exp, stat_col="log2fc", network=net, method="ulm", min_substrates=5
        )
        r_hi = kinase_activity(
            diff_exp, stat_col="log2fc", network=net, method="ulm", min_substrates=20
        )
        assert "NOISE_K" in r_low["kinase"].values
        assert "NOISE_K" not in r_hi["kinase"].values

    def test_bad_method_raises(self):
        with pytest.raises(ValueError, match="method must be"):
            kinase_activity(
                pd.DataFrame({"log2fc": [1.0]}, index=["S1"]),
                network=pd.DataFrame({"source": ["K"], "target": ["S1"]}),
                method="viper",
            )

    def test_bad_network_string_raises(self):
        with pytest.raises(ValueError, match="network must be"):
            kinase_activity(
                pd.DataFrame({"log2fc": [1.0]}, index=["S1"]),
                network="phosphositeplus",
            )

    def test_bad_fdr_method_raises(self):
        with pytest.raises(ValueError, match="fdr_method must be"):
            kinase_activity(
                pd.DataFrame({"log2fc": [1.0]}, index=["S1"]),
                network=pd.DataFrame({"source": ["K"], "target": ["S1"]}),
                method="ulm",
                fdr_method="by",
            )

    def test_anova_shape_raises_helpful_error(self):
        # diff_exp_anova output: 'F' + 'fdr', no 'log2fc' -> signed
        # KSEA is undefined, so we want a clear pointer to the fix.
        anova = pd.DataFrame(
            {"F": [15.0, 2.0], "fdr": [0.001, 0.5]},
            index=["S1", "S2"],
        )
        with pytest.raises(ValueError, match="ANOVA|diff_exp_anova"):
            kinase_activity(
                anova,
                network=pd.DataFrame({"source": ["K"], "target": ["S1"]}),
                method="ulm",
            )

    def test_missing_stat_col_without_F_raises_plain_error(self):
        df = pd.DataFrame({"log2fc": [1.0]}, index=["S1"])
        with pytest.raises(ValueError, match="not in diff_exp_result columns"):
            kinase_activity(
                df,
                network=pd.DataFrame({"source": ["K"], "target": ["S1"]}),
                method="ulm",
                stat_col="nonexistent",
            )

    def test_provenance_stamped(self):
        diff_exp, net = self._make_synthetic_result("KIN_UP4", "KIN_DOWN4")
        result = kinase_activity(
            diff_exp, network=net, method="ulm", min_substrates=5, stat_col="log2fc"
        )
        prov = result.attrs["provenance"]
        assert prov["method"] == "ulm"
        assert prov["network"] == "user_supplied"
        assert prov["n_kinases_tested"] == len(result)
        assert prov["engine"] == "alphaphos"


# ---------------------------------------------------------------------------
# kinase_activity — arguments, MLM, agreement with decoupler
# ---------------------------------------------------------------------------


def _overlapping_network(seed: int = 1, n_sites: int = 800, n_kinases: int = 25, weights=None):
    """Kinases with random, overlapping substrate sets; K03 responds."""
    rng = np.random.default_rng(seed)
    sites = np.array([f"P{i:05d}_S{i}" for i in range(n_sites)])
    table = pd.DataFrame({"log2fc": rng.normal(size=n_sites)}, index=sites)
    rows = []
    for k in range(n_kinases):
        targets = rng.choice(sites, size=int(rng.integers(5, 60)), replace=False)
        rows.append(pd.DataFrame({"source": f"K{k:02d}", "target": targets, "weight": 1.0}))
    net = pd.concat(rows, ignore_index=True)
    if weights is not None:
        net["weight"] = rng.choice(weights, size=len(net))
    table.loc[net.loc[net["source"] == "K03", "target"], "log2fc"] += 1.5
    return table, net


class TestArguments:
    def test_samples_are_refused_with_a_pointer_to_diff_exp(self):
        # Given an AnnData instead of a result table
        ad = pytest.importorskip("anndata")
        table, net = _overlapping_network()
        adata = ad.AnnData(np.zeros((2, len(table))))
        # Then kinase_activity asks for the diff_exp table
        with pytest.raises(TypeError, match=r"result table .* run ap.diff_exp"):
            kinase_activity(adata, network=net)

    def test_bad_arguments(self):
        table, net = _overlapping_network()
        with pytest.raises(ValueError, match="method must be"):
            kinase_activity(table, stat_col="log2fc", network=net, method="viper")
        with pytest.raises(ValueError, match="min_substrates must be an integer >= 1"):
            kinase_activity(table, stat_col="log2fc", network=net, min_substrates=0)
        with pytest.raises(TypeError, match="pandas DataFrame"):
            kinase_activity(table.to_numpy(), network=net)

    def test_the_relabelled_null_is_gone(self):
        table, net = _overlapping_network()
        with pytest.raises(TypeError, match="null"):
            kinase_activity(table, stat_col="log2fc", network=net, null="relabel")

    def test_fdr_method_is_deprecated(self):
        table, net = _overlapping_network()
        with pytest.warns(DeprecationWarning, match="fdr_method"):
            kinase_activity(table, stat_col="log2fc", network=net, fdr_method="bh")


class TestMlmIsTheJointRegression:
    def test_scores_are_the_t_values_of_one_least_squares_fit(self):
        # Given kinases with overlapping substrate sets and signed weights
        table, net = _overlapping_network(weights=[-1.0, 0.5, 1.0])
        # When MLM scores them
        result = kinase_activity(table, stat_col="log2fc", network=net, method="mlm")
        # Then every score is the t-value of the kinase's coefficient in one
        # regression with an intercept and all kinases
        kinases = sorted(net["source"].unique())
        W = (
            net.pivot_table(index="target", columns="source", values="weight", aggfunc="first")
            .reindex(index=table.index, columns=kinases)
            .fillna(0.0)
            .to_numpy()
        )
        X = np.hstack([np.ones((len(table), 1)), W])
        y = table["log2fc"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        df = len(y) - X.shape[1]
        se = np.sqrt(resid @ resid / df * np.diag(np.linalg.inv(X.T @ X)))
        expected = pd.Series(beta[1:] / se[1:], index=kinases)
        got = result.set_index("kinase")["score"]
        np.testing.assert_allclose(got.loc[kinases], expected, rtol=1e-9)
        np.testing.assert_allclose(
            result.set_index("kinase").loc[kinases, "p_value"],
            2 * stats.t.sf(np.abs(expected), df),
            rtol=1e-9,
        )


class TestMatchesDecoupler:
    """The scores are those of decoupler's ULM / MLM (run where it is installed)."""

    @pytest.mark.parametrize("method", ["ulm", "mlm"])
    @pytest.mark.parametrize("weights", [None, [-1.0, 0.5, 1.0]])
    def test_scores_and_p_values(self, method, weights):
        dc = pytest.importorskip("decoupler")
        table, net = _overlapping_network(weights=weights)
        ours = kinase_activity(table, stat_col="log2fc", network=net, method=method)
        ours = ours.set_index("kinase")
        fn = dc.mt.ulm if method == "ulm" else dc.mt.mlm
        data = pd.DataFrame([table["log2fc"].to_numpy()], index=["c"], columns=table.index)
        score, p = fn(data=data, net=net, tmin=5, verbose=False)
        score, p = score.iloc[0].astype(float), p.iloc[0].astype(float)
        assert set(ours.index) == set(score.index)
        np.testing.assert_allclose(ours.loc[score.index, "score"], score, rtol=1e-10)
        if method == "ulm":
            # decoupler returns Benjamini-Hochberg-adjusted p-values for ULM
            np.testing.assert_allclose(ours.loc[p.index, "fdr"], p, rtol=1e-6)
        else:
            # ... and raw p-values for MLM, floored at machine epsilon
            above = p > 1e-15
            np.testing.assert_allclose(ours.loc[p.index[above], "p_value"], p[above], rtol=1e-9)


# ---------------------------------------------------------------------------
# kinase_activity — alphaphos key handling
# ---------------------------------------------------------------------------


class TestAlphaphosKeyAutoConversion:
    def test_auto_canonicalises_alphaphos_keys(self):
        # Diff exp indexed by alphaphos keys (Protein|Gene|Site|Mult).
        # kinase_activity should convert them to Protein_AApos before
        # matching the network.
        diff_exp = pd.DataFrame(
            {"log2fc": [3.0, 3.0, 3.0, 3.0, 3.0, -0.1, -0.2, 0.05, -0.03, 0.1]},
            index=[
                "P00001|GENE1|S100|M1",
                "P00001|GENE1|S110|M1",
                "P00001|GENE1|S120|M1",
                "P00001|GENE1|S130|M1",
                "P00001|GENE1|S140|M1",
                "P00002|GENE2|S200|M1",
                "P00002|GENE2|S210|M1",
                "P00002|GENE2|S220|M1",
                "P00003|GENE3|S300|M1",
                "P00003|GENE3|S310|M1",
            ],
        )
        # Network: MY_KIN targets sites via Protein_AApos IDs
        net = pd.DataFrame(
            {
                "source": ["MY_KIN"] * 5,
                "target": [f"P00001_S{i}" for i in (100, 110, 120, 130, 140)],
                "weight": 1.0,
            }
        )
        result = kinase_activity(
            diff_exp, network=net, method="ulm", min_substrates=5, stat_col="log2fc"
        )
        # If canonicalisation worked, MY_KIN should surface with a strong positive score
        assert (result["kinase"] == "MY_KIN").any()
        row = result[result["kinase"] == "MY_KIN"].iloc[0]
        assert row["score"] > 0
        assert row["direction"] == "up"


# ---------------------------------------------------------------------------
# Integration on the real EGF walkthrough result
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not EGF_DIFF_EXP.exists() or not OMNIPATH_CACHE.exists(),
    reason="EGF walkthrough outputs missing; run examples/egf_walkthrough.py first",
)
class TestEGFRealData:
    """Real-data validation on the EGF +/- Spectronaut dataset."""

    @pytest.fixture(scope="class")
    def egf_result(self):
        return pd.read_csv(EGF_DIFF_EXP, sep="\t", index_col=0)

    def test_ulm_omnipath_finds_canonical_egf_kinases(self, egf_result):
        ksea = kinase_activity(
            egf_result,
            stat_col="log2fc",
            network="omnipath",
            method="ulm",
            min_substrates=5,
            cache_path=OMNIPATH_CACHE,
        )
        # Expected canonical EGF-signaling kinases in the top-20
        expected = {"EGF", "BRAF", "MAP2K3", "MAPKAPK2", "MAP3K8", "RAF1"}
        top20 = set(ksea.sort_values("score", ascending=False).head(20)["kinase"])
        matched = top20 & expected
        assert len(matched) >= 4, f"only {len(matched)} of {expected} in top-20: {matched}"

    def test_gsk3b_down_regulated(self, egf_result):
        # GSK3B is inhibited by AKT downstream of EGF — expected in the bottom.
        ksea = kinase_activity(
            egf_result,
            stat_col="log2fc",
            network="omnipath",
            method="ulm",
            min_substrates=5,
            cache_path=OMNIPATH_CACHE,
        )
        assert "GSK3B" in ksea["kinase"].values, "GSK3B missing from OmniPath scoring"
        gsk3b = ksea[ksea["kinase"] == "GSK3B"].iloc[0]
        assert gsk3b["score"] < 0, f"GSK3B expected down; got score={gsk3b['score']}"
        assert gsk3b["direction"] == "down"

    def test_ptm_db_network_produces_similar_top20(self, egf_result):
        ksea_omni = kinase_activity(
            egf_result,
            method="ulm",
            network="omnipath",
            min_substrates=5,
            cache_path=OMNIPATH_CACHE,
            stat_col="log2fc",
        )
        ksea_ptm = kinase_activity(
            egf_result, method="ulm", network="ptm_db", min_substrates=5, stat_col="log2fc"
        )
        top20_o = set(ksea_omni.sort_values("score", ascending=False).head(20)["kinase"])
        top20_p = set(ksea_ptm.sort_values("score", ascending=False).head(20)["kinase"])
        overlap = top20_o & top20_p
        # Two different networks should agree on at least 10/20 top kinases on
        # a strong signal like EGF stimulation.
        assert len(overlap) >= 10, (
            f"top-20 overlap between OmniPath and PTM-DB is only {len(overlap)}"
        )

    def test_mlm_runs_on_omnipath_once_identical_sets_are_merged(self, egf_result):
        # OmniPath at default filtering holds kinases with identical tested
        # substrates, which used to make MLM's design singular.
        ksea = kinase_activity(
            egf_result,
            method="mlm",
            network="omnipath",
            min_substrates=5,
            cache_path=OMNIPATH_CACHE,
            stat_col="log2fc",
        )
        groups = ksea.attrs["provenance"]["identical_substrate_sets"]
        assert groups, "expected kinases with identical substrate sets in OmniPath"
        by_kinase = ksea.set_index("kinase")
        for members in groups:
            present = [m for m in members if m in by_kinase.index]
            assert by_kinase.loc[present, "score"].nunique() <= 1
        # No runaway scores from near-collinear columns.
        assert ksea["score"].abs().max() < 100
        assert (ksea["fdr"] >= ksea["p_value"] - 1e-12).all()
        assert "MAPKAPK2" in set(ksea.sort_values("score", ascending=False).head(10)["kinase"])

    def test_mlm_succeeds_on_high_confidence_ptm_db(self, egf_result):
        # A smaller / higher-confidence network is what MLM wants.
        small_net = load_ptm_ks_network(require_curated=True, min_curation_confidence="high")
        ksea = kinase_activity(
            egf_result, method="mlm", network=small_net, min_substrates=5, stat_col="log2fc"
        )
        assert not ksea.empty
        top10 = set(ksea.sort_values("score", ascending=False).head(10)["kinase"])
        expected = {"MAPKAPK2", "EGFR", "MAPK1", "MAP2K1", "BRAF"}
        matched = top10 & expected
        assert len(matched) >= 3, f"MLM top-10 missed too many EGF-canonical kinases: {matched}"


# ---------------------------------------------------------------------------
# Building blocks of the score
# ---------------------------------------------------------------------------


class TestCollapseVariants:
    def test_largest_magnitude_wins_and_keeps_its_sign(self):
        values = np.array([[1.0, -3.0, 2.0, np.nan, 0.5], [np.nan, np.nan, -1.0, 4.0, 0.0]])
        group = np.array([0, 0, 1, 1, -1])  # two site ids; the last key has none
        out = collapse_variants(values, group, 3)
        np.testing.assert_array_equal(out[:, 0], [-3.0, np.nan])
        np.testing.assert_array_equal(out[:, 1], [2.0, 4.0])
        assert np.isnan(out[:, 2]).all()  # a site id without any key

    def test_zero_is_a_tested_value(self):
        values = np.array([[0.0, np.nan], [np.nan, np.nan]])
        out = collapse_variants(values, np.array([0, 0]), 1)
        assert out[0, 0] == 0.0 and np.isnan(out[1, 0])

    def test_matches_kinase_activity_on_multiplicity_variants(self):
        # Given a site quantified as M1 and M2 with opposite, unequal statistics
        rng = np.random.default_rng(0)
        sites = [f"P{i:03d}_S{i + 1}" for i in range(40)]
        keys = [f"P{i:03d}|G{i}|S{i + 1}|M1" for i in range(40)]
        keys += [f"P{i:03d}|G{i}|S{i + 1}|M2" for i in range(10)]
        table = pd.DataFrame({"t_stat": rng.normal(size=len(keys))}, index=keys)
        net = pd.DataFrame({"source": "K", "target": sites[:15], "weight": 1.0})
        result = kinase_activity(table, stat_col="t_stat", network=net)

        group = np.r_[np.arange(40), np.arange(10)]
        per_site = collapse_variants(table["t_stat"].to_numpy()[None, :], group, 40)
        membership = sparse.csr_matrix((np.arange(40) < 15).astype(float)[:, None])
        scores = ulm_scores(per_site, membership)
        n_substrates = substrate_counts(per_site, membership)
        assert scores[0, 0] == pytest.approx(float(result["score"].iloc[0]), rel=1e-12)
        assert n_substrates[0, 0] == 15


class TestUlmScores:
    def test_is_the_t_value_of_the_slope(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(3, 200))
        values[1, rng.random(200) < 0.3] = np.nan
        membership = np.zeros((200, 2))
        membership[:25, 0] = 1.0
        membership[40:90, 1] = rng.uniform(0.5, 2.0, size=50)  # weighted network
        scores = ulm_scores(values, sparse.csr_matrix(membership))
        n_substrates = substrate_counts(values, sparse.csr_matrix(membership))
        for row in range(3):
            tested = np.isfinite(values[row])
            for kinase in range(2):
                fit = stats.linregress(membership[tested, kinase], values[row, tested])
                assert scores[row, kinase] == pytest.approx(fit.slope / fit.stderr, rel=1e-10)
                assert n_substrates[row, kinase] == (membership[tested, kinase] != 0).sum()

    def test_kinase_without_tested_substrate_has_no_score(self):
        values = np.r_[np.full(10, np.nan), np.arange(30.0)][None, :]
        membership = sparse.csr_matrix((np.arange(40) < 10).astype(float)[:, None])
        scores = ulm_scores(values, membership)
        assert np.isnan(scores[0, 0]) and substrate_counts(values, membership)[0, 0] == 0
