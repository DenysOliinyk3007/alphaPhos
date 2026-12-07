"""Input-mutation, layer-routing and audit contracts of the imputers.

Complements ``test_impute.py``: here the focus is on what happens to the
object the caller passes in (in place vs copy), which layers are touched, that
observed values survive, and that the hybrid audit table points at the right
cells.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphaphos.constants import (
    LAYER_INTENSITY_LOG2,
    LAYER_IS_IMPUTED,
    UNS_ALPHAPHOS,
    UNS_IMPUTATION,
)
from alphaphos.preprocess.impute import impute_hybrid, impute_knn_site_based, record_imputation
from alphaphos.stats.diff_exp import _HAS_STATS_DEPS

# rows = samples, columns = sites.  One missing cell at (sample 2, site 0).
KNN_X = np.array(
    [
        [1.0, 1.1, 10.0, 9.0],
        [2.0, 2.1, 20.0, 19.0],
        [np.nan, 5.0, 30.0, 29.0],
    ]
)

# 4 samples x 5 sites; site 4 is low abundance (~2), sites 0-3 high (~10-13).
HYBRID_X = np.array(
    [
        [10.5, 11.0, 12.0, 13.0, np.nan],  # (0, 4): missing, low-abundance site
        [10.5, 11.0, 12.0, 13.0, 2.0],
        [10.5, 11.0, np.nan, 13.0, 2.1],  # (2, 2): missing, high-abundance site
        [10.5, 11.0, 12.0, 13.0, 1.9],
    ]
)


def _adata(X: np.ndarray) -> ad.AnnData:
    a = ad.AnnData(
        X=X.copy(),
        obs=pd.DataFrame(
            {"group": list("abcd")[: X.shape[0]]}, index=[f"s{i}" for i in range(X.shape[0])]
        ),
        var=pd.DataFrame(index=[f"site{j}" for j in range(X.shape[1])]),
    )
    a.layers[LAYER_INTENSITY_LOG2] = X.copy()
    return a


IMPUTERS = [impute_knn_site_based, impute_hybrid]
IMPUTER_IDS = ["knn", "hybrid"]


@pytest.mark.parametrize("imputer", IMPUTERS, ids=IMPUTER_IDS)
class TestInputHandling:
    def _x(self, imputer):
        return KNN_X if imputer is impute_knn_site_based else HYBRID_X

    def test_copy_true_leaves_the_input_untouched(self, imputer):
        X = self._x(imputer)
        a = _adata(X)
        out = imputer(a, copy=True)
        assert out is not a
        np.testing.assert_array_equal(a.X, X)  # NaN-aware equality
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2], X)
        assert not np.isnan(out.layers[LAYER_INTENSITY_LOG2]).any()

    def test_in_place_fills_the_object_that_was_passed(self, imputer):
        a = _adata(self._x(imputer))
        out = imputer(a)
        assert out is a
        assert not np.isnan(a.layers[LAYER_INTENSITY_LOG2]).any()

    def test_canonical_layer_is_mirrored_into_X(self, imputer):
        a = _adata(self._x(imputer))
        imputer(a)
        np.testing.assert_array_equal(a.X, a.layers[LAYER_INTENSITY_LOG2])

    def test_observed_values_are_preserved_exactly(self, imputer):
        X = self._x(imputer)
        a = _adata(X)
        imputer(a)
        observed = ~np.isnan(X)
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2][observed], X[observed])

    def test_shape_obs_and_var_are_unchanged(self, imputer):
        X = self._x(imputer)
        a = _adata(X)
        obs, var = a.obs.copy(), a.var.copy()
        imputer(a)
        assert a.shape == X.shape
        pd.testing.assert_frame_equal(a.obs, obs)
        pd.testing.assert_frame_equal(a.var, var)

    def test_other_layers_are_left_alone(self, imputer):
        X = self._x(imputer)
        a = _adata(X)
        a.layers["raw_copy"] = X.copy()
        imputer(a)
        np.testing.assert_array_equal(a.layers["raw_copy"], X)

    def test_named_non_canonical_layer_does_not_touch_X_or_canonical_layer(self, imputer):
        X = self._x(imputer)
        a = _adata(X)
        a.layers["custom"] = X.copy()
        imputer(a, layer="custom")
        assert not np.isnan(a.layers["custom"]).any()
        np.testing.assert_array_equal(a.X, X)
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2], X)

    def test_layer_none_fills_X_and_leaves_the_layer(self, imputer):
        X = self._x(imputer)
        a = _adata(X)
        imputer(a, layer=None)
        assert not np.isnan(a.X).any()
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2], X)

    def test_site_without_any_observation_is_rejected_with_advice(self, imputer):
        X = self._x(imputer).copy()
        X[:, 1] = np.nan
        a = _adata(X)
        with pytest.raises(
            ValueError, match=r"1 feature\(s\) have no observed values.*filter_by_completeness"
        ):
            imputer(a)
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2], X)

    def test_complete_matrix_comes_back_unchanged(self, imputer):
        X = np.arange(12, dtype=float).reshape(3, 4)
        a = _adata(X)
        imputer(a)
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2], X)


class TestKnnValues:
    def test_default_k_borrows_from_the_single_nearest_site(self):
        # n_samples = 3 -> k = int(sqrt(3)) = 1 ; nearest site to site 0 over
        # samples 0-1 is site 1 (1.1, 2.1), whose sample-2 value is 5.0.
        a = impute_knn_site_based(_adata(KNN_X))
        assert a.layers[LAYER_INTENSITY_LOG2][2, 0] == pytest.approx(5.0)

    def test_uniform_mean_over_k_nearest_sites(self):
        # two nearest sites to site 0 are site 1 (5.0) and site 3 (29.0)
        a = impute_knn_site_based(_adata(KNN_X), n_neighbors=2)
        assert a.layers[LAYER_INTENSITY_LOG2][2, 0] == pytest.approx(17.0)

    def test_distance_weighting_pulls_towards_the_closer_site(self):
        a = impute_knn_site_based(_adata(KNN_X), n_neighbors=2, weights="distance")
        value = a.layers[LAYER_INTENSITY_LOG2][2, 0]
        assert 5.0 < value < 17.0


class TestHybridAudit:
    def test_audit_points_at_exactly_the_missing_cells_with_their_strategy(self):
        _, audit = impute_hybrid(_adata(HYBRID_X), return_audit=True)
        rows = {(r.sample_idx, r.site_idx): r.strategy for r in audit.itertuples()}
        assert rows == {(0, 4): "MNAR_Gaussian", (2, 2): "MAR_KNN"}

    def test_audit_covers_every_missing_cell_once(self):
        _, audit = impute_hybrid(_adata(HYBRID_X), return_audit=True)
        missing = {(int(i), int(j)) for i, j in np.argwhere(np.isnan(HYBRID_X))}
        pairs = list(zip(audit["sample_idx"], audit["site_idx"], strict=True))
        assert len(pairs) == len(set(pairs)) == len(missing)
        assert set(pairs) == missing

    def test_audit_is_empty_when_nothing_is_missing(self):
        X = np.arange(12, dtype=float).reshape(4, 3)
        _, audit = impute_hybrid(_adata(X), return_audit=True)
        assert audit.empty
        assert list(audit.columns) == ["sample_idx", "site_idx", "strategy"]

    def test_mar_cell_is_the_mean_of_the_two_nearest_sites(self):
        # n_samples = 4 -> k = 2.  Site 2 is closest to sites 1 (11.0) and 3
        # (13.0); site 0 is further away (offset 1.5 instead of 1.0).
        a = impute_hybrid(_adata(HYBRID_X))
        assert a.layers[LAYER_INTENSITY_LOG2][2, 2] == pytest.approx(12.0)

    def test_mnar_cell_is_drawn_from_the_downshifted_sample_distribution(self):
        a = impute_hybrid(_adata(HYBRID_X))
        value = a.layers[LAYER_INTENSITY_LOG2][0, 4]
        observed = HYBRID_X[0, :4]
        mu, sigma = observed.mean(), observed.std(ddof=1)
        centre, width = mu - 1.8 * sigma, 0.3 * sigma
        assert abs(value - centre) < 5 * width

    def test_same_seed_reproduces_and_other_seed_differs(self):
        one = impute_hybrid(_adata(HYBRID_X), copy=True, gaussian_seed=3)
        two = impute_hybrid(_adata(HYBRID_X), copy=True, gaussian_seed=3)
        other = impute_hybrid(_adata(HYBRID_X), copy=True, gaussian_seed=4)
        np.testing.assert_array_equal(one.X, two.X)
        assert one.X[0, 4] != other.X[0, 4]

    def test_return_audit_with_copy_keeps_input_untouched(self):
        a = _adata(HYBRID_X)
        out, audit = impute_hybrid(a, copy=True, return_audit=True)
        assert out is not a
        assert len(audit) == 2
        np.testing.assert_array_equal(a.X, HYBRID_X)


@pytest.mark.parametrize("imputer", IMPUTERS, ids=IMPUTER_IDS)
class TestImputationRecord:
    """The imputers overwrite measured-or-missing with numbers; they must say where."""

    def _x(self, imputer):
        return KNN_X if imputer is impute_knn_site_based else HYBRID_X

    def test_mask_marks_exactly_the_cells_that_were_filled(self, imputer):
        X = self._x(imputer)
        a = imputer(_adata(X))
        mask = a.layers[LAYER_IS_IMPUTED]
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, np.isnan(X))

    def test_record_names_the_method_its_parameters_and_the_counts(self, imputer):
        X = self._x(imputer)
        a = imputer(_adata(X))
        record = a.uns[UNS_ALPHAPHOS][UNS_IMPUTATION]
        method = "knn_site_based" if imputer is impute_knn_site_based else "hybrid"
        assert record["methods"] == [method]
        assert record["layer"] == LAYER_INTENSITY_LOG2
        assert record["n_imputed_values"] == int(np.isnan(X).sum())
        assert record["fraction_imputed"] == pytest.approx(np.isnan(X).mean())
        assert set(record["parameters"]) == {method}
        # every stored value can be written to h5ad: no None anywhere
        assert all(value is not None for value in record["parameters"][method].values())

    def test_copy_true_leaves_the_input_without_mask_and_record(self, imputer):
        a = _adata(self._x(imputer))
        out = imputer(a, copy=True)
        assert LAYER_IS_IMPUTED in out.layers
        assert LAYER_IS_IMPUTED not in a.layers
        assert UNS_IMPUTATION not in a.uns.get(UNS_ALPHAPHOS, {})

    def test_a_second_call_that_fills_nothing_keeps_mask_and_record(self, imputer):
        X = self._x(imputer)
        a = imputer(_adata(X))
        record = dict(a.uns[UNS_ALPHAPHOS][UNS_IMPUTATION])
        imputer(a)  # nothing is missing any more
        np.testing.assert_array_equal(a.layers[LAYER_IS_IMPUTED], np.isnan(X))
        assert a.uns[UNS_ALPHAPHOS][UNS_IMPUTATION] == record

    def test_complete_matrix_gets_an_empty_mask_and_no_record(self, imputer):
        a = imputer(_adata(np.arange(12, dtype=float).reshape(3, 4)))
        assert not a.layers[LAYER_IS_IMPUTED].any()
        assert UNS_IMPUTATION not in a.uns.get(UNS_ALPHAPHOS, {})

    def test_layer_none_is_recorded_as_X(self, imputer):
        a = imputer(_adata(self._x(imputer)), layer=None)
        assert a.uns[UNS_ALPHAPHOS][UNS_IMPUTATION]["layer"] == "X"


class TestImputationRecordAcrossCalls:
    def test_two_imputers_on_two_layers_are_both_recorded(self):
        a = _adata(HYBRID_X)
        other = HYBRID_X.copy()
        other[1, 0] = np.nan  # a cell that only the second layer is missing
        a.layers["other"] = other
        impute_hybrid(a)
        impute_knn_site_based(a, layer="other")
        record = a.uns[UNS_ALPHAPHOS][UNS_IMPUTATION]
        assert record["methods"] == ["hybrid", "knn_site_based"]
        assert set(record["parameters"]) == {"hybrid", "knn_site_based"}
        np.testing.assert_array_equal(
            a.layers[LAYER_IS_IMPUTED], np.isnan(HYBRID_X) | np.isnan(other)
        )
        assert record["n_imputed_values"] == int((np.isnan(HYBRID_X) | np.isnan(other)).sum())

    def test_a_mask_of_the_wrong_shape_is_refused(self):
        a = _adata(KNN_X)
        with pytest.raises(ValueError, match="filled has shape"):
            record_imputation(
                a, filled=np.zeros((2, 2), dtype=bool), method="x", layer=None, parameters={}
            )

    def test_object_with_record_survives_a_round_trip_to_disk(self, tmp_path):
        a = impute_hybrid(_adata(HYBRID_X))
        path = tmp_path / "imputed.h5ad"
        a.write_h5ad(path)
        back = ad.read_h5ad(path)
        np.testing.assert_array_equal(back.layers[LAYER_IS_IMPUTED], np.isnan(HYBRID_X))
        assert list(back.uns[UNS_ALPHAPHOS][UNS_IMPUTATION]["methods"]) == ["hybrid"]


class _StubAutoencoder:
    """Stands in for the PIMMS model: fills every missing cell with its column mean."""

    epochs_trained_ = 1

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y=None, **kwargs):
        return self

    def transform(self, X):
        return X.fillna(X.mean())


@pytest.fixture
def stubbed_pimms(monkeypatch):
    """``impute_pimms`` without torch and pimms-learn: the wrapper is what is tested."""
    import importlib.util
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    pimmslearn = types.ModuleType("pimmslearn")
    pimmslearn.__version__ = "stub"
    transformer = types.ModuleType("pimmslearn.sklearn.ae_transformer")
    transformer.AETransformer = _StubAutoencoder
    stubs = {
        "torch": torch,
        "pimmslearn": pimmslearn,
        "pimmslearn.sklearn": types.ModuleType("pimmslearn.sklearn"),
        "pimmslearn.sklearn.ae_transformer": transformer,
    }
    if importlib.util.find_spec("matplotlib") is None:
        stubs["matplotlib"] = types.ModuleType("matplotlib")
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    from alphaphos.preprocess.impute_pimms import impute_pimms

    return impute_pimms


class TestPimmsWrapperRecord:
    """The PIMMS wrapper leaves the same mask and record as the other imputers."""

    def test_mask_and_record_are_written(self, stubbed_pimms):
        # Given a matrix with two missing cells, fewer samples than PIMMS was benchmarked on
        with pytest.warns(UserWarning, match="benchmarked"):
            # When the wrapper runs (the model is a stub)
            a = stubbed_pimms(_adata(HYBRID_X), model="DAE", epochs_max=3, seed=7)
        # Then the filled cells are marked and the shared record names the method
        np.testing.assert_array_equal(a.layers[LAYER_IS_IMPUTED], np.isnan(HYBRID_X))
        assert not np.isnan(a.layers[LAYER_INTENSITY_LOG2]).any()
        record = a.uns[UNS_ALPHAPHOS][UNS_IMPUTATION]
        assert record["methods"] == ["pimms"]
        assert record["parameters"]["pimms"] == {"model": "DAE", "seed": 7, "epochs_max": 3}
        assert record["n_imputed_values"] == 2
        assert record["layer"] == LAYER_INTENSITY_LOG2
        # and the PIMMS-specific record is still there
        assert a.uns[UNS_ALPHAPHOS]["pimms_impute"]["n_imputed_cells"] == 2

    def test_copy_true_leaves_the_input_untouched(self, stubbed_pimms):
        a = _adata(HYBRID_X)
        with pytest.warns(UserWarning, match="benchmarked"):
            out = stubbed_pimms(a, copy=True)
        assert LAYER_IS_IMPUTED in out.layers
        assert LAYER_IS_IMPUTED not in a.layers
        np.testing.assert_array_equal(a.layers[LAYER_INTENSITY_LOG2], HYBRID_X)

    @pytest.mark.skipif(not _HAS_STATS_DEPS, reason="complete matrix: inmoose + patsy path")
    def test_differential_test_reports_the_pimms_values(self, stubbed_pimms):
        # Given an object imputed by the wrapper
        from alphaphos.stats import diff_exp_limma, methods_text

        rng = np.random.default_rng(0)
        X = 20 + rng.normal(size=(8, 60))
        X[rng.random(X.shape) < 0.2] = np.nan
        X[:, 0] = 20 + rng.normal(size=8)  # one complete site, so no site is empty
        a = ad.AnnData(
            X=np.nan_to_num(X),
            obs=pd.DataFrame({"group": ["a"] * 4 + ["b"] * 4}, index=[f"s{i}" for i in range(8)]),
            var=pd.DataFrame(index=[f"P{j:05d}|G{j}|S{j + 1}|M1" for j in range(60)]),
        )
        a.layers[LAYER_INTENSITY_LOG2] = X.copy()
        n_missing = int(np.isnan(X).sum())
        with pytest.warns(UserWarning, match="benchmarked"):
            stubbed_pimms(a)
        # When it is tested
        result = diff_exp_limma(a, condition_column="group", comparison=("b", "a"))
        # Then the result and the methods paragraph say what was imputed, and how
        assert result.attrs["imputation"]["methods"] == ("pimms",)
        assert result.attrs["imputation"]["n_imputed_values"] == n_missing
        assert "PIMMS" in methods_text(result)
