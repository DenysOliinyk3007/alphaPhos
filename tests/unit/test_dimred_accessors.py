"""Tests for the DataFrame accessors in :mod:`alphaphos.dimred.accessors`."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphaphos.dimred.accessors import (
    get_pca_dataframe,
    get_pca_loadings,
    get_tsne_dataframe,
    get_umap_dataframe,
)

SCORES = np.arange(12, dtype=float).reshape(4, 3)  # 4 samples x 3 PCs
LOADINGS = np.array(
    [
        [0.1, -0.9, 0.0],
        [-0.8, 0.2, 0.1],
        [0.3, 0.3, -0.7],
        [0.0, 0.1, 0.2],
        [0.05, -0.05, 0.6],
    ]
)  # 5 features x 3 PCs


@pytest.fixture
def adata() -> ad.AnnData:
    a = ad.AnnData(
        X=np.zeros((4, 5)),
        obs=pd.DataFrame(
            {"condition": ["c", "c", "t", "t"], "batch": [1, 2, 1, 2]},
            index=["s0", "s1", "s2", "s3"],
        ),
        var=pd.DataFrame(index=[f"f{i}" for i in range(5)]),
    )
    a.obsm["X_pca"] = SCORES.copy()
    a.varm["PCs"] = LOADINGS.copy()
    a.uns["pca"] = {
        "variance_ratio": np.array([0.6, 0.3, 0.1]),
        "variance": np.array([6.0, 3.0, 1.0]),
        "method": "nipals",
    }
    return a


class TestPcaDataFrame:
    def test_scores_columns_and_index(self, adata):
        df = get_pca_dataframe(adata, include_obs=False)
        assert df.columns.tolist() == ["PC1", "PC2", "PC3"]
        assert df.index.tolist() == ["s0", "s1", "s2", "s3"]
        np.testing.assert_array_equal(df.to_numpy(), SCORES)

    def test_obs_columns_are_joined_after_scores(self, adata):
        df = get_pca_dataframe(adata)
        assert df.columns.tolist() == ["PC1", "PC2", "PC3", "condition", "batch"]
        assert df.loc["s2", "condition"] == "t"
        assert df.loc["s1", "batch"] == 2

    def test_n_components_truncates_scores_and_attrs(self, adata):
        df = get_pca_dataframe(adata, n_components=2, include_obs=False)
        assert df.columns.tolist() == ["PC1", "PC2"]
        assert df.attrs["variance_ratio"] == (0.6, 0.3)
        assert df.attrs["variance"] == (6.0, 3.0)

    def test_n_components_larger_than_available_is_clipped(self, adata):
        assert get_pca_dataframe(adata, n_components=10).filter(like="PC").shape[1] == 3

    def test_attrs_carry_scree_data_and_method(self, adata):
        df = get_pca_dataframe(adata)
        assert df.attrs["variance_ratio"] == (0.6, 0.3, 0.1)
        assert df.attrs["method"] == "nipals"

    def test_attrs_are_tuples_so_concat_works(self, adata):
        a = get_pca_dataframe(adata)
        b = get_pca_dataframe(adata)
        assert pd.concat([a, b]).shape[0] == 8

    def test_missing_pca_metadata_gives_empty_attrs(self, adata):
        del adata.uns["pca"]
        assert get_pca_dataframe(adata).attrs == {}

    def test_obs_index_is_returned_as_strings(self, adata):
        adata.obs_names = pd.Index(["0", "1", "2", "3"])
        assert get_pca_dataframe(adata).index.tolist() == ["0", "1", "2", "3"]

    def test_without_obs_columns_nothing_is_joined(self, adata):
        adata.obs = adata.obs.iloc[:, :0]
        assert get_pca_dataframe(adata).columns.tolist() == ["PC1", "PC2", "PC3"]

    def test_requires_pca_to_have_run(self):
        a = ad.AnnData(X=np.zeros((2, 2)))
        with pytest.raises(KeyError, match=r"X_pca.*Run alphaphos.dimred.pca"):
            get_pca_dataframe(a)


class TestEmbeddingDataFrames:
    def test_tsne_columns_attrs_and_obs(self, adata):
        adata.obsm["X_tsne"] = SCORES[:, :2].copy()
        adata.uns["tsne"] = {"perplexity": 5.0, "seed": 7, "ignored": "x"}
        df = get_tsne_dataframe(adata)
        assert df.columns.tolist() == ["tSNE1", "tSNE2", "condition", "batch"]
        np.testing.assert_array_equal(df[["tSNE1", "tSNE2"]].to_numpy(), SCORES[:, :2])
        assert df.attrs == {"perplexity": 5.0, "seed": 7}

    def test_umap_columns_attrs_and_obs(self, adata):
        adata.obsm["X_umap"] = SCORES[:, :2].copy()
        adata.uns["umap"] = {"n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean"}
        df = get_umap_dataframe(adata, include_obs=False)
        assert df.columns.tolist() == ["UMAP1", "UMAP2"]
        assert df.attrs == {"n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean"}

    def test_embeddings_keep_sample_alignment(self, adata):
        adata.obsm["X_umap"] = SCORES[:, :2].copy()
        df = get_umap_dataframe(adata)
        assert df.loc["s3", "UMAP1"] == SCORES[3, 0]
        assert df.loc["s3", "condition"] == "t"

    def test_tsne_requires_tsne_to_have_run(self, adata):
        with pytest.raises(KeyError, match=r"X_tsne.*alphaphos.dimred.tsne"):
            get_tsne_dataframe(adata)

    def test_umap_requires_umap_to_have_run(self, adata):
        with pytest.raises(KeyError, match=r"X_umap.*alphaphos.dimred.umap"):
            get_umap_dataframe(adata)


class TestPcaLoadings:
    def test_all_features_and_components_by_default(self, adata):
        df = get_pca_loadings(adata)
        assert df.index.tolist() == ["f0", "f1", "f2", "f3", "f4"]
        assert df.columns.tolist() == ["PC1", "PC2", "PC3"]
        np.testing.assert_array_equal(df.to_numpy(), LOADINGS)

    def test_n_components(self, adata):
        assert get_pca_loadings(adata, n_components=1).columns.tolist() == ["PC1"]

    def test_top_n_is_union_of_largest_absolute_loadings_in_feature_order(self, adata):
        df = get_pca_loadings(adata, n_components=3, top_n_per_pc=1)
        # |loading| maxima: PC1 -> f1 (0.8), PC2 -> f0 (0.9), PC3 -> f2 (0.7)
        assert df.index.tolist() == ["f0", "f1", "f2"]

    def test_top_n_only_considers_returned_components(self, adata):
        df = get_pca_loadings(adata, n_components=1, top_n_per_pc=2)
        # PC1 |loading| ranking: f1 0.8, f2 0.3, f0 0.1 ...
        assert df.index.tolist() == ["f1", "f2"]

    def test_top_n_larger_than_features_returns_everything(self, adata):
        assert get_pca_loadings(adata, top_n_per_pc=50).shape == (5, 3)

    def test_requires_pca_to_have_run(self):
        a = ad.AnnData(X=np.zeros((2, 2)))
        with pytest.raises(KeyError, match=r"varm\['PCs'\]"):
            get_pca_loadings(a)


class TestReturnedFramesAreCopies:
    """Editing a returned frame (a sign flip for a plot) must not edit the AnnData."""

    def test_pca_scores(self, adata):
        df = get_pca_dataframe(adata, include_obs=False)
        df.iloc[:, 0] *= -1.0
        np.testing.assert_array_equal(adata.obsm["X_pca"], SCORES)

    def test_pca_loadings(self, adata):
        df = get_pca_loadings(adata)
        df.iloc[0, 0] = 99.0
        np.testing.assert_array_equal(adata.varm["PCs"], LOADINGS)

    def test_tsne_and_umap(self, adata):
        adata.obsm["X_tsne"] = SCORES[:, :2].copy()
        adata.obsm["X_umap"] = SCORES[:, :2].copy()
        tsne = get_tsne_dataframe(adata, include_obs=False)
        umap = get_umap_dataframe(adata, include_obs=False)
        tsne.iloc[0, 0] = 99.0
        umap.iloc[0, 0] = 99.0
        np.testing.assert_array_equal(adata.obsm["X_tsne"], SCORES[:, :2])
        np.testing.assert_array_equal(adata.obsm["X_umap"], SCORES[:, :2])
