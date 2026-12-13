import numpy as np
import pandas as pd
import pytest
from bellatrex import BellatrexExplain
from bellatrex.tree_extraction import TreeExtraction
from sklearn.datasets import make_regression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor


@pytest.fixture
def extraction():
    return TreeExtraction(
        proj_method="PCA",
        dissim_method="rules",
        feature_represent="simple",
        n_trees=6,
        n_dims=2,
        n_clusters=1,
        pre_select_loss="L2",
        fidelity_measure="L2",
        clf=None,
        oracle_sample=None,
        set_up="regression",
        sample=None,
        verbose=0,
    )


@pytest.mark.parametrize("n_dims", [1, 2, 20, 0.9])
def test_pca_matches_sklearn_and_caps_integer_dimensions(extraction, n_dims):
    vectors = pd.DataFrame(np.random.default_rng(42).normal(size=(6, 4)))
    extraction.n_dims = n_dims
    expected_dims = min(n_dims, *vectors.shape) if n_dims >= 1 else n_dims
    expected = PCA(n_components=expected_dims, random_state=0).fit_transform(vectors)
    np.testing.assert_allclose(extraction.dim_reduction(vectors), expected)


@pytest.mark.parametrize("proj_method,n_dims", [(None, 2), (None, 0.9), ("PCA", None)])
def test_projection_bypass_preserves_original_vectors(extraction, proj_method, n_dims):
    vectors = pd.DataFrame([[0, 1, 2], [3, 4, 5]], index=[7, 9])
    extraction.set_params(proj_method=proj_method, n_dims=n_dims)
    assert extraction.dim_reduction(vectors) is vectors


@pytest.mark.parametrize("proj_method", ["MDS", "TSNE", "invalid"])
def test_unsupported_projection_is_rejected(extraction, proj_method):
    with pytest.raises(ValueError, match="proj_method must be 'PCA' or None"):
        BellatrexExplain(RandomForestRegressor(), proj_method=proj_method)
    # Mutated extraction options must also fail, even when n_dims disables projection.
    extraction.set_params(proj_method=proj_method, n_dims=None)
    with pytest.raises(ValueError, match="proj_method must be 'PCA' or None"):
        extraction.dim_reduction(np.ones((3, 2)))


@pytest.mark.parametrize("dissim_method", ["rules", "trees"])
@pytest.mark.parametrize(
    "proj_method,n_dims", [("PCA", 2), ("PCA", None), (None, 2), ("PCA", "all")]
)
def test_explanation_uses_feature_vectors_directly(dissim_method, proj_method, n_dims):
    X, y = make_regression(n_samples=30, n_features=5, random_state=0)
    X = pd.DataFrame(X)
    explainer = (
        BellatrexExplain(
            RandomForestRegressor(n_estimators=8, max_depth=3, random_state=0),
            proj_method=proj_method,
            dissim_method=dissim_method,
            feature_represent="simple",
            p_grid={"n_trees": [6], "n_dims": [n_dims], "n_clusters": [1]},
        )
        .fit(X, y)
        .explain(X, 0)
    )
    extraction = explainer.tuned_method
    _, selected = extraction.preselect_represent_cluster_trees()
    assert selected.matrix.shape == (6, X.shape[1])
    if proj_method == "PCA" and n_dims == 2:
        expected = PCA(n_components=2, random_state=0).fit_transform(selected.matrix)
        np.testing.assert_allclose(selected.proj_data, expected)
    else:
        assert selected.proj_data is selected.matrix
    assert len(extraction.final_trees_idx) == 1
    assert extraction.cluster_sizes.sum() == 6
    assert np.isfinite(extraction.local_prediction()).all()
