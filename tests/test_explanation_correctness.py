"""Regression coverage for the 0.4.2 explanation correctness fixes."""

import warnings

import numpy as np
import pandas as pd
import pytest
from bellatrex import BellatrexExplain
from bellatrex.tree_dissimilarity import TreeDissimilarity
from bellatrex.tree_extraction import TreeExtraction
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.metrics.pairwise import cosine_distances
from sksurv.ensemble import RandomSurvivalForest


@pytest.fixture
def data():
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(40, 4)), columns=list("abcd"))
    return X, X.a + 2 * X.b


def extraction(clf, sample, **options):
    params = dict(
        proj_method=None,
        dissim_method="rules",
        feature_represent="weighted",
        n_trees=4,
        n_dims=2,
        n_clusters=1,
        pre_select_loss="L2",
        fidelity_measure="L2",
        clf=clf,
        oracle_sample=None,
        set_up="multi-target" if clf.n_outputs_ > 1 else "regression",
        sample=sample,
        verbose=0,
    )
    params.update(options)
    return TreeExtraction(**params)


@pytest.mark.parametrize("metric", ["cosine", "cos", "fidel-cosine"])
def test_cosine_scores_every_tree(monkeypatch, data, metric):
    X, y = data
    clf = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, np.column_stack([y, -y]))
    predictions = [np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), np.array([[-1.0, 0.0]])]

    def predict(model, sample):
        if model is clf:
            return np.array([[1.0, 0.0]])
        return predictions[clf.estimators_.index(model)]

    monkeypatch.setattr("bellatrex.tree_extraction.predict_helper", predict)
    candidate = extraction(clf, X.iloc[[0]], pre_select_loss=metric, n_trees=2)
    losses, _ = candidate.calcul_tree_proximity_loss(candidate.sample)
    np.testing.assert_allclose(losses, [0.0, 1.0, 2.0])
    _, selected = candidate.preselect_represent_cluster_trees()
    np.testing.assert_array_equal(selected.index, [0, 1])


@pytest.mark.parametrize("metric", ["cosine", "cos", "fidel-cosine"])
@pytest.mark.parametrize("oracle", [None, [0.0, 1.0], pd.Series([0.0, 1.0])])
def test_cosine_fidelity_accepts_prediction_vectors(monkeypatch, data, metric, oracle):
    X, y = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, np.column_stack([y, -y]))
    candidate = extraction(clf, X.iloc[[0]], fidelity_measure=metric)
    monkeypatch.setattr(candidate, "local_prediction", lambda: np.array([[1.0, 0.0]]))
    monkeypatch.setattr(candidate, "oracle_prediction", lambda: np.array([[1.0, 1.0]]))
    expected = 1 / np.sqrt(2) if oracle is None else 0.0
    assert candidate.score(metric, oracle) == pytest.approx(expected)


def test_cosine_zero_prediction_vectors_have_zero_fidelity(data):
    X, _ = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, np.zeros((len(X), 2)))
    candidate = extraction(clf, X.iloc[[0]], pre_select_loss="cosine", fidelity_measure="cosine")
    losses, _ = candidate.calcul_tree_proximity_loss(candidate.sample)
    np.testing.assert_array_equal(losses, np.ones(4))
    candidate.main_fit()
    assert candidate.score("cosine", None) == 0.0


def test_cosine_fidelity_rejects_scalar_oracle(data):
    X, y = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, np.column_stack([y, -y]))
    candidate = extraction(clf, X.iloc[[0]], fidelity_measure="cosine").main_fit()
    with pytest.raises(ValueError, match="cosine.*multi-output"):
        candidate.score("cosine", 1.0)


@pytest.mark.parametrize("option", ["pre_select_trees", "fidelity_measure"])
@pytest.mark.parametrize("task", ["binary", "regression", "survival"])
def test_cosine_rejects_scalar_tasks(data, option, task):
    X, y = data
    if task == "binary":
        clf = RandomForestClassifier(n_estimators=4, random_state=0)
        y = y > 0
    elif task == "survival":
        clf = RandomSurvivalForest(n_estimators=4, random_state=0)
        y = np.rec.fromarrays(
            [np.ones(len(X), dtype=bool), np.arange(1, len(X) + 1.0)], names=["event", "time"]
        )
    else:
        clf = RandomForestRegressor(n_estimators=4, random_state=0)
    explainer = BellatrexExplain(clf, **{option: "cosine"}).fit(X, y)
    with pytest.raises(ValueError, match="cosine.*multi-output"):
        explainer.explain(X, 0)


@pytest.mark.parametrize("task", ["multi-target", "multi-label"])
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_cosine_explanation_end_to_end(data, task, n_jobs):
    X, y = data
    targets = np.column_stack([y, X.c - X.d])
    if task == "multi-label":
        targets = targets > 0
        clf = RandomForestClassifier(n_estimators=6, max_depth=3, random_state=0)
    else:
        clf = RandomForestRegressor(n_estimators=6, max_depth=3, random_state=0)
    explainer = (
        BellatrexExplain(
            clf,
            pre_select_trees="cosine",
            fidelity_measure="cosine",
            n_jobs=n_jobs,
            p_grid={"n_trees": [4, 6], "n_dims": [None], "n_clusters": [1]},
        )
        .fit(X, targets)
        .explain(X, 0)
    )
    candidate = explainer.tuned_method
    expected = (
        1
        - cosine_distances(
            candidate.oracle_prediction().reshape(1, -1),
            candidate.local_prediction().reshape(1, -1),
        )[0, 0]
    )
    assert candidate.sample_score == pytest.approx(expected)
    assert -1 <= candidate.sample_score <= 1


@pytest.mark.parametrize("prefit", [False, True])
def test_explain_requires_explainer_fit(data, prefit):
    X, y = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0)
    if prefit:
        clf.fit(X, y)
    explainer = BellatrexExplain(clf)
    with pytest.raises(NotFittedError, match=r"fit\(\)"):
        explainer.explain(X, 0)


def test_failed_fit_does_not_leave_explainer_ready(data):
    X, y = data
    explainer = BellatrexExplain(RandomForestRegressor(n_estimators=4, random_state=0)).fit(X, y)
    explainer.p_grid = []
    with pytest.raises(ValueError, match="list"):
        explainer.fit(X, y)
    with pytest.raises(NotFittedError):
        explainer.explain(X, 0)


@pytest.mark.parametrize("idx", [0.5, True, "0"])
def test_sample_index_must_be_an_integer(data, idx):
    X, y = data
    explainer = BellatrexExplain(RandomForestRegressor(n_estimators=4, random_state=0)).fit(X, y)
    with pytest.raises(TypeError, match="idx.*integer"):
        explainer.explain(X, idx)


@pytest.mark.parametrize(
    "option,value",
    [
        ("proj_method", "unknown-projection"),
        ("dissim_method", "unknown-distance"),
        ("feature_represent", "unknown-representation"),
        ("pre_select_loss", "unknown-selection"),
        ("fidelity_measure", "unknown-fidelity"),
    ],
)
def test_invalid_options_name_the_rejected_value(data, option, value):
    X, y = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match=value):
        extraction(clf, X.iloc[[0]], **{option: value})


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("failure", ["value-error", "warning-error", "nan", "inf"])
def test_search_skips_failed_candidates_without_refitting_winner(
    monkeypatch, data, n_jobs, failure
):
    X, y = data
    calls = []
    original_fit = TreeExtraction.main_fit
    original_score = TreeExtraction.score

    def fit(candidate):
        calls.append(candidate.n_trees)
        if candidate.n_trees == 4:
            if failure == "value-error":
                raise ValueError("unusable candidate")
            if failure == "warning-error":
                raise ConvergenceWarning("did not converge")
        return original_fit(candidate)

    def score(candidate, *args):
        if candidate.n_trees == 4:
            return np.nan if failure == "nan" else np.inf
        return original_score(candidate, *args)

    monkeypatch.setattr(TreeExtraction, "main_fit", fit)
    monkeypatch.setattr(TreeExtraction, "score", score)
    with pytest.warns(UserWarning, match="Skipping candidate"):
        explainer = (
            BellatrexExplain(
                RandomForestRegressor(n_estimators=4, random_state=0),
                n_jobs=n_jobs,
                p_grid={"n_trees": [3, 4], "n_dims": [None], "n_clusters": [1]},
            )
            .fit(X, y)
            .explain(X, 0)
        )
    assert explainer.tuned_method.n_trees == 3
    assert sorted(calls) == [3, 4]
    assert np.isfinite(explainer.tuned_method.sample_score)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_all_failed_candidates_raise_a_useful_error(monkeypatch, data, n_jobs):
    X, y = data

    def fail(candidate):
        raise ConvergenceWarning("did not converge")

    monkeypatch.setattr(TreeExtraction, "main_fit", fail)
    explainer = BellatrexExplain(
        RandomForestRegressor(n_estimators=4, random_state=0),
        n_jobs=n_jobs,
        p_grid={"n_trees": [3, 4], "n_dims": [None], "n_clusters": [1]},
    ).fit(X, y)
    with pytest.warns(UserWarning, match="Skipping candidate"):
        with pytest.raises(RuntimeError, match="No hyperparameter configuration"):
            explainer.explain(X, 0)
    assert explainer.tuned_method is None


def test_usable_convergence_warning_remains_visible(monkeypatch, data):
    X, y = data
    original_fit = TreeExtraction.main_fit

    def fit(candidate):
        warnings.warn("usable result", ConvergenceWarning)
        return original_fit(candidate)

    monkeypatch.setattr(TreeExtraction, "main_fit", fit)
    with pytest.warns(ConvergenceWarning, match="usable result"):
        explainer = (
            BellatrexExplain(
                RandomForestRegressor(n_estimators=4, random_state=0),
                p_grid={"n_trees": [4], "n_dims": [None], "n_clusters": [1]},
            )
            .fit(X, y)
            .explain(X, 0)
        )
    assert np.isfinite(explainer.tuned_method.sample_score)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_promoted_convergence_warning_rejects_candidate(monkeypatch, data, n_jobs):
    X, y = data
    original_fit = TreeExtraction.main_fit

    def fit(candidate):
        if candidate.n_trees == 3:
            warnings.warn("did not converge", ConvergenceWarning)
        return original_fit(candidate)

    monkeypatch.setattr(TreeExtraction, "main_fit", fit)
    with warnings.catch_warnings():
        with pytest.warns(UserWarning, match="Skipping candidate"):
            warnings.simplefilter("error", ConvergenceWarning)
            explainer = (
                BellatrexExplain(
                    RandomForestRegressor(n_estimators=4, random_state=0),
                    n_jobs=n_jobs,
                    p_grid={"n_trees": [3, 4], "n_dims": [None], "n_clusters": [1]},
                )
                .fit(X, y)
                .explain(X, 0)
            )
    assert explainer.tuned_method.n_trees == 4


@pytest.mark.parametrize("proj_method", [None, "PCA", "MDS"])
@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "dissim_method,feature_represent",
    [
        ("rules", "weighted"),
        ("rules", "by_samples"),
        ("rules", "simple"),
        ("trees", "weighted"),
        ("trees", "by_samples"),
        ("trees", "simple"),
    ],
)
def test_projection_and_representation_options(data, proj_method, dissim_method, feature_represent):
    X, y = data
    clf = RandomForestRegressor(n_estimators=6, max_depth=3, random_state=0).fit(X, y)
    candidate = extraction(
        clf,
        X.iloc[[0]],
        proj_method=proj_method,
        dissim_method=dissim_method,
        feature_represent=feature_represent,
    )
    _, selected = candidate.preselect_represent_cluster_trees()
    assert selected.proj_data.shape[0] == 4
    assert np.isfinite(np.asarray(selected.proj_data)).all()
    if proj_method == "MDS":
        expected = TreeDissimilarity(
            clf, "regression", selected.index, dissim_method, feature_represent, candidate.sample
        ).return_avg_dissim_and_matrix()[1]
        np.testing.assert_allclose(selected.matrix, expected)
        np.testing.assert_allclose(selected.matrix, selected.matrix.T)
        np.testing.assert_allclose(np.diag(selected.matrix), 0)
        _, repeated = candidate.preselect_represent_cluster_trees()
        np.testing.assert_allclose(selected.proj_data, repeated.proj_data)
    candidate.main_fit()
    assert len(candidate.final_trees_idx) == 1
    assert candidate.cluster_sizes.sum() == 4
    assert np.isfinite(candidate.score("L2", None))


@pytest.mark.parametrize("n_trees", [1, 4])
def test_mds_handles_stump_rules_without_random_noise(data, n_trees):
    X, _ = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, np.ones(len(X)))
    candidate = extraction(clf, X.iloc[[0]], proj_method="MDS", n_trees=n_trees)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        candidate.main_fit()
    assert candidate.score("L2", None) == pytest.approx(1.0)


def test_mds_remains_compatible_with_legacy_constructor(monkeypatch, data):
    X, y = data
    clf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, y)
    candidate = extraction(clf, X.iloc[[0]], proj_method="MDS")
    seen = {}

    class LegacyMDS:
        def __init__(self, n_components, metric, n_init, max_iter, random_state, dissimilarity):
            assert metric is True
            assert dissimilarity == "precomputed"
            assert n_init == 4
            self.n_components = n_components

        def fit_transform(self, matrix):
            seen["matrix"] = matrix
            return np.zeros((len(matrix), self.n_components))

    monkeypatch.setattr("bellatrex.tree_extraction.MDS", LegacyMDS)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    projected = candidate.dim_reduction(matrix)
    np.testing.assert_array_equal(seen["matrix"], matrix)
    assert projected.shape == (2, 2)


def test_degenerate_clusters_are_skipped(data):
    X, _ = data
    explainer = BellatrexExplain(
        RandomForestRegressor(n_estimators=4, random_state=0),
        proj_method="MDS",
        p_grid={"n_trees": [4], "n_dims": [2], "n_clusters": [2, 1]},
    ).fit(X, np.ones(len(X)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explainer.explain(X, np.int64(0))
    assert any("Skipping candidate" in str(w.message) for w in caught)
    assert explainer.tuned_method.n_clusters == 1
    assert explainer.tuned_method.sample_score == pytest.approx(1.0)
