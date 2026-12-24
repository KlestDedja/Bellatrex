import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from bellatrex import BellatrexExplain
from bellatrex.utilities import frmt_pretty_print, predict_helper
from bellatrex.visualization import plot_rules
from sklearn.ensemble import RandomForestRegressor


@pytest.mark.parametrize("tot_digits", [4, 8])
def test_plot_visuals_uses_fitted_prediction(tmp_path, monkeypatch, tot_digits):
    monkeypatch.setenv("BELLATREX_EXPLAIN_DIR", str(tmp_path))
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(100, 5)), columns=list("abcde"))
    y = X.a * 100 + X.c * 50 + 10
    forest = RandomForestRegressor(n_estimators=17, random_state=0).fit(X, y)
    grid = {"n_trees": [17], "n_clusters": [3], "n_dims": [2]}
    explainer = BellatrexExplain(forest, p_grid=grid).fit(X, y).explain(X, 7)
    fitted = explainer.tuned_method

    fig, axes = explainer.plot_visuals(plot_max_depth=2, tot_digits=tot_digits, show=False)
    try:
        fig.canvas.draw()
        expected = float(fitted.local_prediction().item())
        summary = fig.texts[-1].get_text()
        value, terms = summary.split(" (", 1)
        assert value == f"Bellatrex weighted prediction: {frmt_pretty_print(expected, tot_digits)}"
        assert terms.startswith("≈ ")
        weights = fitted.cluster_sizes / fitted.cluster_sizes.sum()
        for i, (tree_idx, weight) in enumerate(zip(fitted.final_trees_idx, weights)):
            leaf_pred = predict_helper(forest[tree_idx], fitted.sample.values).item()
            term = rf"{frmt_pretty_print(leaf_pred, tot_digits)}$\times${weight:.{tot_digits}g}"
            assert term in summary
            assert f"weight = {100 * weight:.{tot_digits}g}%" in axes[0, i].get_title()
    finally:
        plt.close(fig)


def test_plot_rules_displays_small_nonzero_weight():
    weights = [1 / 201, 200 / 201]
    fig, axes = plot_rules(
        rules=[["a <= 0.5"], ["a <= 0.5"]],
        preds=[[201.0], [0.0]],
        baselines=[[0.0], [0.0]],
        weights=weights,
    )
    try:
        assert "weight = 0.4975%" in axes[0, 0].get_title()
        assert (
            fig.texts[-1]
            .get_text()
            .startswith(f"Bellatrex weighted prediction: {frmt_pretty_print(1.0)} (≈ ")
        )
        assert r"$\times$0.004975" in fig.texts[-1].get_text()
    finally:
        plt.close(fig)
