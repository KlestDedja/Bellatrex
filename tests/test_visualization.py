import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # for headless testing
import matplotlib.pyplot as plt
from bellatrex import BellatrexExplain
from bellatrex.utilities import rule_to_file
from bellatrex.visualization import parse, plot_rules, read_rules
from sklearn.ensemble import RandomForestRegressor


# --- plot_rules ---
def test_plot_rules_basic():
    rules = [["feature_1 <= 0.5", "feature_2 > 1.0"]]
    preds = [[0.2, 0.8]]
    baselines = [[0.1]]
    weights = [1.0]
    fig, axs = plot_rules(rules, preds, baselines, weights)
    assert fig is not None
    assert axs is not None
    plt.close(fig)


def test_plot_rules_with_other_preds():
    rules = [["feature_1 <= 0.5", "feature_2 > 1.0"]]
    preds = [[0.2, 0.8]]
    baselines = [[0.1]]
    weights = [1.0]
    other_preds = [[0.15, 0.85]]
    fig, axs = plot_rules(rules, preds, baselines, weights, other_preds=other_preds)
    assert fig is not None
    plt.close(fig)


def test_plot_rules_with_preds_distr():
    rules = [["feature_1 <= 0.5", "feature_2 > 1.0"]]
    preds = [[0.2, 0.8]]
    baselines = [[0.1]]
    weights = [1.0]
    preds_distr = np.random.normal(0.5, 0.1, 100)
    fig, axs = plot_rules(rules, preds, baselines, weights, preds_distr=preds_distr)
    assert fig is not None
    plt.close(fig)


def test_plot_rules_with_conf_level():
    rules = [["feature_1 <= 0.5", "feature_2 > 1.0"]]
    preds = [[0.2, 0.8]]
    baselines = [[0.1]]
    weights = [1.0]
    other_preds = [[0.15, 0.85]]
    fig, axs = plot_rules(rules, preds, baselines, weights, other_preds=other_preds, conf_level=0.9)
    assert fig is not None
    plt.close(fig)


def test_plot_rules_with_bbox_pred():
    rules = [["feature_1 <= 0.5", "feature_2 > 1.0"]]
    preds = [[0.2, 0.8]]
    baselines = [[0.1]]
    weights = [1.0]
    fig, axs = plot_rules(rules, preds, baselines, weights, b_box_pred=0.7)
    assert fig is not None
    plt.close(fig)


# --- parse ---
def test_parse_latex_and_parenthesis():
    s = "feature_1 <= 0.5 (val=0.3)"
    out = parse(s)
    assert r"$\\leq$" in out or "$\\leq$" in out
    s2 = "feature_2 >= 1.0 (val=1.2)"
    out2 = parse(s2)
    assert r"$\\geq$" in out2 or "$\\geq$" in out2


def test_parse_removes_after_paren():
    s = "feature_1 <= 0.5 (val=0.3)"
    out = parse(s)
    assert "(" not in out or out.endswith("(")


# --- read_rules ---
def test_read_rules(tmp_path):
    rule_file = tmp_path / "rules.txt"
    extra_file = tmp_path / "rules_extra.txt"
    rule_file.write_text("""
RULE WEIGHT: 0.5
Baseline prediction: 0.1
node: feature_1 <= 0.5 --> 0.2
node: feature_2 > 1.0 --> 0.8
leaf
Bellatrex prediction: 0.8
""")
    extra_file.write_text("""
Baseline prediction: 0.1
node: feature_1 <= 0.5 --> 0.2
node: feature_2 > 1.0 --> 0.8
leaf
""")
    rules, preds, baselines, weights, other_preds = read_rules(str(rule_file), str(extra_file))
    assert isinstance(rules, list)
    assert isinstance(preds, list)
    assert isinstance(baselines, list)
    assert isinstance(weights, list)
    assert isinstance(other_preds, list)
    # Test without extra file
    rules2, preds2, baselines2, weights2, other_preds2 = read_rules(str(rule_file))
    assert other_preds2 is None


@pytest.mark.parametrize(
    "feature_name",
    [
        "lymph_nodes",
        "node_count",
        "leaf_area",
        "node",
        "leaf",
        "node: count",
        "leaf: area",
        "age>65",
        "x:y",
        "RULE WEIGHT",
        "Baseline prediction",
        "RULE WEIGHT: 0.25",
        "Baseline prediction: 1",
    ],
)
def test_read_rules_feature_names_round_trip(tmp_path, feature_name):
    X = pd.DataFrame({feature_name: [0.0, 1.0, 2.0, 3.0]})
    forest = RandomForestRegressor(n_estimators=1, max_depth=1, bootstrap=False, random_state=0)
    forest.fit(X, [0.0, 0.0, 1.0, 1.0])
    rule_file = tmp_path / "rules.txt"
    with rule_file.open("w", encoding="utf-8") as stream:
        rule_to_file(forest.estimators_[0], X.iloc[[3]], 1.0, max_features_print=10, f=stream)

    rules, preds, baselines, weights, other_preds = read_rules(rule_file, rule_file)

    *name, operator, threshold = rules[0][0].split()
    assert (name, operator, float(threshold)) == (feature_name.split(), ">", 1.5)
    assert (preds, baselines, weights, other_preds) == ([[1.0]], [[0.5]], [1.0], [[1.0]])


def test_plot_rounds_thresholds_outward():
    assert parse("a > 1.2345669865608215") == "a > 1.23456"
    assert parse("a <= 1.234561") == r"a $\leq$ 1.23457"
    assert parse("a > -1.234561e-8") == "a > -1.23457e-08"
    assert parse("a <= -1.234567") == r"a $\leq$ -1.23456"


def test_plot_preserves_small_split_threshold(tmp_path, monkeypatch):
    monkeypatch.setenv("BELLATREX_EXPLAIN_DIR", str(tmp_path))
    X = pd.DataFrame({"a": [0.0, 0.0, 1e-5, 1e-5]})
    forest = RandomForestRegressor(n_estimators=1, bootstrap=False, random_state=0)
    grid = {"n_trees": [1], "n_dims": [None], "n_clusters": [1]}
    explainer = BellatrexExplain(forest, p_grid=grid).fit(X, [0, 0, 1, 1]).explain(X, 0)
    rules, *_ = read_rules(*explainer.create_rules_txt())
    assert float(rules[0][0].split()[-1]) == forest[0].tree_.threshold[0]
    fig, axes = explainer.plot_visuals(show=False)
    try:
        fig.canvas.draw()
        labels = [text.get_text() for text in axes[0, 0].texts]
        (threshold,) = [float(label.split()[-1]) for label in labels if label.startswith("a ")]
        assert threshold == 5e-6
    finally:
        plt.close(fig)


def test_read_rules_record_labels(tmp_path):
    rule_file = tmp_path / "rules.txt"
    rule_file.write_text(
        "lymph_nodes | leaf_area\nRULE WEIGHT: 1.0\nBaseline prediction: 0.5\n"
        "node.   0: lymph_nodes <= 1.5 --> 0.25\n"
        "node.   1: leaf_area > 1.23456 (val=1.23458) --> 0.75\n"
        "node.   2: income <= 8.44169e+06 --> 0.5\nleaf.   3:\n",
        encoding="utf-8",
    )
    rules, preds, *_ = read_rules(rule_file)
    assert [[c.strip() for c in rule] for rule in rules] == [
        ["lymph_nodes <= 1.5", "leaf_area > 1.23456", "income <= 8.44169e+06"]
    ]
    assert preds == [[0.25, 0.75, 0.5]]
    assert parse(rules[0][1]) == "leaf_area > 1.23456"


def test_create_rules_and_plot_with_node_feature_name(tmp_path, monkeypatch):
    monkeypatch.setenv("BELLATREX_EXPLAIN_DIR", str(tmp_path))
    X = pd.DataFrame({"lymph_nodes": np.arange(12, dtype=float)})
    y = np.arange(12, dtype=float)
    forest = RandomForestRegressor(n_estimators=6, max_depth=2, random_state=0).fit(X, y)
    explainer = BellatrexExplain(
        forest, p_grid={"n_trees": [4], "n_dims": [None], "n_clusters": [1]}
    ).fit(X, y)
    explainer.explain(X, 0)

    rule_file, extra_file = explainer.create_rules_txt(out_dir=tmp_path)
    rules, preds, baselines, weights, other_preds = read_rules(rule_file, extra_file)

    assert len(rules) == len(preds) == len(baselines) == len(weights) == 1
    assert all("lymph_nodes" in condition for rule in rules for condition in rule)
    assert len(other_preds) == forest.n_estimators - 1
    assert sum(weights) == pytest.approx(1.0)
    fig, _ = explainer.plot_visuals(show=False)
    try:
        fig.canvas.draw()
    finally:
        plt.close(fig)
