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
    ["lymph_nodes", "node_count", "leaf_area", "node", "leaf", "node: count", "leaf: area"],
)
@pytest.mark.parametrize("multi_output", [False, True])
@pytest.mark.parametrize("sample_index", [0, 3])
def test_read_rules_feature_names_round_trip(tmp_path, feature_name, multi_output, sample_index):
    X = pd.DataFrame({feature_name: [0.0, 1.0, 2.0, 3.0]})
    y = np.array([0.0, 0.0, 1.0, 1.0])
    if multi_output:
        y = np.column_stack([y, 2 * y])
    forest = RandomForestRegressor(
        n_estimators=2, max_depth=1, bootstrap=False, random_state=0
    ).fit(X, y)
    sample = X.iloc[[sample_index]]
    rule_file = tmp_path / "rules.txt"
    extra_file = tmp_path / "rules_extra.txt"
    with rule_file.open("w", encoding="utf-8") as stream:
        for tree, weight in zip(forest.estimators_, [0.75, 0.25]):
            rule_to_file(tree, sample, weight, max_features_print=10, f=stream)
    with extra_file.open("w", encoding="utf-8") as stream:
        for tree in forest.estimators_:
            rule_to_file(tree, sample, 0, max_features_print=10, f=stream)

    rules, preds, baselines, weights, other_preds = read_rules(rule_file, extra_file)

    operator = "<=" if sample_index == 0 else ">"
    expected_prediction = np.atleast_1d(y[sample_index]).tolist()
    expected_baseline = np.atleast_1d(np.mean(y, axis=0)).tolist()
    assert len(rules) == 2
    for rule in rules:
        assert len(rule) == 1
        parsed_name, parsed_operator, threshold = rule[0].rsplit(maxsplit=2)
        assert parsed_name == feature_name
        assert parsed_operator == operator
        assert float(threshold) == 1.5
    assert preds == [expected_prediction] * 2
    assert baselines == [expected_baseline] * 2
    assert weights == [0.75, 0.25]
    assert other_preds == [expected_prediction] * 2


@pytest.mark.parametrize("node_label", ["node:", "node 0:", "node.   0:"])
@pytest.mark.parametrize("leaf_label", ["leaf", "leaf 1:", "leaf.   1:"])
def test_read_rules_record_labels(tmp_path, node_label, leaf_label):
    rule_file = tmp_path / "rules.txt"
    rule_file.write_text(
        "lymph_nodes | leaf_area\n"
        "RULE WEIGHT: 1.0\n"
        "Baseline prediction: 0.5\n"
        f"{node_label} lymph_nodes <= 1.5 --> 0.25\n"
        f"{node_label} leaf_area > 2.5 --> 0.75\n"
        f"{leaf_label}\n",
        encoding="utf-8",
    )

    rules, preds, baselines, weights, other_preds = read_rules(rule_file)

    assert [[condition.strip() for condition in rule] for rule in rules] == [
        ["lymph_nodes <= 1.5", "leaf_area > 2.5"]
    ]
    assert preds == [[0.25, 0.75]]
    assert baselines == [[0.5]]
    assert weights == [1.0]
    assert other_preds is None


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
