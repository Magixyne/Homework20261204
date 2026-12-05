import json
import math
import re
from collections import Counter
from fractions import Fraction

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from matplotlib.axes import Axes
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src import hand_calc, visualize
from src.config import FEATURES, FEATURE_ZH, FIG, MET, MODEL_NAMES, MODELS, RANDOM_STATE, REPORT


def test_rule_curves_use_csv_alias_and_display_name(monkeypatch):
    labels = [0, 1, 0, 1]
    pred = pd.DataFrame({"label": labels, "rule": [0.1, 0.9, 0.2, 0.8]})
    for name in MODEL_NAMES[1:]:
        pred[name] = [0.9, 0.1, 0.8, 0.2]
    figures = {}
    monkeypatch.setattr(visualize, "_save", lambda fig, name, *args, **kwargs: figures.update({name: fig}))
    visualize.fig_pr_roc(pred)
    fig = figures["02_pr_roc.png"]
    try:
        for ax in fig.axes:
            assert [line.get_label() for line in ax.lines[:6]] == list(MODEL_NAMES)
        roc, pr = (ax.lines[0] for ax in fig.axes)
        assert (0, 1) in list(zip(roc.get_xdata(), roc.get_ydata()))
        assert (1, 1) in list(zip(pr.get_xdata(), pr.get_ydata()))
    finally:
        visualize.plt.close(fig)


@given(labels=st.lists(st.integers(0, 1), min_size=4, max_size=4), order=st.permutations(range(4)))
def test_confusion_uses_saved_inclusive_thresholds_on_csv_scores(labels, order):
    columns = ("rule", "Isolation Forest", "LightGBM")
    names = ("规则基线", *columns[1:])
    thresholds = [0.25, 0.375, 0.75]
    prediction = pd.DataFrame({"label": labels})
    comparison = pd.DataFrame({"threshold": thresholds}, index=names)
    for col, threshold in zip(columns, thresholds):
        scores = threshold + np.array([-0.125, -0.0625, 0, 0.125])
        prediction[col] = scores[list(order)]
    matrices = list(visualize._confusion_matrices(prediction, comparison))
    assert [name for name, _, _ in matrices] == list(names)
    for col, threshold, (_, used_threshold, matrix) in zip(columns, thresholds, matrices):
        assert used_threshold == threshold
        counts = Counter((y, int(s >= threshold)) for y, s in zip(labels, prediction[col]))
        assert matrix.tolist() == [[counts[i, j] for j in (0, 1)] for i in (0, 1)]


def test_confusion_requires_training_thresholds():
    prediction = pd.DataFrame({"label": [0, 1], "rule": [0.2, 0.4]})
    comparison = pd.DataFrame(index=["规则基线"])
    with pytest.raises(KeyError, match="threshold"):
        next(visualize._confusion_matrices(prediction, comparison))


def test_confusion_csv_round_trip_distinguishes_adjacent_floats(monkeypatch, tmp_path):
    threshold = math.nextafter(0.3, 1)
    names = ["规则基线", "Isolation Forest", "LightGBM"]
    columns = ["rule", *names[1:]]
    scores = [0.3, threshold, math.nextafter(threshold, 1)]
    pred = pd.DataFrame({"label": [0, 1, 1], **dict.fromkeys(columns, scores)})
    comp = pd.DataFrame({"model": names, "threshold": threshold})
    pred.to_csv(tmp_path / "test_predictions.csv", index=False)
    comp.to_csv(tmp_path / "model_comparison.csv", index=False)
    monkeypatch.setattr(visualize, "MET", tmp_path)
    figures = {}
    monkeypatch.setattr(visualize, "_save", lambda fig, name, *args, **kwargs: figures.update({name: fig}))
    visualize.fig_confusion()
    fig = figures["07_confusion_matrix.png"]
    try:
        for ax in fig.axes:
            np.testing.assert_array_equal(ax.images[0].get_array(), [[1, 0], [0, 2]])
    finally:
        visualize.plt.close(fig)


@given(x=st.lists(st.integers(-10, 100), min_size=1, max_size=6),
       y=st.lists(st.integers(-2, 10), min_size=1, max_size=7),
       offsets=st.lists(st.integers(-100, 100), min_size=2, max_size=8))
def test_decision_projection_preserves_full_feature_order_and_training_means(x, y, offsets):
    assert len(FEATURES) == 22
    assert FEATURES.index("char_len") == 0
    assert FEATURES.index("same_shop_max_sim") == 15
    samples = [[100 * j + d for j in range(22)] for d in offsets]
    means = [100 * j + float(Fraction(sum(offsets), len(offsets))) for j in range(22)]
    xx, yy = np.meshgrid(x, y)
    actual = visualize._project_features(xx, yy, np.array(samples))
    expected = [[a, *means[1:15], b, *means[16:]] for b in y for a in x]
    assert actual.shape == (len(x) * len(y), 22)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("axes", [(), (0,), (15,), (0, 15)])
def test_projected_booster_scores_match_dense_grid_with_either_axis_unused(axes):
    xx, yy = np.meshgrid(range(10), range(5))
    grid = visualize._project_features(xx, yy, np.zeros((3, 22)))
    training = grid.copy()
    for column in {0, 15}.difference(axes):
        training[:, column] = 0
    labels = (xx.ravel() >= 5) | (yy.ravel() >= 2)
    params = {"objective": "binary", "num_leaves": 8, "min_data_in_leaf": 1,
              "min_data_in_bin": 1, "num_threads": 1, "verbose": -1}
    booster = lgb.train(params, lgb.Dataset(training, label=labels.astype(int)), num_boost_round=3)
    assert tuple(np.flatnonzero(booster.feature_importance(importance_type="split"))) == axes
    np.testing.assert_array_equal(
        visualize._projected_probability(booster, grid, xx.shape),
        booster.predict(grid, num_threads=1).reshape(xx.shape),
    )


@pytest.fixture(scope="module")
def archived_booster():
    return lgb.Booster(model_file=str(MODELS / "lightgbm.txt"))


@given(st.integers(0, 65_535), st.integers(1, 12))
@settings(max_examples=18)
def test_native_tree_shap_adds_to_raw_log_odds(archived_booster, seed, count):
    model = archived_booster
    values = np.random.default_rng(seed).uniform(0, 8, size=(count, len(FEATURES)))
    values[:, 0] *= 15
    values[:, 15] /= 8
    contrib, bias = visualize._native_shap(model, values)
    assert contrib.shape == values.shape
    assert bias.shape == (count,)
    np.testing.assert_allclose(bias, bias[0], rtol=0, atol=1e-12)
    raw = model.predict(values, raw_score=True, num_threads=1)
    np.testing.assert_allclose(contrib.sum(axis=1) + bias, raw, atol=1e-10, rtol=0)
    np.testing.assert_allclose(hand_calc.sigmoid(raw), model.predict(values, num_threads=1), atol=1e-12)


@given(st.lists(st.integers(-100, 100), min_size=1, max_size=50))
def test_shap_feature_colors_order_low_to_high_even_for_constant_rows(values):
    ordered = np.array(sorted(values))
    colors = visualize._feature_colors(ordered)
    assert np.all(np.diff(colors) >= 0)
    if max(values) == min(values):
        np.testing.assert_array_equal(colors, np.full(len(values), 0.5))
    else:
        assert colors[0] == 0 and colors[-1] == 1


@given(st.lists(st.tuples(st.integers(-6, 6), st.integers(-6, 6), st.integers(0, 1)),
                min_size=2, max_size=12), st.booleans())
def test_split_candidate_gain_and_leaf_weights_against_fraction_reference(rows, scalar):
    p = Fraction(3, 8)
    gradients = [p - y for _, _, y in rows]
    hessian = p * (1 - p)
    hessians = [hessian if scalar else hessian / (j + 1) for j in range(len(rows))]
    G, H = sum(gradients), sum(hessians)
    candidates = hand_calc.split_candidates(
        np.array(rows)[:, :2], np.array(gradients, dtype=float),
        float(hessian) if scalar else np.array(hessians, dtype=float),
    )
    assert [c["gain"] for c in candidates] == sorted((c["gain"] for c in candidates), reverse=True)
    found = {(c["feature"], c["threshold"]): c for c in candidates}
    for feature in range(2):
        unique = sorted({row[feature] for row in rows})
        for a, b in zip(unique, unique[1:]):
            threshold = Fraction(a + b, 2)
            left = [row[feature] <= threshold for row in rows]
            gl = sum(g for g, flag in zip(gradients, left) if flag)
            hl = sum(h for h, flag in zip(hessians, left) if flag)
            gr, hr = G - gl, H - hl
            c = found.pop((f"x{feature + 1}", float(threshold)))
            assert c["left"].tolist() == left
            assert c["n_left"] == sum(left) and c["n_right"] == len(rows) - sum(left)
            gain = (gl**2 / (hl + 1) + gr**2 / (hr + 1) - G**2 / (H + 1)) / 2
            for key, expected in zip(("G_left", "H_left", "G_right", "H_right", "gain", "w_left", "w_right"),
                                     (gl, hl, gr, hr, gain, -gl / (hl + 1), -gr / (hr + 1))):
                assert c[key] == pytest.approx(float(expected), abs=1e-12, rel=0)
    assert not found


def test_native_leaves_store_base_score_once_and_reconstruct_each_round(monkeypatch, tmp_path):
    monkeypatch.setattr(hand_calc, "MET", tmp_path)
    hand_calc.main()
    result = json.loads((tmp_path / "hand_calc.json").read_text(encoding="utf-8"))
    baseline = json.loads((MET / "hand_calc.json").read_text(encoding="utf-8"))
    assert result.keys() == baseline.keys()
    assert result["rounds"] == baseline["rounds"]
    assert result["isolation_forest"] == baseline["isolation_forest"]
    for report in (result, baseline):
        for node in report["lightgbm_tree_dump"]:
            if node["node_depth"] == 2:
                assert node["split_feature"] is node["threshold"] is node["split_gain"] is None
    assert result["base_rate"] == float(Fraction(1, 3))
    assert result["rounds"][0]["chosen"]["gain_lightgbm"] == round(float(Fraction(480, 221)), 6)
    base = math.log(0.5)
    cumulative = np.zeros(6)
    for i, trace in enumerate(result["rounds"]):
        root, left, right = [r for r in result["lightgbm_tree_dump"] if r["tree_index"] == i]
        assert root["node_depth"] == 1 and left["node_depth"] == right["node_depth"] == 2
        assert root["split_feature"] == "Column_1"
        assert root["threshold"] == pytest.approx(trace["chosen"]["threshold"])
        assert root["split_gain"] == pytest.approx(trace["chosen"]["gain_lightgbm"], abs=5e-6, rel=0)
        goes_left = np.array([row["x2"] <= root["threshold"] for row in result["data"]])
        assert (left["count"], right["count"]) == (goes_left.sum(), (~goes_left).sum())
        cumulative += np.where(goes_left, left["value"], right["value"])
        np.testing.assert_allclose(cumulative, trace["F_after"], rtol=0, atol=5.1e-7)
        for name, leaf, exact_initial_weight in (("w_left", left, Fraction(-12, 17)),
                                                 ("w_right", right, Fraction(12, 13))):
            if i == 0:
                assert leaf["value"] == pytest.approx(base + float(exact_initial_weight) / 2, abs=1e-7, rel=0)
            else:
                assert leaf["value"] == pytest.approx(trace["chosen"][name] / 2, abs=3e-7, rel=0)
    np.testing.assert_allclose(cumulative, result["lightgbm_raw"], rtol=0, atol=5.1e-7)
    assert result["max_abs_diff_raw"] < 1e-7


def _reference_isolation_path(x, y):
    return (
        (0,) if y <= 3.5 else (1, int(x > 4.5)),
        (0, int(y > 1.5)) if x <= 3.5 else (1, int(y > 4.5)),
        (0, int(x > 2.5)) if x <= 4.5 else (1, int(x > 5.5)),
    )


def _exact_leaf_cost(n):
    return 2 * sum((Fraction(1, j) for j in range(1, n)), Fraction()) - Fraction(2 * (n - 1), n)


@given(st.lists(st.tuples(st.integers(0, 16), st.integers(0, 16)), min_size=2, max_size=12))
def test_isolation_tree_nesting_routes_every_point_to_exactly_one_leaf_per_tree(coords):
    data = [(str(i), Fraction(x, 2), Fraction(y, 2), 0) for i, (x, y) in enumerate(coords)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hand_calc, "DATA", data)
        forest = hand_calc.isolation_forest_by_hand()
    paths = list(zip(*(_reference_isolation_path(x, y) for _, x, y, _ in data)))
    assert forest["psi"] == len(data)
    normalizer = _exact_leaf_cost(len(data))
    assert forest["c_psi"] == round(float(normalizer), 6)
    assert set(forest["points"]) == {row[0] for row in data}
    for i, name in enumerate(forest["points"]):
        lengths = [len(tree[i]) + _exact_leaf_cost(tree.count(tree[i])) for tree in paths]
        mean = sum(lengths) / 3
        assert forest["points"][name] == {
            "path_lengths": [round(float(v), 4) for v in lengths],
            "mean_path": round(float(mean), 4),
            "anomaly_score": round(2 ** (-float(mean / normalizer)), 4),
        }


@given(st.lists(st.integers(0, 1), min_size=1, max_size=60))
def test_ops_budget_precision_and_random_expectation_share_actual_review_count(labels):
    size = len(labels)
    seats = max(1, size // 5)
    tiers = np.arange(size) % max(1, size // 3)
    scores = [np.roll(tiers, i) for i in range(len(MODEL_NAMES))]
    oof = {"y": np.array(labels), **dict(zip(MODEL_NAMES, scores))}
    actual_seats, caught, expected_random = visualize._review_budget(oof)
    assert actual_seats == seats
    expected = [sum(labels[j] for j in sorted(range(size), key=values.__getitem__, reverse=True)[:seats])
                for values in scores]
    assert caught == expected
    assert expected_random == pytest.approx(float(Fraction(seats * sum(labels), size)))


def test_ops_figure_uses_the_same_budget_as_archived_cv_lift(monkeypatch):
    lift = json.loads((MET / "cv_lift.json").read_text(encoding="utf-8"))
    figures = {}
    monkeypatch.setattr(visualize, "_save", lambda fig, name, *args, **kwargs: figures.update({name: fig}))
    visualize.fig_lift()
    fig = figures["08_ops_tradeoff.png"]
    try:
        ax = fig.axes[0]
        with np.load(MODELS / "cv_oof.npz") as oof:
            n = len(oof["y"])
        budget = n // 5
        assert f"{budget} 条" in ax.get_title()
        report = (REPORT / "research_report.md").read_text(encoding="utf-8")
        assert f"20% 复核预算（{budget} 条）" in report
        for name, bar, text in zip(MODEL_NAMES, ax.patches, ax.texts):
            entry = next(row for row in lift["models"][name] if row["top_fraction"] == 0.2)
            caught = bar.get_height()
            assert caught == pytest.approx(budget * entry["precision_at_k"])
            assert text.get_text() == f"{caught}\n精确率 {caught / budget:.0%}"
        assert ax.lines[0].get_ydata()[0] == pytest.approx(lift["base_rate"] * budget)
    finally:
        visualize.plt.close(fig)


def test_report_assets_match_all_chart_outputs_and_plot_units(monkeypatch):
    report = REPORT / "research_report.md"
    assets = re.findall(r"!\[[^\]]+\]\((\.\./outputs/figures/[^)]+\.png)\)", report.read_text(encoding="utf-8"))
    figures, surfaces = {}, []
    monkeypatch.setattr(visualize, "_save", lambda fig, name, *args, **kwargs: figures.update({name: fig}))
    contourf = Axes.contourf

    def record_surface(ax, xx, yy, scores, *args, **kwargs):
        surfaces.append((xx, yy, scores))
        return contourf(ax, xx, yy, scores, *args, **kwargs)

    monkeypatch.setattr(Axes, "contourf", record_surface)
    data = visualize._model_data()
    monkeypatch.setattr(visualize, "_model_data", lambda reviews=None: data)
    try:
        visualize.main()
        assert len(assets) == len(figures) == 10
        for asset in assets:
            path = (report.parent / asset).resolve()
            assert path.parent == FIG
            assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert {asset.rsplit("/", 1)[-1] for asset in assets} == figures.keys()
        summary, cbar = figures["04_shap_summary.png"].axes
        assert "对数几率" in summary.get_xlabel()
        assert [tick.get_text() for tick in cbar.get_yticklabels()] == ["低", "高"]
        dependence = figures["05_shap_dependence.png"].axes
        assert [ax.get_xlabel() for ax in dependence] == [FEATURE_ZH[key] for key in ("char_len", "promo_hits")]
        assert all("对数几率" in ax.get_ylabel() for ax in dependence)
        df, split, booster = data
        xx, yy, probability = surfaces[0]
        xx_iso, yy_iso, anomaly = surfaces[1]
        assert xx.shape == yy.shape == probability.shape == anomaly.shape == (220, 220)
        np.testing.assert_array_equal(xx, xx_iso)
        np.testing.assert_array_equal(yy, yy_iso)
        assert xx[0, 0] == df["char_len"].min() - 8
        assert xx[-1, -1] == df["char_len"].max() + 8
        assert yy[0, 0] == df["same_shop_max_sim"].min() - 0.06
        assert yy[-1, -1] == df["same_shop_max_sim"].max() + 0.06
        rows, columns = [0, 67, 113, 129, 219], [0, 117, 93, 198, 219]
        reference = pd.DataFrame({"char_len": xx[rows, columns], "same_shop_max_sim": yy[rows, columns]})
        for feature, mean in df.iloc[split.train_idx][FEATURES].mean().items():
            if feature not in reference:
                reference[feature] = mean
        X = reference[FEATURES].to_numpy(float)
        np.testing.assert_allclose(probability[rows, columns], booster.predict(X, num_threads=1), atol=1e-12)
        scaler = StandardScaler().fit(split.X_train)
        normal = scaler.transform(split.X_train[split.y_train == 0])
        model = IsolationForest(n_estimators=300, max_samples=min(256, len(normal)), contamination=0.3,
                                random_state=RANDOM_STATE).fit(normal)
        np.testing.assert_allclose(anomaly[rows, columns], -model.score_samples(scaler.transform(X)), atol=1e-12)
    finally:
        for fig in figures.values():
            visualize.plt.close(fig)
