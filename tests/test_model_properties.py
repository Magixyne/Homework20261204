from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st

from src import analysis, prepare
from src.config import FEATURES, MODEL_NAMES
from src.experiment import Split, evaluate_scores, normalize, split_at
from src.metrics import best_threshold, binary_metrics


@st.composite
def binary_ranking(draw):
    pairs = draw(st.lists(st.tuples(st.integers(0, 1), st.integers(-5, 5)), max_size=30))
    pairs += [(0, draw(st.integers(-5, 5))), (1, draw(st.integers(-5, 5)))]
    return np.array(pairs).T


def confusion(labels, scores, threshold):
    cells = {(y, p): 0 for y in (0, 1) for p in (False, True)}
    for y, score in zip(labels, scores, strict=True):
        cells[y, bool(score >= threshold)] += 1
    return cells[1, True], cells[0, True], cells[0, False], cells[1, False]


def exact_f1(tp, fp, tn, fn):
    return Fraction(2 * tp, max(1, 2 * tp + fp + fn))


@given(binary_ranking(), st.integers(-6, 6))
def test_threshold_is_inclusive_and_confusion_conserves_reviews(ranking, threshold):
    labels, scores = ranking
    counts = confusion(labels, scores, threshold)
    metrics = binary_metrics(labels, scores, threshold)
    assert tuple(metrics[k] for k in ('tp', 'fp', 'tn', 'fn')) == counts
    assert sum(counts) == len(labels)
    assert metrics['f1'] == float(exact_f1(*counts))
    assert metrics['accuracy'] == (counts[0] + counts[2]) / len(labels)


@given(binary_ranking())
def test_selected_threshold_maximizes_f1_even_with_tied_scores(ranking):
    labels, scores = ranking
    threshold, selected = best_threshold(labels, scores)
    optimum = max(exact_f1(*confusion(labels, scores, t)) for t in {*scores, scores.max() + 1})
    assert exact_f1(*confusion(labels, scores, threshold)) == optimum
    assert selected == pytest.approx(float(optimum))


@given(binary_ranking(), st.lists(st.integers(-20, 20), min_size=1, max_size=20), st.integers(-5, 5))
def test_normalization_uses_training_extrema_and_preserves_decisions(ranking, held_out, threshold):
    _, training = ranking
    held_out = np.array(held_out)
    normalized_train = normalize(training)
    assert np.all((0 <= normalized_train) & (normalized_train <= 1))
    cut = normalize(np.array([threshold]), training)[0]
    normalized_test = normalize(held_out, training)
    assert np.array_equal(normalized_test >= cut, held_out >= threshold)
    assert np.array_equal(normalized_test, normalize(np.r_[held_out, -100, 100], training)[:-2])


def test_heldout_scores_can_exceed_training_unit_interval():
    low, high = normalize(np.array([-1, 5]), np.array([1, 3]))
    assert low < 0 < 1 < high


@given(binary_ranking(), binary_ranking(), binary_ranking(), st.sampled_from(MODEL_NAMES))
def test_threshold_is_independent_of_heldout_labels_and_scores(training, left, right, name):
    y_train, scores = training
    expected, _ = best_threshold(y_train, scores)
    for y_test, scores_test in (left, right):
        tr, te = np.arange(len(y_train)), np.arange(len(y_test))
        sp = Split(np.empty((len(tr), 0)), np.empty((len(te), 0)), y_train, y_test, tr, te)
        result = evaluate_scores(sp, {name: (scores, scores_test)})[name]
        assert result['threshold'] == expected
        assert tuple(result[k] for k in ('tp', 'fp', 'tn', 'fn')) == confusion(y_test, scores_test, expected)


@given(st.permutations(tuple(range(9))), st.integers(1, 8))
def test_split_uses_positions_with_arbitrary_index_and_feature_order(permutation, n_train):
    x = np.arange(9 * len(FEATURES)).reshape(9, len(FEATURES))
    df = pd.DataFrame(x, columns=FEATURES, index=['duplicate'] * 9)
    df['label'] = np.arange(9) % 2
    perm = np.array(permutation)
    sp = split_at(df[[*reversed(FEATURES), 'label']], perm[:n_train], perm[n_train:])
    assert np.array_equal(sp.X_train, x[sp.train_idx])
    assert np.array_equal(sp.X_test, x[sp.test_idx])
    assert np.array_equal(sp.y_train, sp.train_idx % 2)
    assert np.array_equal(sp.y_test, sp.test_idx % 2)
    assert sorted(np.r_[sp.train_idx, sp.test_idx]) == list(range(9))


def test_recalibration_can_lower_guarded_recall_counterexample():
    y = np.array([0, 1, 1])
    original = np.array([0.1, 0.2, 0.3])
    guarded = np.maximum(original, [0, 1, 0])
    cut, _ = best_threshold(y, original)
    guarded_cut, _ = best_threshold(y, guarded)
    assert np.all(guarded >= original)
    assert cut <= 0.25 < guarded_cut


def test_floating_point_and_fold_local_scales_have_distinct_limits():
    collapsed = normalize(np.array([0.0, 1.0]), np.array([-1e16, 1e16]))
    assert collapsed[0] == collapsed[1]
    first = normalize(np.array([0.4]), np.array([0.0, 0.5]))[0]
    second = normalize(np.array([0.5]), np.array([0.0, 1.0]))[0]
    assert first > second


@given(st.integers(1, 8))
def test_ablation_recomputes_cohorts_from_before_default_cut(low):
    size = 128
    full = pd.DataFrame(np.zeros((size, len(FEATURES))), columns=FEATURES)
    full['label'] = np.arange(size) % 2
    full['confidence'] = np.where(np.arange(size) < low, 0.55, 0.97)
    full['label_parallel'] = None

    def score(_train, labels, _test, test_labels):
        return {'score_train': labels.astype(float), 'score_test': test_labels.astype(float)}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prepare, 'load_labeled_inputs', lambda: (full, size, size))
        patch.setattr(analysis, 'attach_features', lambda frame: frame)
        patch.setattr(analysis, 'train_lgb', score)
        cohorts = analysis.confidence_ablation()
    assert [row['n_rows'] for row in cohorts] == [size, *([size - low] * 6)]
