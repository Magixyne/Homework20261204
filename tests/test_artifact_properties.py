import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, MET, MODEL_NAMES, MODELS, PREDICTION_COLUMNS, PROCESSED, RAW


pytestmark = pytest.mark.skipif(not (MET / 'model_comparison.csv').exists(), reason='No completed run')


def test_exported_thresholds_predictions_and_confusion_counts_agree():
    models = pd.read_csv(MET / 'model_comparison.csv', float_precision='round_trip').set_index('model')
    pred = pd.read_csv(MET / 'test_predictions.csv', float_precision='round_trip')
    assert tuple(models.index) == MODEL_NAMES
    assert tuple(pred.columns[3:]) == PREDICTION_COLUMNS
    with np.load(MODELS / 'scores.npz') as scores:
        assert np.array_equal(pred.label, scores['y_test'])
        for i, (name, column) in enumerate(zip(MODEL_NAMES, PREDICTION_COLUMNS, strict=True)):
            row = models.loc[name]
            yhat = pred[column] >= row.threshold
            assert np.array_equal(pred[column], scores[f'test_{i}'])
            groups = pd.crosstab(pred.label, yhat).reindex(index=[0, 1], columns=[False, True], fill_value=0)
            assert tuple(row[['tn', 'fp', 'fn', 'tp']]) == tuple(groups.to_numpy().ravel())
            assert pytest.approx(row.f1) == 2 * row.tp / (2 * row.tp + row.fp + row.fn)


def test_confidence_ablation_includes_rows_below_default_cut():
    raw = pd.read_csv(RAW, usecols=['review_id'], dtype=str)
    api = pd.read_csv(RAW.parent / 'labeled/api_labels.csv', dtype={'review_id': str})
    sample = raw.merge(api, validate='one_to_one')
    metrics = json.loads((MET / 'extra_analysis.json').read_text(encoding='utf-8'))
    rows = metrics['confidence_ablation']
    previous = len(sample)
    for row in rows:
        n_rows = int((sample.confidence >= row['confidence_threshold']).sum())
        assert row['n_rows'] == n_rows <= previous
        previous = n_rows
    assert rows[0]['confidence_threshold'] == 0
    assert rows[0]['n_rows'] == len(sample)
    assert metrics['timing_seconds']['_lightgbm_rounds'] == json.loads(
        (MET / 'experiment_meta.json').read_text(encoding='utf-8')
    )['n_rounds']


def test_oof_lift_uses_aligned_prefixes_and_one_label_per_row():
    frame = pd.read_csv(PROCESSED / 'modeling_dataset.csv')
    assert frame.review_id.is_unique
    assert list(frame.columns[-len(FEATURES):]) == FEATURES
    lift = json.loads((MET / 'cv_lift.json').read_text(encoding='utf-8'))
    with np.load(MODELS / 'cv_oof.npz') as data:
        y = data['y']
        assert np.array_equal(y, frame.label)
        assert lift['base_rate'] == y.mean()
        for name in MODEL_NAMES:
            scores = data[name]
            assert len(scores) == len(y) and np.isfinite(scores).all()
            order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            previous = 0
            for row in lift['models'][name]:
                k = max(1, int(len(y) * row['top_fraction']))
                hits = y[order[:k]].sum()
                assert previous <= hits <= k
                assert row['precision_at_k'] == hits / k
                assert row['recall_at_k'] == hits / y.sum()
                assert row['lift'] == pytest.approx((hits / k) / lift['base_rate'])
                previous = hits
            assert previous == y.sum()


def test_calibration_rows_reference_unique_modeling_reviews():
    dataset = pd.read_csv(PROCESSED / 'modeling_dataset.csv', dtype={'review_id': str}).set_index('review_id')
    template = pd.read_csv(PROCESSED / 'calibration_template.csv', dtype={'review_id': str}).set_index('review_id')
    assert template.index.is_unique
    assert template.case_no.tolist() == list(range(1, len(template) + 1))
    for col in ('label', 'confidence', 'text', 'rating'):
        pd.testing.assert_series_equal(template[col], dataset.loc[template.index, col], check_dtype=False)
    assert len(template) == min(len(dataset), 100)


def test_every_report_chart_is_a_pipeline_artifact():
    from scripts.run_all import ARTIFACTS

    report = Path(__file__).resolve().parents[1] / 'report/research_report.md'
    import re
    charts = set(re.findall(r'!\[[^\]]+\]\(\.\./(outputs/figures/[^)]+)\)', report.read_text(encoding='utf-8')))
    assert charts == {p for p in ARTIFACTS if p.endswith('.png')}
    for chart in charts:
        with (report.parent.parent / chart).open('rb') as file:
            assert file.read(8) == b'\x89PNG\r\n\x1a\n'
