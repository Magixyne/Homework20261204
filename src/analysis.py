"""阈值、误判样本与置信度消融。"""
import json

from .config import FEATURES, MET, write_json
from .experiment import load_dataset, score_models, split_data, train_lgb
from .features import attach_features
from .metrics import best_threshold, binary_metrics, calibrated_metrics


def threshold_sweep(y, scores):
    return [binary_metrics(y, scores, threshold) | {"threshold": threshold}
            for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]


def error_cases(df, sp, scores, n=12):
    train, test = scores["LightGBM"]
    cut, _ = best_threshold(sp.y_train, train)
    errors = df.iloc[sp.test_idx].assign(score=test, pred=(test >= cut).astype(int))
    errors = errors.loc[errors.pred != errors.label]
    errors = errors.assign(gap=(errors.score - cut).abs()).sort_values("gap", ascending=False).head(n)
    return [dict(review_id=row.review_id, text=row.text, true_label=int(row.label), pred_label=int(row.pred),
                 score=round(float(row.score), 4), char_len=int(row.char_len), promo_hits=int(row.promo_hits),
                 specificity=round(float(row.specificity), 3), rating=int(row.rating), deepseek_reason=str(row.reason))
            for row in errors.itertuples()]


def confidence_ablation():
    from .prepare import load_labeled_inputs

    full, _, _ = load_labeled_inputs()
    full = attach_features(full.drop(columns="label_parallel"))
    rows = []
    for cut in (0.0, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        cohort = full.loc[full.confidence >= cut]
        if len(cohort) >= 120 and cohort.label.nunique() >= 2:
            split = split_data(cohort)
            fit = train_lgb(split.X_train, split.y_train, split.X_test, split.y_test)
            metrics = calibrated_metrics(split.y_train, fit["score_train"], split.y_test, fit["score_test"])
            metrics.pop("threshold")
            rows.append(metrics | dict(confidence_threshold=cut, n_rows=len(cohort)))
    return rows


def feature_correlation(df):
    corr = df[FEATURES + ["label"]].corr(numeric_only=True)["label"].drop("label")
    return [dict(feature=key, corr_with_label=round(float(value), 4))
            for key, value in corr.sort_values(key=lambda values: values.abs(), ascending=False).items()]


def main(df=None, evaluation=None):
    df = load_dataset() if df is None else df
    if evaluation is None:
        sp = split_data(df)
        scores, _, times = score_models(df, sp)
    else:
        sp, scores, times = evaluation
    result = dict(timing_seconds=times, threshold_sweep=threshold_sweep(sp.y_test, scores["LightGBM+规则融合"][1]),
                  error_cases=error_cases(df, sp, scores), confidence_ablation=confidence_ablation(),
                  feature_correlation=feature_correlation(df))
    write_json(MET / "extra_analysis.json", result)
    print(json.dumps({"timing_seconds": times}, ensure_ascii=False, indent=2))
    for row in result["threshold_sweep"]:
        print(f"thr={row['threshold']:.1f} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}")
    for row in result["confidence_ablation"]:
        print(f"conf>={row['confidence_threshold']:.2f} n={row['n_rows']} F1={row['f1']:.3f}")
    print("errors:", len(result["error_cases"]))


if __name__ == "__main__":
    main()
