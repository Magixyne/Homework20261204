"""训练六种评论审核方案并发布测试集指标。"""
from dataclasses import dataclass
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .config import (
    FEATURES, FEATURE_ZH, LABELED, MET, MODEL_NAMES, MODELS, PREDICTION_COLUMNS,
    RANDOM_STATE, TEST_SIZE, write_csv, write_json,
)
from .features import attach_features
from .metrics import calibrated_metrics

LGB_PARAMS = dict(
    objective="binary", metric="average_precision", learning_rate=0.03,
    num_leaves=15, max_depth=4, min_data_in_leaf=20,
    feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
    lambda_l2=1.0, verbose=-1, seed=RANDOM_STATE, deterministic=True, num_threads=1,
)


@dataclass
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray


METRICS = "accuracy precision recall f1 roc_auc pr_auc".split()


def load_dataset():
    path = LABELED / "labeled_reviews.csv"
    df = pd.read_csv(path, converters={"review_id": str, "text": str})
    if not set(FEATURES).issubset(df.columns):
        df = attach_features(df)
        write_csv(path, df)
    return df


def folds(labels):
    return StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(labels, labels)


def split_data(df):
    train, test = train_test_split(np.arange(len(df)), test_size=TEST_SIZE,
                                  stratify=df["label"], random_state=RANDOM_STATE)
    return split_at(df, train, test)


def split_at(df, tr, te):
    x, y = df[FEATURES].to_numpy(float), df["label"].to_numpy(int)
    return Split(x[tr], x[te], y[tr], y[te], tr, te)


DISCOUNT_TERMS = "返 红包 微信 客服 惊喜 好评有礼 晒图 五星".split()


def rule_score(df):
    text = df.text.fillna("").astype(str)
    mentions = text.map(lambda review: sum(term in review for term in DISCOUNT_TERMS))
    hard = (df.rebate_flag > 0) | (df.promo_hits >= 2) | (mentions >= 2)
    soft = (0.55 * (df.rating >= 5) + 0.30 * (df.char_len <= 12)
            + 0.10 * (df.repeat_char_ratio > 0.45) + 0.10 * (df.generic_ratio > 0.5)
            + 0.10 * (df.generic_ratio > 0.8) + 0.08 * (df.same_shop_max_sim > 0.75)
            + 0.06 * (df.induce_flag > 0))
    return np.clip((hard * 1.1 + soft * 0.35).to_numpy(), 0, 1)


def normalize(scores, lo=None):
    """Use training extrema on held-out data, including scores outside [0, 1]."""
    reference = scores if lo is None else lo
    minimum = reference.min()
    return (scores - minimum) / (reference.max() - minimum + 1e-12)


def anomaly_scores(model, train, test, labels, score):
    model.fit(train[labels == 0])
    reference = -score(train)
    return normalize(reference), normalize(-score(test), reference)


def train_lgb(X_train, y_train, X_test, y_test, X_val=None, y_val=None):
    def early_stop(x, y, xv, yv):
        train = lgb.Dataset(x, label=y)
        valid = lgb.Dataset(xv, label=yv, reference=train)
        return lgb.train(LGB_PARAMS, train, 600, valid_sets=[valid],
                         callbacks=[lgb.early_stopping(60, verbose=False)])

    if X_val is None:
        rounds = [early_stop(X_train[tr], y_train[tr], X_train[va], y_train[va]).best_iteration
                  for tr, va in folds(y_train)]
        model = lgb.train(LGB_PARAMS, lgb.Dataset(X_train, label=y_train), max(30, int(np.median(rounds))))
    else:
        model = early_stop(X_train, y_train, X_val, y_val)
    return dict(model=model, n_rounds=model.current_iteration(),
                score_train=model.predict(X_train, num_threads=1), score_test=model.predict(X_test, num_threads=1))


def score_models(df, sp, *, scale_forest=False, rules=None):
    train, test, labels = sp.X_train, sp.X_test, sp.y_train
    tr, te = sp.train_idx, sp.test_idx
    clock = [perf_counter()]
    rules = rule_score(df) if rules is None else rules
    baseline = rules[tr], rules[te]
    clock.append(perf_counter())

    scaler = StandardScaler().fit(train)
    scaled = scaler.transform(train), scaler.transform(test)
    svm = OneClassSVM(nu=0.12)
    novel = anomaly_scores(svm, *scaled, labels, svm.decision_function)
    clock.append(perf_counter())

    forest = IsolationForest(n_estimators=300, random_state=RANDOM_STATE)
    inputs = scaled if scale_forest else (train, test)
    anomaly = anomaly_scores(forest, *inputs, labels, forest.score_samples)
    clock.append(perf_counter())
    fit = train_lgb(train, labels, test, sp.y_test)
    clock.append(perf_counter())

    boosting = fit["score_train"], fit["score_test"]
    blend = tuple(0.7 * score + 0.3 * rule for score, rule in zip(boosting, baseline))
    rebate = df.rebate_flag.to_numpy() > 0
    guard = np.maximum(boosting[0], rebate[tr]), np.maximum(boosting[1], rebate[te])
    scores = dict(zip(MODEL_NAMES, (baseline, novel, anomaly, boosting, blend, guard)))
    times = {name: round(float(elapsed), 4) for name, elapsed in zip(MODEL_NAMES, np.diff(clock))}
    return scores, fit["model"], times | {"_lightgbm_rounds": fit["n_rounds"]}


def evaluate_scores(sp, scores):
    return {name: calibrated_metrics(sp.y_train, train, sp.y_test, test)
            for name, (train, test) in scores.items()}


def main(df=None):
    df = load_dataset() if df is None else df
    sp = split_data(df)
    scores, model, times = score_models(df, sp)
    model.save_model(str(MODELS / "lightgbm.txt"))
    tr_scores, te_scores = zip(*scores.values())
    columns = METRICS + "tp fp tn fn threshold".split()
    comp = pd.DataFrame(evaluate_scores(sp, scores)).T[columns].rename_axis("model").reset_index()
    preds = df.iloc[sp.test_idx][["review_id", "text"]].assign(
        label=sp.y_test, **dict(zip(PREDICTION_COLUMNS, te_scores)),
    )
    importance = pd.DataFrame(dict(feature=FEATURES, name_zh=list(FEATURE_ZH.values()),
                                   gain=model.feature_importance("gain"), split=model.feature_importance("split")))
    importance = importance.sort_values("gain", ascending=False)
    for name, frame in dict(model_comparison=comp, test_predictions=preds, feature_importance=importance).items():
        write_csv(MET / f"{name}.csv", frame)
    write_json(MET / "experiment_meta.json", dict(n_rounds=times["_lightgbm_rounds"],
               n_train=len(sp.y_train), n_test=len(sp.y_test), base_rate_test=float(sp.y_test.mean()), feature_list=FEATURES))
    archives = {f"{part}_{i}": values for part, batch in (("test", te_scores), ("train", tr_scores))
                for i, values in enumerate(batch)}
    np.savez(MODELS / "scores.npz", y_test=sp.y_test, y_train=sp.y_train, **archives)
    print(f"[exp] rows={len(df)} train={len(sp.y_train)} test={len(sp.y_test)} "
          f"pos_rate={df['label'].mean():.3f}")
    print(comp.round(4).to_string(index=False))
    print("\nTop features:\n", importance.head(8).round(1).to_string(index=False))
    print("\n[done] metrics ->", MET)
    return sp, scores, times


if __name__ == "__main__":
    main()
