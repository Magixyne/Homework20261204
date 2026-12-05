"""中文可视化：性能对比、PR/ROC、决策边界、SHAP、特征分布、混淆矩阵、提升曲线。"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_config
from matplotlib import font_manager
from sklearn.ensemble import IsolationForest
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from sklearn.preprocessing import StandardScaler

from .config import (
    CONF_THRESHOLD, FEATURES, FEATURE_ZH, FIG, LABELED, MET, MODEL_NAMES,
    MODELS, PREDICTION_COLUMNS, RANDOM_STATE,
)
from .metrics import confusion_counts, ranked_label_hits

plt.switch_backend("Agg")
plt.style.use("seaborn-v0_8-whitegrid")
fonts = {font.name for font in font_manager.fontManager.ttflist}
cjk = ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC", "Source Han Sans SC")
plt.rcParams.update({
    "font.family": [*(name for name in cjk if name in fonts), "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.constrained_layout.use": True, "savefig.dpi": 150,
    "grid.alpha": 0.28,
})
MODEL_COLORS = ("#8b8f98", "#c084fc", "#f59e0b", "#2563eb", "#059669", "#7c3aed")
MODEL_SHORT = ("规则", "OC-SVM", "iForest", "LightGBM", "融合", "兜底")
CLASS_NAMES = ("真实", "营销")
CLASS_COLORS = ("#0f766e", "#b91c1c")
PROJECTION = ("char_len", "same_shop_max_sim")
X_AXIS, Y_AXIS = map(FEATURES.index, PROJECTION)
LOG_ODDS = "SHAP 值（对营销对数几率的贡献）"
REFERENCE = dict(color="#9ca3af", linewidth=1, linestyle="--")


def _metrics(file, index=None):
    return pd.read_csv(MET / file, index_col=index, float_precision="round_trip")


def _reviews(reviews=None):
    return pd.read_csv(LABELED / "labeled_reviews.csv") if reviews is None else reviews


def _model_data(reviews=None):
    from .experiment import split_data
    df = _reviews(reviews).query("confidence >= @CONF_THRESHOLD").reset_index(drop=True)
    return df, split_data(df), lgb.Booster(model_file=str(MODELS / "lightgbm.txt"))


def _save(fig, name, title=None):
    if title:
        fig.suptitle(title, fontsize=13)
    fig.savefig(FIG / name, bbox_inches="tight", pil_kwargs={"compress_level": 1})
    plt.close(fig)
    print("[fig]", name)


def _model_comparison(test, cv):
    cv = cv.loc[list(MODEL_NAMES)]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    for ax, metric in zip(axes, ("f1", "roc_auc", "pr_auc")):
        bars = ax.bar(MODEL_SHORT, cv[f"{metric}_mean"], yerr=cv[f"{metric}_std"], capsize=3, color=MODEL_COLORS)
        ax.set(ylim=(0.6, 1.02), title=f"{metric.upper().replace('_', '-')}（5 折均值±标准差）")
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
        ax.axhline(test[metric].mean(), label="测试集六种方法的均值", **REFERENCE)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center")
    _save(fig, "01_model_comparison.png", "六种方法在同一测试集与 5 折交叉验证上的表现")


def fig_pr_roc(pred=None) -> None:
    pred = _metrics("test_predictions.csv") if pred is None else pred
    y = pred["label"].to_numpy()
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for name, column, color in zip(MODEL_NAMES, PREDICTION_COLUMNS, MODEL_COLORS):
        fpr, tpr, _ = roc_curve(y, pred[column])
        precision, recall, _ = precision_recall_curve(y, pred[column])
        roc.plot(fpr, tpr, lw=2, color=color, label=name)
        pr.plot(recall, precision, lw=2, color=color, label=name)
    roc.plot([0, 1], [0, 1], **REFERENCE)
    roc.set(xlabel="假阳性率 FPR", ylabel="真阳性率 TPR", title=f"ROC 曲线（测试集 n={len(y)}）")
    pr.axhline(y.mean(), label=f"基准率 {y.mean():.2f}", **REFERENCE)
    pr.set(xlabel="召回率 Recall", ylabel="精确率 Precision", title="PR 曲线（类别不平衡下更敏感）")
    roc.legend()
    pr.legend(loc="lower left")
    _save(fig, "02_pr_roc.png")


def _project_features(xx, yy, training):
    grid = np.tile(np.nanmean(training, axis=0), (xx.size, 1))
    grid[:, X_AXIS], grid[:, Y_AXIS] = xx.ravel(), yy.ravel()
    return grid


def _projected_probability(booster, grid, shape):
    # 未参与分裂的轴只需要一个取值。
    used = booster.feature_importance(importance_type="split")
    rows, cols = (length if used[axis] else 1 for length, axis in zip(shape, (Y_AXIS, X_AXIS)))
    cells = grid.reshape(*shape, len(FEATURES))[:rows, :cols].reshape(-1, len(FEATURES))
    values = booster.predict(cells, num_threads=4 if len(cells) > 1000 else 1)
    return np.broadcast_to(values.reshape(rows, cols), shape)


def _class_points(ax, x, y, labels, colors=CLASS_COLORS):
    for label, (name, color, marker) in enumerate(zip(CLASS_NAMES, colors, ("o", "X"))):
        mask = labels == label
        ax.scatter(x[mask], y[mask], color=color, marker=marker, label=f"{name}评论",
                   s=26, edgecolors="white", linewidths=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white")


def _native_shap(booster, features):
    values = booster.predict(features, pred_contrib=True, num_threads=1)
    return values[:, :-1], values[:, -1]


def _swarm_offsets(values):
    bins = np.searchsorted(np.linspace(values.min(), values.max(), 61)[1:-1], values)
    ranks = pd.Series(bins).groupby(bins, sort=False).cumcount().to_numpy()
    offsets = ranks - (np.bincount(bins)[bins] - 1) / 2
    return offsets * (0.38 / max(1, np.abs(offsets).max()))


def _feature_colors(values):
    low, high = np.percentile(values, [5, 95])
    if low == high:
        low, high = values.min(), values.max()
    return np.clip((values - low) / (high - low), 0, 1) if high > low else np.full(len(values), 0.5)


def _model_figures(df, sp, booster):
    x, y = (df[feature] for feature in PROJECTION)
    xx, yy = np.meshgrid(np.linspace(x.min() - 8, x.max() + 8, 220),
                         np.linspace(y.min() - 0.06, y.max() + 0.06, 220))
    grid = _project_features(xx, yy, sp.X_train)
    probability = _projected_probability(booster, grid, xx.shape)
    scaler = StandardScaler().fit(sp.X_train)
    iso = IsolationForest(n_estimators=300, random_state=RANDOM_STATE, n_jobs=4).fit(
        scaler.transform(sp.X_train[sp.y_train == 0]))
    with parallel_config(backend="threading", n_jobs=4):
        anomaly = -iso.score_samples(scaler.transform(grid, copy=False)).reshape(xx.shape)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    surfaces = (
        (probability, "LightGBM 营销概率（其余特征固定为训练均值）", "营销概率", "RdBu_r", 0.5),
        (anomaly, "Isolation Forest 异常分（越大越异常）", "异常分", "YlOrRd", np.median(anomaly)),
    )
    test_x, test_y = x.iloc[sp.test_idx], y.iloc[sp.test_idx]
    for ax, (scores, title, units, cmap, threshold) in zip(axes, surfaces):
        contours = ax.contourf(xx, yy, scores, levels=20, cmap=cmap, alpha=0.85)
        fig.colorbar(contours, ax=ax, label=units)
        ax.contour(xx, yy, scores, levels=[threshold], colors="#111827", linestyles="--")
        _class_points(ax, test_x, test_y, sp.y_test)
        ax.set(xlabel="字数 char_len", ylabel="同店最大相似度 same_shop_max_sim", title=title)
    _save(fig, "03_decision_boundary.png", "测试集样本在二维投影上的分布与决策边界")

    X = sp.X_test
    contributions, _ = _native_shap(booster, X)
    order = np.argsort(np.abs(contributions).mean(axis=0))[-14:]
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    ax.axvline(0, color="#9ca3af", lw=0.8)
    for row, j in enumerate(order):
        scores = contributions[:, j]
        points = ax.scatter(scores, row + _swarm_offsets(scores), c=_feature_colors(X[:, j]),
                            cmap="coolwarm", vmin=0, vmax=1, alpha=0.82, s=16, linewidths=0)
    ax.set(yticks=np.arange(len(order)), yticklabels=[FEATURE_ZH[FEATURES[j]] for j in order], xlabel=LOG_ODDS)
    fig.colorbar(points, ax=ax, label="特征取值").set_ticks([0, 1], labels=["低", "高"])
    _save(fig, "04_shap_summary.png", f"LightGBM 的 SHAP 特征贡献（测试集 {len(X)} 条，按 |SHAP| 排序）")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    for ax, feat in zip(axes, ("char_len", "promo_hits")):
        j, name = FEATURES.index(feat), FEATURE_ZH[feat]
        _class_points(ax, X[:, j], contributions[:, j], sp.y_test, colors=("#3b4cc0", "#b40426"))
        ax.axhline(0, **REFERENCE)
        ax.set(xlabel=name, ylabel=LOG_ODDS, title=f"{name} → SHAP 依赖")
    _save(fig, "05_shap_dependence.png", "两个主导特征的 SHAP 依赖（红=营销 蓝=真实）")


def _feature_distribution(df):
    groups = [df.loc[df["label"] == label] for label in range(len(CLASS_NAMES))]
    features = ("char_len", "unique_token_ratio", "same_shop_max_sim", "promo_hits", "specificity", "rating")
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6))
    for ax, feature in zip(axes.flat, features):
        ax.hist([group[feature] for group in groups], bins=28, density=True, histtype="stepfilled",
                alpha=0.5, color=CLASS_COLORS, label=CLASS_NAMES)
        ax.set(title=FEATURE_ZH[feature], yticks=[])
        ax.legend(reverse=True)
    _save(fig, "06_feature_distribution.png", "关键特征在两类评论上的分布差异")


def _confusion_matrices(pred, comparison):
    y = pred["label"].to_numpy()
    for i in (0, 2, 3):
        name = MODEL_NAMES[i]
        threshold = float(comparison.loc[name, "threshold"])
        counts = confusion_counts(y, pred[PREDICTION_COLUMNS[i]].to_numpy(), threshold)
        yield name, threshold, counts.reshape(2, 2)


def fig_confusion(pred=None, comparison=None) -> None:
    pred = _metrics("test_predictions.csv") if pred is None else pred
    comparison = _metrics("model_comparison.csv", "model") if comparison is None else comparison
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))
    for ax, (name, threshold, cm) in zip(axes, _confusion_matrices(pred, comparison)):
        ConfusionMatrixDisplay(cm, display_labels=["真实评论", "营销评论"]).plot(
            ax=ax, cmap="Blues", colorbar=False, text_kw={"fontsize": 16}, values_format="d")
        ax.grid(False)
        _, fp, fn, tp = cm.ravel()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ax.set(xticklabels=["判真实", "判营销"], xlabel="", ylabel="",
               title=f"{name}（阈值 {threshold:.2f}，F1 {f1:.3f}）")
    _save(fig, "07_confusion_matrix.png", "测试集混淆矩阵：规则基线 / 孤立森林 / LightGBM")


def _review_budget(oof):
    y = oof["y"]
    seats = max(1, len(y) // 5)
    caught = [int(ranked_label_hits(y, oof[name])[seats - 1]) for name in MODEL_NAMES]
    return seats, caught, seats * y.mean()


def fig_lift(cv=None) -> None:
    with np.load(MODELS / "cv_oof.npz") as oof:
        n_review, caught, random_caught = _review_budget(oof)
    fig, (ax, ranking) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    bars = ax.bar(MODEL_SHORT, caught, color=MODEL_COLORS)
    ax.axhline(random_caught, label=f"随机抽查期望 {random_caught:.0f} 条", **REFERENCE)
    ax.set(ylabel=f"抓到的营销评论数（共 {n_review} 个复核名额）",
           ylim=(0, max(1, random_caught, *caught) * 1.25),
           title=f"固定 20% 复核预算（{n_review} 条）的产出")
    ax.legend(loc="upper left")
    ax.bar_label(bars, [f"{c}\n精确率 {c / n_review:.0%}" for c in caught], padding=3, fontsize=8.6)
    cv = _metrics("cv_comparison.csv", "model") if cv is None else cv
    vals = (cv.loc[list(MODEL_NAMES[:-1])]
            .assign(label=(MODEL_NAMES[0], *MODEL_SHORT[1:-1]), color=MODEL_COLORS[:-1])
            .sort_values("f1_mean", kind="stable"))
    bars = ranking.barh(vals["label"], vals["f1_mean"], xerr=vals["f1_std"], capsize=3, color=vals["color"])
    ranking.set(xlim=(min(0.90, (vals.f1_mean - vals.f1_std).min() - 0.01),
                      max(1.005, (vals.f1_mean + vals.f1_std).max() + 0.005)),
                xlabel="5 折交叉验证 F1（均值±标准差）", title="不含显式返现兜底时的模型排序")
    ranking.bar_label(bars, fmt="%.3f", label_type="center")
    _save(fig, "08_ops_tradeoff.png", "审核运营视角：固定预算下的拦截产出与模型稳定性")


def fig_importance() -> None:
    imp = _metrics("feature_importance.csv").head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    bars = ax.barh(imp["name_zh"], imp["gain"], color=np.where(imp["gain"] > 800, "#2563eb", "#93c5fd"))
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8.5)
    ax.set(xlabel="分裂增益 Gain", title="LightGBM 特征重要性（前 14）")
    _save(fig, "09_feature_importance.png")


def _label_overview(df):
    stats = json.loads((MET / "label_stats.json").read_text(encoding="utf-8"))
    fig, (retention, rating, confidence) = plt.subplots(1, 3, figsize=(13.2, 4.0))
    kept, dropped = stats["kept_rows"], stats["dropped_low_conf"]
    threshold = stats["confidence_threshold"]
    retention.pie([kept, dropped], labels=[f"保留 {kept}", f"低置信 {dropped}"],
                  colors=["#2563eb", "#cbd5e1"], autopct="%1.1f%%", startangle=90)
    retention.set_title(f"置信度 ≥ {threshold} 过滤")
    counts = df.pivot_table(index="rating", columns="label", values="review_id", aggfunc="count", fill_value=0)
    counts.reindex(columns=range(len(CLASS_NAMES)), fill_value=0).set_axis(CLASS_NAMES, axis=1).plot.bar(
        ax=rating, color=CLASS_COLORS, xlabel="星级", ylabel="评论数", title="星级与标签的交叉分布", rot=0)
    confidence.hist(df["confidence"], bins=24, color="#6366f1", edgecolor="white")
    confidence.axvline(threshold, color="#ef4444", ls="--", lw=1.4, label=f"阈值 {threshold}")
    confidence.set(xlabel="DeepSeek 打标置信度", ylabel="评论数", title="打标置信度分布")
    confidence.legend()
    _save(fig, "00_label_overview.png", "数据与标签概览")


def main() -> None:
    reviews = _reviews()
    pred = _metrics("test_predictions.csv")
    test = _metrics("model_comparison.csv", "model")
    cv = _metrics("cv_comparison.csv", "model")
    filtered, split, booster = _model_data(reviews)
    _label_overview(reviews)
    _model_comparison(test, cv)
    fig_pr_roc(pred)
    _model_figures(filtered, split, booster)
    _feature_distribution(filtered)
    fig_confusion(pred, test)
    fig_lift(cv)
    fig_importance()


if __name__ == "__main__":
    main()
