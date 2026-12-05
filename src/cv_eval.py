"""分层交叉验证与样本外排序。"""
import numpy as np
import pandas as pd

from .config import MET, MODEL_NAMES, MODELS, write_csv, write_json
from .experiment import METRICS, evaluate_scores, folds, load_dataset, rule_score, score_models, split_at
from .metrics import ranked_label_hits


def cv_model_scores(df):
    labels, rules = df["label"].to_numpy(int), rule_score(df)
    results = {name: [] for name in MODEL_NAMES}
    oof = {name: np.empty(len(df)) for name in MODEL_NAMES}
    for fold, (tr, te) in enumerate(folds(labels), 1):
        split = split_at(df, tr, te)
        scores, _, _ = score_models(df, split, scale_forest=True, rules=rules)
        for name, row in evaluate_scores(split, scores).items():
            results[name].append(row | {"fold": fold})
            oof[name][te] = scores[name][1]

    summary = {}
    for name, rows in results.items():
        frame = pd.DataFrame(rows)[METRICS]
        summary[name] = {key: {"mean": mean, "std": std} for key, mean, std
                         in zip(METRICS, frame.mean(), frame.std(ddof=0))}
    return {"summary": summary, "folds": results, "oof": oof}


def lift_curve(labels, scores):
    fraction = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0])
    seats = np.maximum(1, (len(labels) * fraction).astype(int))
    hits = ranked_label_hits(labels, scores)[seats - 1]
    precision = hits / seats
    return pd.DataFrame(dict(top_fraction=fraction, precision_at_k=precision,
                             lift=precision / labels.mean(), recall_at_k=hits / labels.sum())).to_dict("records")


def main(df=None):
    df = load_dataset() if df is None else df
    out = cv_model_scores(df)
    summary, oof = out["summary"], out["oof"]
    table = pd.DataFrame([{"model": name, **{f"{key}_{stat}": metrics[key][stat]
                          for stat in ("mean", "std") for key in METRICS}}
                         for name, metrics in summary.items()])
    labels = df["label"].to_numpy(int)
    write_csv(MET / "cv_comparison.csv", table)
    write_json(MET / "cv_summary.json", summary)
    write_json(MET / "cv_lift.json", dict(base_rate=float(labels.mean()),
               models={name: lift_curve(labels, scores) for name, scores in oof.items()}))
    np.savez(MODELS / "cv_oof.npz", **oof, y=labels)
    print(table[["model", "f1_mean", "f1_std", "roc_auc_mean", "pr_auc_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
