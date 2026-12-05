"""六点手算：三轮 LightGBM 树桩及 Isolation Forest 路径，并与库输出对照。"""
import math
from itertools import pairwise

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import IsolationForest

from .config import MET, write_json

# A–F：x1 = 字数/20，x2 = 同店相似度×10；y=1 为营销评论
DATA = [
    ("A", 1.0, 1.0, 0), ("B", 2.0, 2.0, 0), ("C", 3.0, 1.0, 0),
    ("D", 4.0, 4.0, 1), ("E", 5.0, 2.0, 0), ("F", 6.0, 5.0, 1),
]
LR = 0.5
LAM = 1.0
ROUNDS = 3


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def split_candidates(X, g, h):
    """枚举 x1 / x2 的所有相邻中点，返回按增益降序的候选。"""
    h = np.broadcast_to(h, g.shape)
    G, H = g.sum(), h.sum()
    base_gain = G**2 / (H + LAM)
    rows = []
    for f, column in enumerate(X.T):
        for a, b in pairwise(np.unique(column)):
            threshold = float((a + b) / 2)
            left = column <= threshold
            GL, HL = g[left].sum(), h[left].sum()
            GR, HR = G - GL, H - HL
            gain = 0.5 * (GL**2 / (HL + LAM) + GR**2 / (HR + LAM) - base_gain)
            count = int(left.sum())
            rows.append(dict(
                feature="x1" if f == 0 else "x2", threshold=threshold, left=left,
                n_left=count, n_right=len(left) - count,
                G_left=GL, H_left=HL, G_right=GR, H_right=HR, gain=float(gain),
                w_left=float(-GL / (HL + LAM)), w_right=float(-GR / (HR + LAM)),
            ))
    return sorted(rows, key=lambda r: -r["gain"])


def _rounded(values, digits=6):
    return [round(float(v), digits) for v in values]


def _split_summary(candidate, fields=()):
    gain = candidate["gain"]
    return dict(feature=candidate["feature"], threshold=candidate["threshold"],
                gain_standard=round(gain, 6), gain_lightgbm=round(2 * gain, 6),
                **{key: round(candidate[key], 6) for key in ("w_left", "w_right", *fields)})


def run_gbdt():
    names, x1, x2, labels = zip(*DATA)
    X, y = np.column_stack((x1, x2)), np.asarray(labels, dtype=float)
    p0 = y.mean()
    F0 = math.log(p0 / (1 - p0))
    F = np.full(len(y), F0)
    rounds = []
    fields = ("n_left", "n_right", "G_left", "H_left", "G_right", "H_right")
    for rnd in range(1, ROUNDS + 1):
        p = sigmoid(F)
        g, h = p - y, p * (1 - p)
        candidates = split_candidates(X, g, h)
        best = candidates[0]
        left, before = best["left"], F
        F = F + LR * np.where(left, best["w_left"], best["w_right"])
        chosen = _split_summary(best) | {
            "members_left": [name for name, flag in zip(names, left) if flag],
            "members_right": [name for name, flag in zip(names, left) if not flag],
        }
        rounds.append(dict(
            round=rnd, F_before=_rounded(before), p_before=_rounded(p),
            gradient=_rounded(g), hessian=_rounded(h),
            G_total=round(float(g.sum()), 6), H_total=round(float(h.sum()), 6),
            candidates=[_split_summary(c, fields) for c in candidates[:5]], chosen=chosen,
            F_after=_rounded(F), p_after=_rounded(sigmoid(F)),
        ))
    return X, y, F0, F, rounds


def c_leaf(size: int) -> float:
    """子叶平均路径修正项 c(n)。"""
    if size <= 1:
        return 0.0
    return 2 * sum(1 / i for i in range(1, size)) - 2 * (size - 1) / size


# 节点为 (特征列, 阈值, 左支, 右支)，None 表示停止划分的叶子。
_ISOLATION_TREES = (
    (2, 3.5, None, (1, 4.5, None, None)),
    (1, 3.5, (2, 1.5, None, None), (2, 4.5, None, None)),
    (1, 4.5, (1, 2.5, None, None), (1, 5.5, None, None)),
)


def _isolation_paths(node, rows, depth=0):
    if node is None:
        return dict.fromkeys((row[0] for row in rows), depth + c_leaf(len(rows)))
    feature, threshold, left, right = node
    branches = ([], [])
    for row in rows:
        branches[0 if row[feature] <= threshold else 1].append(row)
    return _isolation_paths(left, branches[0], depth + 1) | _isolation_paths(right, branches[1], depth + 1)


def isolation_forest_by_hand():
    """三棵随机树，按 s(x)=2^{-E[h]/c(ψ)} 计算异常分。"""
    n = len(DATA)
    c_n = c_leaf(n)
    trees = [_isolation_paths(tree, DATA) for tree in _ISOLATION_TREES]
    points = {}
    for name, *_ in DATA:
        lengths = [paths[name] for paths in trees]
        mean = sum(lengths) / len(lengths)
        points[name] = dict(path_lengths=_rounded(lengths, 4), mean_path=round(mean, 4),
                            anomaly_score=round(2 ** (-mean / c_n), 4))
    return {"psi": n, "c_psi": round(c_n, 6), "points": points}


def main():
    X, y, F0, F, rounds = run_gbdt()
    params = dict(objective="binary", learning_rate=LR, num_leaves=2, max_depth=1,
                  min_data_in_leaf=1, lambda_l2=LAM, verbose=-1, seed=7,
                  feature_pre_filter=False, deterministic=True, num_threads=1)
    booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=ROUNDS)
    raw = booster.predict(X, raw_score=True, num_threads=1)
    prob = booster.predict(X, num_threads=1)
    columns = ["tree_index", "node_depth", "split_feature", "threshold", "split_gain", "value", "count"]
    tree_nodes = booster.trees_to_dataframe()[columns]
    tree_dump = tree_nodes.astype(object).where(tree_nodes.notna(), None).to_dict("records")

    model = IsolationForest(n_estimators=200, max_samples=len(X), random_state=7).fit(X)
    scores = -model.score_samples(X)
    forest = isolation_forest_by_hand()
    forest["sklearn_reference"] = dict(
        raw_scores=_rounded(scores, 4), rank_top2=[DATA[i][0] for i in np.argsort(-scores)[:2]],
        note="随机切分与手算示例树不同，仅对照排序趋势",
    )
    result = dict(
        data=[dict(zip(("name", "x1", "x2", "label"), row)) for row in DATA],
        F0=round(F0, 6), base_rate=float(y.mean()), rounds=rounds,
        final_score=rounds[-1]["F_after"], final_prob=rounds[-1]["p_after"],
        lightgbm_raw=_rounded(raw), lightgbm_prob=_rounded(prob),
        max_abs_diff_raw=float(np.max(np.abs(F - raw))),
        lightgbm_tree_dump=tree_dump,
        isolation_forest=forest,
    )
    write_json(MET / "hand_calc.json", result)
    print(f"F0={F0:.6f} max|manual-LightGBM|={result['max_abs_diff_raw']:.2e}")
    for r in rounds:
        c = r["chosen"]
        print(f"round {r['round']}: {c['feature']}<={c['threshold']} gain={c['gain_lightgbm']:.6f} "
              f"w=({c['w_left']:.6f},{c['w_right']:.6f}) F={r['F_after']}")
    print("iso", {k: v["anomaly_score"] for k, v in forest["points"].items()})


if __name__ == "__main__":
    main()
