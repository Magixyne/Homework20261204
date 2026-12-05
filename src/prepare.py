"""把原始评论 + DeepSeek 标签 + 并行标注证据合并为建模数据集。"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from .config import CONF_THRESHOLD, FEATURES, LABELED, MET, PROCESSED, RANDOM_STATE, RAW
from .config import replace_bytes, write_csv, write_json
from .features import attach_features

REVIEW_ID = {"review_id": str}
IDENTITY = ["shop_id", "rating", "text", "image_count", "order_minutes", "created_at"]
REVIEW_COLUMNS = ["review_id", *IDENTITY, "label", "confidence", "reason"]
HUMAN_COLUMNS = ["human_label", "human_note"]

def read_raw_reviews(path: Path, *, empty_text: str | None = None) -> pd.DataFrame:
    identifiers = dict.fromkeys(("review_id", "shop_id", "user_id"), str)
    return pd.read_csv(path, converters=identifiers | {"text": lambda text: text or empty_text})

def _check_ids(df: pd.DataFrame, source: str) -> None:
    if df["review_id"].isna().any() or df["review_id"].eq("").any():
        raise ValueError(f"{source}: missing review_id")
    if not df["review_id"].is_unique:
        raise ValueError(f"{source}: duplicate review_id")

def load_labeled_inputs() -> tuple[pd.DataFrame, int, int]:
    """按原始评论顺序合并，保留置信度过滤前的数据和可用的并行标注。"""
    raw = read_raw_reviews(RAW)
    api = pd.read_csv(LABELED / "api_labels.csv", converters=REVIEW_ID)
    files = sorted((LABELED.parent / "label_parts").glob("label_*_labeled.csv"))
    columns = ["review_id", "evidence", "label_parallel"]
    parts = [pd.read_csv(path, converters=REVIEW_ID).rename(columns={"label": "label_parallel"})
             .reindex(columns=columns) for path in files]
    parts = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    for table, name in ((raw, "raw reviews"), (api, "API labels"), (parts, "parallel labels")):
        _check_ids(table, name)
    return raw.merge(api, on="review_id").merge(parts, on="review_id", how="left"), len(raw), len(api)

def _calibration_sample(df: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    order = df.sample(frac=1, random_state=RANDOM_STATE)
    pos, neg = order[order["label"] == 1], order[order["label"] == 0]
    n = min(n, len(pos) + len(neg))
    n_pos = min(len(pos), max(n - len(neg), round(n * (len(pos) / max(len(df), 1)))))
    result = pd.concat([pos.head(n_pos), neg.head(n - n_pos)]).sample(frac=1, random_state=RANDOM_STATE)
    columns = ["case_no", *REVIEW_COLUMNS, *HUMAN_COLUMNS]
    return result.assign(case_no=range(1, len(result) + 1), human_label="", human_note="")[columns]

def _save_calibration(template: pd.DataFrame, path: Path) -> None:
    previous = path.read_bytes() if path.exists() else None
    if previous is not None:
        numeric = dict.fromkeys(["rating", "image_count", "order_minutes"], float)
        old = pd.read_csv(BytesIO(previous), dtype={**dict.fromkeys(REVIEW_COLUMNS + HUMAN_COLUMNS, str), **numeric},
                          keep_default_na=False, na_values=dict.fromkeys(numeric, [""]), float_precision="round_trip")
        _check_ids(old, path.name)
        old = old.set_index("review_id").reindex(columns=IDENTITY + HUMAN_COLUMNS).fillna("")
        current = template.set_index("review_id")
        lookup = old.reindex(current.index)
        same = current[IDENTITY].fillna("").eq(lookup[IDENTITY]).all(axis=1)
        same &= current.index.isin(old.index)
        template[HUMAN_COLUMNS] = lookup[HUMAN_COLUMNS].where(same, "").to_numpy()
        reviewed = old[HUMAN_COLUMNS].ne("").any(axis=1)
        if not old.index[reviewed].isin(current.index[same]).all():
            # 保留无法移入新模板的人工标注及原始评论内容。
            archive = path.with_name(f"{path.stem}.{sha256(previous).hexdigest()}{path.suffix}")
            replace_bytes(archive, previous)
    content = template.to_csv(index=False).encode("utf-8-sig")
    if content != previous:
        replace_bytes(path, content)

def build() -> pd.DataFrame:
    joined, raw_count, api_count = load_labeled_inputs()
    df = joined.loc[joined["confidence"] >= CONF_THRESHOLD].reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    parallel = df.pop("label_parallel").dropna()
    labels = df.loc[parallel.index, "label"]
    po = kappa = None
    if len(labels):
        po = float(labels.eq(parallel).mean())
        pe = float((labels.value_counts(normalize=True) * parallel.value_counts(normalize=True)).sum())
        kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    stats = {
        "raw_rows": raw_count,
        "api_labeled": api_count,
        "kept_rows": len(df),
        "dropped_low_conf": api_count - len(df),
        "confidence_threshold": CONF_THRESHOLD,
        "positive_rate": float(df["label"].mean()) if len(df) else None,
        "mean_confidence": float(df["confidence"].mean()) if len(df) else None,
        "parallel_agreement": po,
        "parallel_kappa": kappa,
        "rating_mean_by_label": df.groupby("label")["rating"].mean().round(3).to_dict(),
    }
    write_json(MET / "label_stats.json", stats)
    feats = attach_features(df)
    for path in (PROCESSED / "modeling_dataset.csv", LABELED / "labeled_reviews.csv"):
        write_csv(path, feats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    _save_calibration(_calibration_sample(feats), PROCESSED / "calibration_template.csv")
    print(f"[prepare] dataset={len(feats)} features={len(FEATURES)} -> {PROCESSED / 'modeling_dataset.csv'}")
    return feats

if __name__ == "__main__":
    build()
