import json

import jieba
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import features, prepare
from src.config import FEATURES, RANDOM_STATE


def reviews(ids):
    n = len(ids)
    return pd.DataFrame({
        "review_id": ids, "shop_id": ["001"] * n, "user_id": ["002"] * n,
        "rating": [5] * n, "text": ["abcd"] * n, "image_count": [1] * n,
        "order_minutes": [37] * n, "created_at": ["2026-12-01 22:21:00"] * n,
    })


def dense_similarity(df):
    texts = df["text"].fillna("").astype(str).tolist()
    if not texts:
        return np.empty((0, 2))
    matrix = np.zeros((len(texts), len(texts)))
    if any(t.strip() for t in texts):
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=8000)
        matrix = cosine_similarity(vectorizer.fit_transform(texts))
    np.fill_diagonal(matrix, -1)
    shops = df["shop_id"].astype(str).to_numpy()
    matrix = np.where(shops[:, None] == shops[None, :], matrix, np.nan)
    return np.column_stack([np.nanmax(matrix, axis=1), np.nanmean(matrix, axis=1)])


def original_text_values(text):
    text = "" if text is None else text
    tokens = [token.strip() for token in jieba.lcut(text) if token.strip()]
    length = len(text)
    diversity = len(set(text)) / max(length, 1)

    def hits(terms):
        return sum(text.count(term) for term in terms)

    pos, neg = hits(features.POS_LEXICON), hits(features.NEG_LEXICON)
    return [
        length, len(tokens), len(set(tokens)) / max(len(tokens), 1), diversity,
        len(features.PUNCT_RE.findall(text)) / max(length, 1),
        len(features.EMOJI_RE.findall(text)), len(features.EXCL_RE.findall(text)),
        1 - diversity, pd.Series(tokens).value_counts().max() / len(tokens) if tokens else 0,
        hits(features.REBATE_TERMS + features.INDUCE_TERMS),
        int(hits(features.REBATE_TERMS) > 0), int(hits(features.INDUCE_TERMS) > 0),
        min(hits(features.GENERIC_TERMS) / max(length / 12, 1), 1),
        np.clip(hits(features.SPECIFIC_TERMS + features.MENU_TERMS) / max(length, 1) * 4, 0, 1),
        (pos - neg) / max(pos + neg, 1),
    ]


texts = st.one_of(st.none(), st.lists(st.sampled_from([
    "快", "差评", "醒茶", "嫩", "返红包", "含多词 空格", "x", "xyz", " ", "！", "🤗", "\n",
]), max_size=7).map("".join))


@settings(deadline=None, max_examples=40)
@given(st.lists(st.tuples(texts, st.sampled_from(["A", "B", "C"])), max_size=18))
def test_features_match_original_formulas_and_replace_overlapping_metadata(rows):
    raw = reviews([str(i) for i in range(len(rows))])
    raw["text"] = [text for text, _ in rows]
    raw["shop_id"] = [shop for _, shop in rows]
    raw.index = np.arange(len(raw)) // 2
    raw["char_len"] = -999
    result = features.attach_features(raw)
    assert result.columns.tolist() == [c for c in raw.columns if c not in FEATURES] + FEATURES
    assert result["review_id"].tolist() == raw["review_id"].tolist()
    text_oracle = np.array([original_text_values(text) for text, _ in rows]).reshape(-1, 15)
    np.testing.assert_array_equal(result[FEATURES[:15]].to_numpy(), text_oracle)
    np.testing.assert_array_equal(result[FEATURES[15:17]].to_numpy(), dense_similarity(raw))
    np.testing.assert_array_equal(result[FEATURES[17:]].to_numpy(), np.tile([1., 5., 37., 22., 1.], (len(raw), 1)))


@settings(max_examples=12, deadline=None)
@given(st.integers(129, 260), st.integers(0, 65535))
def test_similarity_sum_is_exact_across_shop_and_numpy_block_boundaries(size, seed):
    rng = np.random.default_rng(seed)
    raw = reviews([str(i) for i in range(size)])
    raw["shop_id"] = rng.choice(["工", "茶", "小"], size, p=[.65, .2, .15])
    tokens = rng.choice(["包装稳", "配送慢", "微辣", "味道好", "回购", "辣椒油"], (size, 4))
    raw["text"] = ["".join(row) for row in tokens]
    np.testing.assert_array_equal(features.similarity_features(raw).to_numpy(), dense_similarity(raw))


def test_signed_mean_keeps_the_diagonal_and_lexicon_keeps_duplicate_weight():
    assert FEATURES == [
        "char_len", "token_count", "unique_token_ratio", "char_diversity", "punct_ratio",
        "emoji_count", "exclam_count", "repeat_char_ratio", "top_token_share", "promo_hits",
        "rebate_flag", "induce_flag", "generic_ratio", "specificity", "sentiment",
        "same_shop_max_sim", "same_shop_mean_sim", "image_count", "rating", "order_minutes",
        "order_hour", "is_late_night",
    ]
    df = reviews(["a", "b", "c", "d", "e"])
    df["shop_id"] = ["pair", "pair", "singleton", "blank", "blank"]
    df["text"] = ["ab", "ab", "快 差", " ", None]
    got = features.build_features(df)
    # Excluding self would give the pair means of 1, not 0.
    np.testing.assert_allclose(got[FEATURES[15:17]], [[1, 0], [1, 0], [-1, -1], [0, -.5], [0, -.5]], atol=1e-15)
    assert got.at[2, "sentiment"] == 1 / 3


@given(st.sampled_from((("辣椒", "豆沙"), ("苹果", "豆腐"), ("烤鸡", "清茶"))))
def test_training_feature_changes_when_only_the_test_review_changes(texts):
    df = reviews(["train", "test"])
    df["text"] = [texts[0]] * 2
    before = features.similarity_features(df).iloc[0]
    df.loc[1, "text"] = texts[1]
    after = features.similarity_features(df).iloc[0]
    assert before["same_shop_max_sim"] == pytest.approx(1)
    assert after["same_shop_max_sim"] == pytest.approx(0)


def make_sandbox(tmp_path, monkeypatch):
    folders = {name: tmp_path / name for name in ("labeled", "processed", "met", "label_parts")}
    for folder in folders.values():
        folder.mkdir()
    monkeypatch.setattr(prepare, "RAW", tmp_path / "raw.csv")
    for name in ("labeled", "processed", "met"):
        monkeypatch.setattr(prepare, name.upper(), folders[name])
    return folders["label_parts"]


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    return make_sandbox(tmp_path, monkeypatch)


def write_inputs(raw, api):
    raw.to_csv(prepare.RAW, index=False)
    api.to_csv(prepare.LABELED / "api_labels.csv", index=False)


@settings(deadline=None, max_examples=24)
@given(st.permutations(("001", "NA", "low", "unlabeled")), st.booleans(), st.booleans())
def test_joins_by_id_preserve_raw_metadata_order_and_filter_corpus(tmp_path_factory, order, evidence, labels):
    with pytest.MonkeyPatch.context() as patch:
        folder = make_sandbox(tmp_path_factory.mktemp("joined"), patch)
        check_join_contract(folder, order, evidence, labels)


def check_join_contract(sandbox, order, evidence, labels):
    raw = reviews(list(order))
    raw["text"] = raw["review_id"].map({"001": "NA", "NA": "NA", "low": "xyz", "unlabeled": "other"})
    raw["rating"] = raw["review_id"].map({"001": 4, "NA": 2, "low": 3, "unlabeled": 1})
    write_inputs(raw, pd.DataFrame({
        "review_id": ["NA", "low", "api_only", "001"], "label": [1, 1, 0, 0],
        "confidence": [.95, .1, .99, .95], "reason": ["A", "B", "C", "D"],
    }))
    evidence_path = sandbox / "label_01_labeled.csv"
    label_path = sandbox / "label_02_labeled.csv"
    if evidence:
        pd.DataFrame({"review_id": ["unlabeled", "NA"], "evidence": ["ignored", "note"]}).to_csv(evidence_path, index=False)
    if labels:
        pd.DataFrame({"review_id": ["api_only", "001"], "label": [1, 0]}).to_csv(label_path, index=False)

    full, raw_count, api_count = prepare.load_labeled_inputs()
    assert raw_count == api_count == 4
    assert full.review_id.tolist() == [review_id for review_id in order if review_id != "unlabeled"]
    by_id = full.set_index("review_id")
    assert by_id["rating"].to_dict() == {"001": 4, "NA": 2, "low": 3}
    assert by_id["text"].to_dict() == {"001": "NA", "NA": "NA", "low": "xyz"}
    assert by_id["user_id"].eq("002").all()
    assert by_id["evidence"].dropna().to_dict() == ({"NA": "note"} if evidence else {})
    assert by_id["label_parallel"].dropna().to_dict() == ({"001": 0} if labels else {})
    got = prepare.build()
    assert got.review_id.tolist() == [review_id for review_id in order if review_id in {"001", "NA"}]
    assert "label_parallel" not in got and got.columns.is_unique
    np.testing.assert_allclose(got["same_shop_mean_sim"], 0, atol=1e-15)
    assert (features.build_features(full)["same_shop_mean_sim"] < 0).any()
    stats = json.loads((prepare.MET / "label_stats.json").read_text(encoding="utf-8"))
    assert (stats["raw_rows"], stats["api_labeled"], stats["kept_rows"], stats["dropped_low_conf"]) == (4, 4, 2, 2)
    assert stats["parallel_agreement"] == (1.0 if labels else None)


def test_no_joined_reviews_write_empty_artifacts(sandbox):
    write_inputs(reviews(["raw_only"]), pd.DataFrame({
        "review_id": ["api_only"], "label": [1], "confidence": [.95], "reason": ["reason"],
    }))
    got = prepare.build()
    assert got.empty and got.columns[-22:].tolist() == FEATURES
    path = prepare.PROCESSED / "calibration_template.csv"
    assert pd.read_csv(path).empty
    stats = json.loads((prepare.MET / "label_stats.json").read_text(encoding="utf-8"))
    assert stats["kept_rows"] == 0
    assert stats["positive_rate"] is stats["mean_confidence"] is stats["parallel_agreement"] is None


@pytest.mark.parametrize("source", ["raw", "API", "parallel"])
def test_duplicate_ids_rejected_before_join(sandbox, source):
    raw_ids = ["001", "001"] if source == "raw" else ["001"]
    api_ids = ["001", "001"] if source == "API" else ["001"]
    write_inputs(reviews(raw_ids), pd.DataFrame({"review_id": api_ids, "label": 0}))
    if source == "parallel":
        for n in range(2):
            pd.DataFrame({"review_id": ["001"], "evidence": [str(n)]}).to_csv(
                sandbox / f"label_{n}_labeled.csv", index=False,
            )
    with pytest.raises(ValueError, match="duplicate review_id"):
        prepare.load_labeled_inputs()


def labeled(ids, labels):
    return reviews(ids).assign(label=labels, confidence=.9, reason="reason")


@settings(deadline=None, max_examples=40)
@given(st.lists(st.integers(0, 1), max_size=120), st.integers(0, 160))
def test_calibration_fills_requested_count_deterministically(labels, n):
    df = labeled([str(i) for i in range(len(labels))], labels)
    got = prepare._calibration_sample(df, n)
    assert got["review_id"].is_unique
    assert got["case_no"].tolist() == list(range(1, min(n, len(labels)) + 1))
    pd.testing.assert_frame_equal(got, prepare._calibration_sample(df, n))
    if len(df) >= n and len(df):
        shuffled = df.sample(frac=1, random_state=RANDOM_STATE)
        pos = shuffled[shuffled.label == 1].head(round(n * df.label.mean()))
        neg = shuffled[shuffled.label == 0].head(n - len(pos))
        legacy = pd.concat([pos, neg]).sample(frac=1, random_state=RANDOM_STATE)
        assert got.review_id.tolist() == legacy.review_id.tolist()


@settings(deadline=None)
@given(st.sampled_from(prepare.IDENTITY), st.sampled_from(["NA", "001", "含中文\n换行"]))
def test_calibration_carries_only_current_reviews_and_archives_displaced_work(tmp_path_factory, field, note):
    tmp_path = tmp_path_factory.mktemp("calibration")
    path = tmp_path / "calibration_template.csv"
    df = labeled(["001", "002", "003"], [0, 1, 0])
    prior = prepare._calibration_sample(df)
    prior.loc[prior.review_id == "001", ["human_label", "human_note"]] = ["0", note]
    prior.loc[prior.review_id == "002", "human_label"] = "1"
    prior.loc[prior.review_id == "003", "human_note"] = "removed review"
    prior.to_csv(path, index=False, encoding="utf-8-sig")
    previous = path.read_bytes()
    updated = df.iloc[[1, 0]].copy()
    updated.loc[updated.review_id == "002", field] = {
        "rating": 4, "image_count": 0, "order_minutes": 14,
    }.get(field, "changed")
    prepare._save_calibration(prepare._calibration_sample(updated), path)
    got = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("review_id")
    assert got.loc["001", prepare.HUMAN_COLUMNS].tolist() == ["0", note]
    assert got.loc["002", prepare.HUMAN_COLUMNS].tolist() == ["", ""]
    archives = set(tmp_path.glob("calibration_template.*.csv"))
    assert any(p.read_bytes() == previous for p in archives)
    prepare._save_calibration(prepare._calibration_sample(updated), path)
    rerun = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("review_id")
    pd.testing.assert_frame_equal(rerun, got)
    assert set(tmp_path.glob("calibration_template.*.csv")) == archives
