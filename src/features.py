"""低维稠密特征：文本统计、词典信号、同店相似度与订单元数据。"""
from collections import Counter
import re

import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import FEATURES, SHOP_MENU

jieba.setLogLevel(60)

REBATE_TERMS = """返现 返红包 返券 返利 现金 转账 五星截图 截图发
晒图返 评价返 返五元 返三元 返十元 红包""".split()
INDUCE_TERMS = """加微信 微信 客服 有惊喜 有礼 领券 福利 联系老板
晒图 好评 五星 红包 带图评价""".split()
GENERIC_TERMS = """味道好 味道不错 很好吃 服务好 服务热情 下次还来
值得推荐 强烈推荐 五星好评 物超所值 性价比高 非常满意
棒棒 不错不错 好评 还会再来 一如既往 yyds""".split()
SPECIFIC_TERMS = """麻 辣 嫩 鲜 脆 软糯 入味 分量 包装 配送
汤 面 饭 肉 菜 茶 咖啡 甜 咸 油 腻 口感 嚼劲 温度 锅底 皮 汁 蛋 虾 牛 鸡
凉 热 香 酸 苦 奶 果 薯条 汉堡 拉面""".split()
POS_LEXICON = """好吃 好喝 不错 满意 喜欢 推荐 新鲜 入味 香
嫩 脆 贴心 快 干净 实惠 划算 惊喜 赞 绝 舒服 完美 巴适 地道 正宗 足 热情 快 值""".split()
NEG_LEXICON = """难吃 失望 差 慢 凉 冷 坨 咸 油 腻 腥 不新鲜 漏 撒 贵 坑 气 差评
退 少 硬 糊 苦 酸 一般 不值 等 投诉""".split()

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F]")
PUNCT_RE = re.compile(r"[，。！？、；：…—～·,.!?;:]")
EXCL_RE = re.compile(r"[!！]")
MENU_TERMS = sorted({w for v in SHOP_MENU.values() for w in v.split() if len(w) >= 2})
DISH_TERMS = SPECIFIC_TERMS + MENU_TERMS
TEXT_FEATURES, SHOP_FEATURES = FEATURES[:15], FEATURES[15:17]
ORDER_COLUMNS = FEATURES[17:20]

def _count_hits(text: str, terms: list[str]) -> int:
    return sum(text.count(t) for t in terms)

def text_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for text in df["text"].fillna("").astype(str):
        length = len(text)
        counts = Counter(token for word in jieba.cut(text) if (token := word.strip()))
        token_count = counts.total()
        char_scale, token_scale = max(length, 1), max(token_count, 1)
        diversity = len(set(text)) / char_scale
        rebate, induce = _count_hits(text, REBATE_TERMS), _count_hits(text, INDUCE_TERMS)
        pos, neg = _count_hits(text, POS_LEXICON), _count_hits(text, NEG_LEXICON)
        rows.append((
            length, token_count, len(counts) / token_scale, diversity,
            len(PUNCT_RE.findall(text)) / char_scale, len(EMOJI_RE.findall(text)),
            len(EXCL_RE.findall(text)), 1 - diversity, max(counts.values(), default=0) / token_scale,
            rebate + induce, int(rebate > 0), int(induce > 0),
            min(_count_hits(text, GENERIC_TERMS) / max(length / 12, 1), 1.0),
            min(_count_hits(text, DISH_TERMS) / char_scale * 4, 1.0),
            (pos - neg) / max(pos + neg, 1),
        ))
    return pd.DataFrame(rows, index=df.index, columns=TEXT_FEATURES)

def similarity_features(df: pd.DataFrame) -> pd.DataFrame:
    """同店余弦均值保留 -1 对角项，两条相同评论的均值为 0。"""
    shops = df["shop_id"].astype(str)
    groups = [rows for rows in shops.groupby(shops, sort=False).indices.values() if len(rows) > 1]
    texts = df["text"].fillna("").astype(str).tolist() if groups else []
    matrix = None
    if any(t.strip() for t in texts):
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=8000)
        matrix = normalize(vectorizer.fit_transform(texts), copy=False)  # Match cosine_similarity's second L2 pass.
    values = np.full((len(df), 2), -1.0)
    values[shops.isna()] = np.nan
    for rows in groups:
        if matrix is None:
            values[rows] = (0.0, -1.0 / len(rows))
            continue
        same_shop = matrix[rows].T
        for start in range(0, len(rows), 64):
            positions = rows[start:start + 64]
            pairwise = (matrix[positions] @ same_shop).toarray()
            offset = np.arange(len(positions))
            pairwise[offset, start + offset] = -1.0
            values[positions, 0] = pairwise.max(axis=1)
            # Keep the original reduction order, including zeros for other shops.
            padded = np.zeros((len(positions), len(df)))
            padded[:, rows] = pairwise
            values[positions, 1] = padded.sum(axis=1) / len(rows)
    return pd.DataFrame(values, index=df.index, columns=SHOP_FEATURES)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    hour = pd.to_datetime(df["created_at"], errors="coerce").dt.hour
    order = df[ORDER_COLUMNS].assign(order_hour=hour.fillna(12), is_late_night=hour.ge(22) | hour.le(2))
    return pd.concat([text_features(df), similarity_features(df), order], axis=1).astype(float)

def attach_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    return pd.concat([df.drop(columns=FEATURES, errors="ignore"), build_features(df)], axis=1)
