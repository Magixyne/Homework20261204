"""项目级常量与路径配置。"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw_reviews.csv"
LABELED, PROCESSED = DATA / "labeled", DATA / "processed"
OUT = ROOT / "outputs"
FIG, MET, MODELS = OUT / "figures", OUT / "metrics", OUT / "models"
REPORT = ROOT / "report"

for _p in (LABELED, PROCESSED, FIG, MET, MODELS, REPORT):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 20261204
TEST_SIZE = 100
CONF_THRESHOLD = 0.75

MODEL_NAMES = (
    "规则基线", "OC-SVM", "Isolation Forest", "LightGBM",
    "LightGBM+规则融合", "LightGBM+返现兜底",
)
PREDICTION_COLUMNS = ("rule", *MODEL_NAMES[1:])

RAW_COLUMNS = "review_id shop_id user_id rating text image_count order_minutes created_at".split()

SHOP_MENU = {
    "S01": "川菜 麻婆豆腐 水煮鱼 回锅肉 宫保鸡丁",
    "S02": "日式拉面 豚骨 溏心蛋 叉烧 煎饺 味噌汤",
    "S03": "奶茶 杨枝甘露 珍珠 芋泥 芝士葡萄 三分糖",
    "S04": "烧烤 羊肉串 烤茄子 烤韭菜 烤鸡翅 生蚝",
    "S05": "轻食 沙拉 鸡胸肉 牛油果 藜麦 油醋汁",
    "S06": "烧腊 叉烧饭 烧鸭 白切鸡 例汤 豉油鸡",
    "S07": "火锅 牛油锅底 毛肚 鸭肠 肥牛 虾滑",
    "S08": "炸鸡 汉堡 薯条 鸡翅 可乐 鸡米花",
    "S09": "咖啡 生椰拿铁 美式 燕麦拿铁 可颂 冷萃",
    "S10": "面馆 牛肉面 炸酱面 馄饨 卤蛋 凉拌黄瓜",
    "S11": "湘菜 剁椒鱼头 小炒黄牛肉 辣椒炒肉 擂椒皮蛋",
    "S12": "甜品 提拉米苏 芒果班戟 双皮奶 杨枝甘露 舒芙蕾",
}

FEATURE_ZH = {
    "char_len": "字数",
    "token_count": "词数",
    "unique_token_ratio": "词汇丰富度",
    "char_diversity": "字符多样性",
    "punct_ratio": "标点密度",
    "emoji_count": "表情符号数",
    "exclam_count": "感叹号数",
    "repeat_char_ratio": "重复字符比",
    "top_token_share": "高频词占比",
    "promo_hits": "促销词命中数",
    "rebate_flag": "显式返现",
    "induce_flag": "利益诱导",
    "generic_ratio": "泛化夸赞比",
    "specificity": "菜品具体度",
    "sentiment": "情感得分",
    "same_shop_max_sim": "同店最大相似度",
    "same_shop_mean_sim": "同店平均相似度",
    "image_count": "配图数",
    "rating": "评分",
    "order_minutes": "配送时长",
    "order_hour": "下单小时",
    "is_late_night": "夜宵时段",
}
FEATURES = list(FEATURE_ZH)


def write_json(path: Path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, frame):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def replace_bytes(path: Path, content: bytes):
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
