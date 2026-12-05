# 电商/外卖评论区好评返现与水军过滤

基于 LightGBM + Isolation Forest 的营销评论识别实践。原始评论 1000 条，DeepSeek 异步打标 1000 条，
置信度过滤后 981 条进入建模；22 维稠密特征，六种方案在同一测试集与 5 折交叉验证上对比。

## 快速开始

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

首次运行会构建全部产物。此后校验数据、代码、依赖版本和全部产物，吻合时直接复用。
`python scripts/run_all.py --force` 会重建全部产物，并继续复用有效的标注检查点。

需要新标签时，打标环节读取 `DEEPSEEK_API_KEY`（可选 `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`）。
未设置密钥时会探测本机 OpenAI 兼容网关 `http://127.0.0.1:3425/v1`。已有完整标签时可离线复跑。
标注结果增量写入 `data/labeled/deepseek_raw.jsonl`，缺失的批次补齐后才会发布完整标签表。

## 目录

```
data/
  raw_reviews.csv              1000 条原始评论（8 字段）
  labeled/api_labels.csv       DeepSeek 原始标签
  labeled/labeled_reviews.csv  置信度过滤 + 特征后的建模集
  processed/modeling_dataset.csv
  processed/calibration_template.csv   100 条人工校准模板
src/
  config.py       路径、常量、特征清单与中文名
  label.py        异步打标（并发、重试、断点续跑）
  prepare.py      合并标签、置信度过滤、构建特征与模板
  features.py     22 维特征：文本统计 / 词典信号 / 同店相似度 / 订单
  experiment.py   数据划分与六种模型对比
  cv_eval.py      5 折交叉验证 + OOF 分数 + Top-K 提升
  analysis.py     耗时、阈值扫描、错误案例、置信度消融
  hand_calc.py    6 点二维手算推演并与 LightGBM 逐项对照
  visualize.py    中文图表（性能、PR/ROC、决策边界、SHAP 等）
outputs/
  figures/        10 张图
  metrics/        全部指标 JSON / CSV
  models/lightgbm.txt
scripts/md_to_tex.py   把报告 Markdown 转成 LaTeX
report/research_report.md
report/research_report.tex / .pdf
```

## 报告 PDF

报告正文是 `report/research_report.md`；PDF 由脚本生成，可随时重建：

```bash
python scripts/md_to_tex.py                 # Markdown → LaTeX
xelatex -interaction=nonstopmode report/research_report.tex   # 需要 TeX Live（含 ctex）
xelatex -interaction=nonstopmode report/research_report.tex   # 第二遍生成目录
```

需要 XeLaTeX 与 `ctex`、`booktabs`、`tabularx`、`fancyvrb`、`caption`、`enumitem`，
正文用系统中文字体（`fontset=windows`），图片从 `outputs/figures/` 引入。

## 关键结果

| 模型 | 测试集 F1 | 5 折 CV F1 | CV ROC-AUC |
|---|---|---|---|
| 规则基线 | 0.9200 | 0.9529±0.0125 | 0.9789 |
| OC-SVM | 0.9009 | 0.9465±0.0098 | 0.9886 |
| Isolation Forest | 0.9259 | 0.9594±0.0125 | 0.9869 |
| LightGBM | 0.9808 | 0.9913±0.0076 | 0.9995 |
| LightGBM+规则融合 | 0.9808 | 0.9942±0.0071 | 0.9998 |
| LightGBM+返现兜底 | **0.9905** | **0.9942±0.0071** | 0.9997 |

## 手动校准

`data/processed/calibration_template.csv` 共 100 条（52 条营销 / 48 条真实），
含 `human_label`、`human_note` 两列空位。填完后按下式复核：

```python
import pandas as pd
t = pd.read_csv("data/processed/calibration_template.csv")
t = t[t.human_label.notna()]
print((t.human_label.astype(int) == t.label).mean())
```

## 验证

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

属性测试覆盖断点续跑、标注与特征对齐、分数与阈值、报表数据和缓存失效。代码契约的证明和可复现反例见[不变量审计](report/invariants.md)。
