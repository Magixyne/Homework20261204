"""异步调用 DeepSeek 批量打标，支持断点续跑。"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd
from filelock import AsyncFileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LABELED, RAW, replace_bytes  # noqa: E402

SYSTEM_PROMPT = (
    "你是电商平台评论审核专家。判断每条中文外卖评论是否为“营销性评论”"
    "（好评返现、利益诱导、模板水军、低信息刷评）。只输出 JSON，不要解释。"
)

RUBRIC = """判定标准：
label=1 的情形：
1) 明确利益交换：返现、红包、五星截图、加微信、晒图返现、评价返券；
2) 隐性诱导：晒图找客服有惊喜、好评有礼、评价后联系老板、带图评价领福利；
3) 模板水军：5 星泛化夸赞（味道好、服务好、下次还来），无任何具体菜品/细节；
4) 低信息刷评：重复词、纯 emoji、超短且满分、无可核查信息；
5) 与消费体验无关的复制粘贴推广。
label=0 的情形：
- 有具体菜品、口感、分量、包装、配送、价格等细节的真实体验，无论好评差评；
- 简短但具体的真实感受；
- 有理有据的差评/中评。
注意：不要仅因 5 星判 1；差评一律 0（除非含返现/推广话术）；confidence 为 0-1 两位小数，
表示你对 label 的把握；reason 不超过 16 个汉字，不含英文逗号。"""

RESULT_SCHEMA = (
    '输出严格 JSON：{"results":[{"review_id":"R0001","label":0,'
    '"confidence":0.95,"reason":"具体菜品细节"}]}，必须覆盖输入的全部评论，顺序不限。'
)

def resolve_endpoint() -> tuple[str, str, str]:
    env = os.environ
    if key := env.get("DEEPSEEK_API_KEY", "").strip():
        base = env.get("DEEPSEEK_BASE_URL", "").strip() or "https://api.deepseek.com"
        return base.rstrip("/"), key, env.get("DEEPSEEK_MODEL", "deepseek-chat")
    gateway = env.get("DEEPSEEK_GATEWAY", "http://127.0.0.1:3425/v1").rstrip("/")
    try:
        httpx.get(f"{gateway}/models", timeout=3).raise_for_status()
    except Exception as exc:
        raise SystemExit(f"未找到 DEEPSEEK_API_KEY，且本机 DeepSeek 网关不可用（{gateway}: {exc}）。"
                         "请设置 DEEPSEEK_API_KEY 后重跑。") from exc
    return gateway, env.get("DEEPSEEK_GATEWAY_KEY", "local"), env.get("DEEPSEEK_MODEL", "deepseek/deepseek-flash")

def review_payload(row: dict) -> dict:
    return dict(review_id=str(row["review_id"]), rating=int(row["rating"]),
                text="" if pd.isna(row["text"]) else str(row["text"]),
                image_count=int(row["image_count"]), order_minutes=int(row["order_minutes"]))

def batch_payload(rows: list[dict]) -> str:
    reviews = json.dumps([review_payload(row) for row in rows], ensure_ascii=False)
    return f"{RUBRIC}\n待判定评论：\n{reviews}\n{RESULT_SCHEMA}"

def review_fingerprint(row: dict) -> str:
    return hashlib.sha256((SYSTEM_PROMPT + batch_payload([row])).encode()).hexdigest()

def parse_result(item: dict) -> dict:
    label = item["label"]
    confidence = float(item["confidence"])
    if isinstance(label, bool) or label not in (0, 1, "0", "1") or not 0 <= confidence <= 1:
        raise ValueError("label 必须为 0 或 1，confidence 必须在 [0, 1]")
    return {"review_id": str(item["review_id"]), "label": int(label),
            "confidence": round(confidence, 4),
            "reason": str(item.get("reason", ""))[:40].replace(",", " ")}

async def call_batch(
    client: httpx.AsyncClient, url: str, key: str, model: str, rows: list[dict],
    sem: asyncio.Semaphore, retries: int = 4,
) -> list[dict]:
    payload = dict(model=model, temperature=0.0, max_tokens=4096, response_format={"type": "json_object"},
                   messages=[{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": batch_payload(rows)}])
    headers = {"Authorization": f"Bearer {key}"}
    expected = {r["review_id"] for r in rows}
    async with sem:
        for attempt in range(retries):
            try:
                resp = await client.post(url, json=payload, headers=headers, timeout=180)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                results = [parse_result(item) for item in json.loads(content)["results"]]
                if len(results) != len(expected) or {row["review_id"] for row in results} != expected:
                    raise ValueError("结果必须和请求的评论 ID 一一对应")
                return results
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
                if attempt + 1 < retries:
                    await asyncio.sleep(1.5 * (2 ** attempt))
                else:
                    print(f"[warn] batch failed ({len(rows)} rows): {exc}")
    return []

def load_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path.exists():
        with path.open("r+b") as checkpoint:
            for line in filter(bytes.strip, checkpoint):
                try:
                    rec = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if line.endswith(b"\n"):
                        raise
                    # Only an unterminated last record can result from an interrupted write.
                    checkpoint.truncate(checkpoint.tell() - len(line))
                    break
                result = parse_result(rec)
                if "input_hash" in rec:
                    result["input_hash"] = rec["input_hash"]
                cache[result["review_id"]] = result
                if not line.endswith(b"\n"):
                    checkpoint.write(b"\n")
    return cache

async def run(df: pd.DataFrame, batch_size: int, concurrency: int) -> pd.DataFrame:
    if batch_size < 1 or concurrency < 1:
        raise ValueError("batch size and concurrency must be positive")
    rows = [review_payload(row) for row in df.to_dict("records")]
    fingerprints = {row["review_id"]: review_fingerprint(row) for row in rows}
    if df["review_id"].isna().any() or "" in fingerprints or len(fingerprints) != len(rows):
        raise ValueError("review_id must be present and unique")
    cache_path = LABELED / "deepseek_raw.jsonl"
    async with AsyncFileLock(str(cache_path) + ".lock"):
        current = {rid: rec for rid, rec in load_cache(cache_path).items() if rid in fingerprints
                   and rec.get("input_hash", fingerprints[rid]) == fingerprints[rid]}
        todo = [row for row in rows if row["review_id"] not in current]
        print(f"[label] cached={len(current)} todo={len(todo)}")
        with cache_path.open("a", encoding="utf-8") as checkpoint:
            def save(results):
                for rec in results:
                    rid = rec["review_id"]
                    current[rid] = rec | {"input_hash": fingerprints[rid]}
                    checkpoint.write(json.dumps(current[rid], ensure_ascii=False) + "\n")
                checkpoint.flush()

            save(rec for rec in current.values() if "input_hash" not in rec)
            if todo:
                base, key, model = resolve_endpoint()
                print(f"[label] endpoint={base} model={model} rows={len(todo)}")
                url, sem = f"{base}/chat/completions", asyncio.Semaphore(concurrency)
                starts, done = range(0, len(todo), batch_size), 0

                async def complete(start):
                    nonlocal done
                    save(await call_batch(client, url, key, model, todo[start:start + batch_size], sem))
                    done += 1
                    if done % 10 == 0 or done == len(starts):
                        print(f"[label] batches {done}/{len(starts)} cached={len(current)}")

                async with httpx.AsyncClient() as client, asyncio.TaskGroup() as pending:
                    for start in starts:
                        pending.create_task(complete(start))
        if len(current) != len(rows):
            raise RuntimeError(f"缺失 {len(rows) - len(current)} 条标签，已保留成功批次供续跑")
        out = pd.DataFrame([current[row["review_id"]] for row in rows],
                           columns=["review_id", "label", "confidence", "reason"])
        replace_bytes(LABELED / "api_labels.csv", out.to_csv(index=False).encode("utf-8-sig"))
    return out

def main(argv=None, *, prepare=True) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="仅跑前 N 条，用于冒烟")
    args = ap.parse_args(argv)
    if args.limit < 0 or args.batch_size < 1 or args.concurrency < 1:
        ap.error("--limit must be nonnegative and batch size/concurrency must be positive")

    from src.prepare import build, read_raw_reviews
    raw = read_raw_reviews(RAW, empty_text="")
    asyncio.run(run(raw.head(args.limit) if args.limit else raw, args.batch_size, args.concurrency))
    if args.limit:
        print("[label] 冒烟模式：仅写入 api_labels.csv，不构建建模数据集")
    elif prepare:
        build()

if __name__ == "__main__":
    main()
