"""阶段 5:带引用编号、可拒答的生成。

- LLM 走 OpenAI 兼容接口;LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 只从环境变量(或 .env)读取;
- temperature=0;超时、限流、连接错误做有限次指数退避重试;
- 上下文为编号资料 [1]..[k],与检索排名一致;Prompt 见 SYSTEM_PROMPT / build_messages;
- 拒答完全由模型按 Prompt 判断,不做“检索分数低于阈值就拒答”;
- 后处理:抽取 [n],丢弃 1..k 以外的编号;回答等于固定拒答句时 refused=True 且不给引用。

对外接口: answer(question, chunk_size, k) → {answer, cited_ids, refused, passages}
命令行:   python src/generate.py "问题" --size 400 --k 5
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402

REFUSAL = "根据已检索到的资料,无法回答该问题。"

# 项目核心约束,不要放宽
SYSTEM_PROMPT = f"""你是摄影测量与 NeRF 论文的问答助手。必须严格遵守:
1. 只能依据【资料】中的内容作答,不得使用资料之外的知识。
2. 每个结论后用 [编号] 标注来源,编号对应资料编号;一句话用到多条资料就写 [1][3]。
3. 如果资料不足以回答,只回答这一句话:“{REFUSAL}” 不要猜测。
4. 用与提问相同的语言回答,简洁。"""

STATUS_HINTS = {
    400: "请求格式错误(检查 LLM_MODEL 是否为该服务商支持的模型名)",
    401: "API Key 无效或已失效(检查 LLM_API_KEY)",
    402: "账户余额不足,请到服务商控制台充值",
    403: "无权访问该模型或接口",
    404: "接口地址或模型名不存在(检查 LLM_BASE_URL / LLM_MODEL)",
    422: "请求参数不被接受",
}

RE_CITE_GROUP =re.compile(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]")


class LLMConfigError(RuntimeError):
    """缺少 LLM 环境变量。"""


class LLMCallError(RuntimeError):
    """重试后仍失败的 LLM 调用。"""


def build_messages(question: str, passages: list[dict]) -> list[dict]:
    lines = [f"[{i}] ({p['title']}, p.{p['page']}) {p['text']}" for i, p in enumerate(passages, 1)]
    user = "【资料】\n" + "\n".join(lines) + f"\n\n问题:{question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip()
    return s.strip(" \"'“”‘’「」『』")


def is_refusal(text: str) -> bool:
    """回答(去掉引号、全半角差异、首尾空白后)等于固定拒答句。"""
    return _norm(text).rstrip("。.") == _norm(REFUSAL).rstrip("。.")


def extract_citations(text: str, k: int) -> tuple[str, list[int], list[int]]:
    """返回 (去掉越界编号后的回答, 有效引用编号(去重、按出现顺序), 被丢弃的越界编号)。"""
    valid, dropped = [], []

    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,，、]\s*", m.group(1))]
        keep = [n for n in nums if 1 <= n <= k]
        dropped.extend(n for n in nums if not 1 <= n <= k)
        for n in keep:
            if n not in valid:
                valid.append(n)
        return "".join(f"[{n}]" for n in keep)

    cleaned = RE_CITE_GROUP.sub(repl, text)
    return cleaned, valid, dropped


def _llm_settings() -> tuple[str, str, str]:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
    vals = {v: (os.environ.get(v) or "").strip() for v in names}  # 容忍 .env 里 "=" 后多出的空格
    missing = [v for v in names if not vals[v]]
    if missing:
        raise LLMConfigError(f"缺少环境变量: {', '.join(missing)}(见 .env.example)")
    return vals["LLM_API_KEY"], vals["LLM_BASE_URL"], vals["LLM_MODEL"]


def call_llm(messages: list[dict], cfg: dict) -> str:
    import openai

    api_key, base_url, model = _llm_settings()
    llm = cfg["llm"]
    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=llm["timeout_s"], max_retries=0)
    retryable = (openai.APITimeoutError, openai.RateLimitError, openai.APIConnectionError,
                 openai.InternalServerError)
    last_err: Exception | None = None
    for attempt in range(llm["max_retries"] + 1):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=llm["temperature"])
            return (resp.choices[0].message.content or "").strip()
        except retryable as e:
            last_err = e
            if attempt < llm["max_retries"]:
                time.sleep(2 ** attempt)
        except openai.APIStatusError as e:  # 401/402/404 等不可重试错误;只报状态码与提示,不打印请求内容
            hint = STATUS_HINTS.get(e.status_code, type(e).__name__)
            raise LLMCallError(f"LLM 接口返回错误 {e.status_code}: {hint}") from e
    raise LLMCallError(f"LLM 调用重试 {llm['max_retries']} 次后仍失败: {type(last_err).__name__}") from last_err


def answer(question: str, chunk_size: int | None = None, k: int | None = None,
           cfg: dict | None = None) -> dict:
    from retrieve import retrieve

    cfg = cfg or load_config()
    chunk_size = chunk_size or cfg["default_chunk_size"]
    k = k or cfg["top_k"]
    passages = retrieve(question, chunk_size, k)
    return generate_from_passages(question, passages, cfg)


def generate_from_passages(question: str, passages: list[dict], cfg: dict | None = None) -> dict:
    """已有检索结果时只做生成(界面先展示片段,LLM 出错时片段仍可见)。"""
    cfg = cfg or load_config()
    passages = [dict(p) for p in passages]  # 不修改调用方的列表
    raw = call_llm(build_messages(question, passages), cfg)

    refused = is_refusal(raw)
    if refused:
        text, cited = REFUSAL, []
    else:
        text, cited, _dropped = extract_citations(raw, len(passages))
    for i, p in enumerate(passages, 1):
        p["cited"] = i in cited
    return {"answer": text, "cited_ids": cited, "refused": refused, "passages": passages}


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--size", type=int, default=cfg["default_chunk_size"], choices=cfg["chunk_sizes"])
    ap.add_argument("--k", type=int, default=cfg["top_k"])
    args = ap.parse_args()
    try:
        r = answer(args.question, args.size, args.k, cfg)
    except (LLMConfigError, LLMCallError) as e:
        print(f"错误: {e}")
        return 1
    print(f"回答: {r['answer']}\nrefused={r['refused']} cited_ids={r['cited_ids']}\n")
    for i, p in enumerate(r["passages"], 1):
        mark = "*" if p["cited"] else " "
        print(f"{mark}[{i}] {p['title']} · p.{p['page']} · {p['score']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
