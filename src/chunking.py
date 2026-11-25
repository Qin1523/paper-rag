"""阶段 2:按页分块 → data/chunks/chunks_c{200,400,800}.jsonl + 块数统计表

规则(写死在这里,README 同步说明):
- 单位:bge-m3 tokenizer 的 token(不含特殊符号);
- 不跨页:每页单独切,每个块的页码准确;
- 滑动窗口:块长 ≤ size;断点优先落在句子边界(只要块不短于 size 的一半),否则落在词边界,
  绝不在单词中间断开;
- 重叠:相邻块重叠约 chunk_overlap_ratio × size 个 token(按整词回退,三种粒度同一比例);
- 尾块短于 min_tail_ratio × size 时并入前一块(该块可能略超 size);空页不生成块。

用法: python src/chunking.py [--config config.yaml] [--sample 5]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_tokenizer, load_config, resolve  # noqa: E402

RE_SENT_END = re.compile(r"[.!?。！？:;][\"')\]”’]*$")


def page_units(text: str, tokenizer) -> tuple[list[str], list[int], list[bool]]:
    """把一页拆成词,返回 (词, 每词 token 数, 该词后是否为句子/段落边界)。"""
    words, ends = [], []
    for line in text.split("\n"):
        ws = line.split()
        for k, w in enumerate(ws):
            words.append(w)
            ends.append(k == len(ws) - 1 or bool(RE_SENT_END.search(w)))
    if not words:
        return [], [], []
    ids = tokenizer(words, add_special_tokens=False)["input_ids"]
    return words, [max(1, len(x)) for x in ids], ends


def chunk_page(words, ntok, ends, size: int, overlap: int, min_tail: int) -> list[tuple[int, int]]:
    """返回该页每个块的 [start, end) 词下标区间。"""
    n = len(words)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        # 1) 贪心扩展到不超过 size
        total, end = 0, start
        while end < n and (total + ntok[end] <= size or end == start):
            total += ntok[end]
            end += 1
        # 2) 未到页尾时,回退到最近的句子边界(块不短于 size/2)
        if end < n:
            acc = total
            for j in range(end - 1, start, -1):
                if ends[j] and acc >= size // 2:
                    end = j + 1
                    break
                acc -= ntok[j]
                if acc < size // 2:
                    break
        spans.append((start, end))
        if end >= n:
            break
        # 3) 下一块起点:从 end 回退整词,重叠不超过 overlap;起点必须前进
        nxt, back = end, 0
        while nxt - 1 > start and back + ntok[nxt - 1] <= overlap:
            nxt -= 1
            back += ntok[nxt]
        start = nxt
    # 4) 过短尾块并入前一块
    if len(spans) >= 2:
        s, e = spans[-1]
        if sum(ntok[s:e]) < min_tail:
            ps, _ = spans[-2]
            spans[-2:] = [(ps, e)]
    return spans


def build_chunks(pages: list[dict], size: int, cfg: dict, tokenizer) -> list[dict]:
    overlap = round(size * cfg["chunk_overlap_ratio"])
    min_tail = round(size * cfg["min_tail_ratio"])
    chunks = []
    for p in pages:
        words, ntok, ends = page_units(p["text"], tokenizer)
        for idx, (s, e) in enumerate(chunk_page(words, ntok, ends, size, overlap, min_tail)):
            chunks.append({
                "chunk_id": f"{p['paper_id']}|{p['page']}|{idx}",
                "paper_id": p["paper_id"],
                "title": p["title"],
                "page": p["page"],
                "chunk_size": size,
                "text": " ".join(words[s:e]),
            })
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--sample", type=int, default=5, help="随机打印几个块用于抽检")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tokenizer = get_tokenizer(cfg["embedding_model"])
    with open(resolve(cfg["paths"]["pages_file"]), encoding="utf-8") as f:
        pages = [json.loads(line) for line in f]

    out_dir = resolve(cfg["paths"]["chunks_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats, all_chunks = [], {}
    for size in cfg["chunk_sizes"]:
        chunks = build_chunks(pages, size, cfg, tokenizer)
        all_chunks[size] = chunks
        with open(out_dir / f"chunks_c{size}.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        # 用 tokenizer 对最终文本重新计数,核对实际长度
        lens = [len(x) for x in tokenizer([c["text"] for c in chunks], add_special_tokens=False)["input_ids"]]
        stats.append({
            "chunk_size": size,
            "overlap_tokens": round(size * cfg["chunk_overlap_ratio"]),
            "n_chunks": len(chunks),
            "mean_tokens": round(sum(lens) / len(lens), 1),
            "max_tokens": max(lens),
            "over_size": sum(x > size for x in lens),
        })

    # 统计表:CSV + Markdown(只含数字,不含论文原文,可进 git)
    res_dir = resolve(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "chunk_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    header = "| chunk_size | 重叠 token | 块数 | 平均 token | 最大 token | 超过 size 的块 |"
    md = [f"语料:{len({p['paper_id'] for p in pages})} 篇论文,{len(pages)} 页;单位为 bge-m3 tokenizer 的 token。",
          "", header, "|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {s['chunk_size']} | {s['overlap_tokens']} | {s['n_chunks']} | {s['mean_tokens']} "
           f"| {s['max_tokens']} | {s['over_size']} |" for s in stats]
    (res_dir / "chunk_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # 自检:块数随粒度单调下降;所有块的页码都来自 pages.jsonl
    counts = [s["n_chunks"] for s in stats]
    print(f"\n粒度越大块数越少: {'是' if counts == sorted(counts, reverse=True) else '否!'}")
    valid = {(p["paper_id"], p["page"]) for p in pages}
    bad = sum((c["paper_id"], c["page"]) not in valid for cs in all_chunks.values() for c in cs)
    print(f"页码无效的块: {bad}")

    rng = random.Random(args.seed)
    size = cfg["default_chunk_size"]
    print(f"\n随机抽检 {args.sample} 个 c{size} 块:")
    for c in rng.sample(all_chunks[size], args.sample):
        print(f"\n--- {c['chunk_id']} ---\n{c['text'][:160]} ... {c['text'][-160:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
