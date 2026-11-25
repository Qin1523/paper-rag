"""阶段 8:切块粒度 × top-k 的 Hit@k 评测(不调用 LLM,结果可完全复现)。

命中定义(写死,README 同步):
  对一道题,若 top-k 检索结果中至少有一个块 ① 来自 gold_paper 且 ② 文本包含至少一个关键词
  (大小写不敏感的子串匹配),则该题在 k 下命中。Hit@k = 命中题数 / 总题数。

做法:每种粒度只检索一次 top-max(k),再截取前 1、3、5 个计算,不重复检索。
输出:
  eval/results/hit_at_k.csv   行 = 粒度,列 = Hit@1/3/5(另含命中题数)
  eval/results/hit_at_k.md    同上,Markdown 表 + 运行信息
  eval/results/per_question.csv  每题 × 每粒度:各 k 是否命中、首个命中排名、gold 论文首次出现排名

用法: python eval/run_eval.py --config config.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)


def is_hit(chunk: dict, gold_paper: str, keywords: list[str]) -> bool:
    text = chunk["text"].lower()
    return chunk["paper_id"] == gold_paper and any(kw.lower() in text for kw in keywords)


def evaluate(qa: list[dict], sizes: list[int], ks: list[int], retrieve_many) -> tuple[list[dict], list[dict]]:
    kmax = max(ks)
    summary, per_q = [], []
    questions = [q["question"] for q in qa]
    for size in sizes:
        results = retrieve_many(questions, size, kmax)  # 每种粒度检索一次
        hits = {k: 0 for k in ks}
        for q, res in zip(qa, results):
            ranks = [h["rank"] for h in res if is_hit(h, q["gold_paper"], q["keywords"])]
            paper_ranks = [h["rank"] for h in res if h["paper_id"] == q["gold_paper"]]
            first = min(ranks) if ranks else None
            row = {"qid": q["qid"], "chunk_size": size, "gold_paper": q["gold_paper"]}
            for k in ks:
                hit = first is not None and first <= k
                hits[k] += hit
                row[f"hit@{k}"] = int(hit)
            row["first_hit_rank"] = first if first is not None else ""
            row["gold_paper_first_rank"] = min(paper_ranks) if paper_ranks else ""
            row["top1_paper"] = res[0]["paper_id"]
            row["top1_chunk"] = res[0]["chunk_id"]
            per_q.append(row)
        n = len(qa)
        s = {"chunk_size": size, "n_questions": n}
        for k in ks:
            s[f"hit@{k}"] = round(hits[k] / n, 4)
            s[f"hits@{k}"] = hits[k]
        summary.append(s)
    return summary, per_q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()

    from common import load_config, resolve
    import retrieve as R

    cfg = load_config(args.config)
    R.configure(args.config)
    set_seed(cfg["eval"]["seed"])
    sizes, ks = cfg["chunk_sizes"], cfg["eval"]["ks"]

    with open(resolve(cfg["paths"]["qa_file"]), encoding="utf-8") as f:
        qa = [json.loads(line) for line in f if line.strip()]

    summary, per_q = evaluate(qa, sizes, ks, R.retrieve_many)

    out = resolve(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hit_at_k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0]))
        w.writeheader()
        w.writerows(per_q)

    import chromadb
    import sentence_transformers

    n_papers = len({q["gold_paper"] for q in qa})
    head = "| 切块粒度 (token) | " + " | ".join(f"Hit@{k}" for k in ks) + " |"
    md = [head, "|---:|" + "---:|" * len(ks)]
    for s in summary:
        cells = " | ".join(f"{s[f'hit@{k}']:.3f} ({s[f'hits@{k}']}/{s['n_questions']})" for k in ks)
        md.append(f"| {s['chunk_size']} | {cells} |")
    md += ["",
           f"评测集:{len(qa)} 题,覆盖 {n_papers} 篇论文;检索 top-{max(ks)} 后截取前 k 个。",
           "命中:top-k 中至少一个块来自 gold_paper 且包含至少一个关键词(大小写不敏感)。",
           f"向量模型 {cfg['embedding_model']};重叠比例 {cfg['chunk_overlap_ratio']};单位 bge-m3 token;"
           f"sentence-transformers {sentence_transformers.__version__},chromadb {chromadb.__version__}。"]
    (out / "hit_at_k.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
