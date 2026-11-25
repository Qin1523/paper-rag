"""阶段 7:评测集校验(不做检索、不算 Hit@k,避免按结果改题)。

对 data/eval/qa.jsonl 的每道题检查:
  1. 字段齐全;gold_paper 在语料里;关键词 2–4 个;qid 不重复;
  2. 关键词必须真实出现在 gold_paper 的块文本里(大小写不敏感,三种粒度都查)——硬性要求;
  3. 关键词特异性:gold_paper 的 c400 块中含任一关键词的比例(过高说明关键词太泛,命中判定会失去意义);
  4. 歧义:其他论文中同时出现全部关键词的篇数(>0 说明答案可能被别的论文复述,需人工确认);
  5. 抄原文:问题与 gold_paper 原文共享 ≥ 6 个连续词则提示;
并根据关键词所在块给出 gold_pages 建议(仅供人工核查)。

输出:终端摘要 + eval/qa_review.md(给人逐条审阅的表)。
用法: python scripts/validate_qa.py [--write-gold-pages]
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import load_config, resolve  # noqa: E402

SPECIFICITY_WARN = 0.30
COPY_NGRAM = 6


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-gold-pages", action="store_true", help="把建议的 gold_pages 写回 qa.jsonl")
    args = ap.parse_args()

    cfg = load_config()
    qa_path = resolve(cfg["paths"]["qa_file"])
    qa = [json.loads(line) for line in open(qa_path, encoding="utf-8") if line.strip()]

    chunks = {}
    for size in cfg["chunk_sizes"]:
        with open(resolve(cfg["paths"]["chunks_dir"]) / f"chunks_c{size}.jsonl", encoding="utf-8") as f:
            chunks[size] = [json.loads(line) for line in f]
    by_paper = defaultdict(lambda: defaultdict(list))  # size → paper → [chunk]
    for size, cs in chunks.items():
        for c in cs:
            by_paper[size][c["paper_id"]].append(c)
    papers = sorted(by_paper[400])
    paper_text = {p: " ".join(c["text"] for c in by_paper[400][p]).lower() for p in papers}
    paper_ngrams = {}

    problems, rows, seen = 0, [], set()
    per_paper = Counter(q["gold_paper"] for q in qa)
    for q in qa:
        msgs = []
        for f in ("qid", "question", "gold_paper", "keywords"):
            if f not in q:
                msgs.append(f"缺字段 {f}")
        if q["qid"] in seen:
            msgs.append("qid 重复")
        seen.add(q["qid"])
        gp, kws = q["gold_paper"], q["keywords"]
        if gp not in by_paper[400]:
            msgs.append(f"gold_paper 不在语料: {gp}")
            rows.append((q, msgs, None, None, []))
            problems += 1
            continue
        if not 2 <= len(kws) <= 4:
            msgs.append(f"关键词 {len(kws)} 个(应 2–4)")

        # 2. 关键词必须出现在 gold_paper(三种粒度)
        hard = False
        for kw in kws:
            for size in cfg["chunk_sizes"]:
                if not any(kw.lower() in c["text"].lower() for c in by_paper[size][gp]):
                    msgs.append(f"✗ 关键词不在 c{size} 文本中: '{kw}'")
                    hard = True
                    break
        # 3. 特异性
        cs = by_paper[400][gp]
        hit_chunks = [c for c in cs if any(kw.lower() in c["text"].lower() for kw in kws)]
        spec = len(hit_chunks) / len(cs)
        if spec > SPECIFICITY_WARN:
            msgs.append(f"关键词偏泛:{spec:.0%} 的 c400 块含关键词")
        # 4. 歧义:其他论文同时含全部关键词
        others = [p for p in papers if p != gp and all(kw.lower() in paper_text[p] for kw in kws)]
        if others:
            msgs.append(f"其他论文也含全部关键词: {', '.join(others)}")
        # 5. 抄原文
        if gp not in paper_ngrams:
            w = words(paper_text[gp])
            paper_ngrams[gp] = {tuple(w[i:i + COPY_NGRAM]) for i in range(len(w) - COPY_NGRAM + 1)}
        qw = words(q["question"])
        copied = [" ".join(qw[i:i + COPY_NGRAM]) for i in range(len(qw) - COPY_NGRAM + 1)
                  if tuple(qw[i:i + COPY_NGRAM]) in paper_ngrams[gp]]
        if copied:
            msgs.append(f"与原文共享连续词: '{copied[0]}'")
        # gold_pages 建议:含关键词最多的页
        page_score = Counter()
        for c in hit_chunks:
            page_score[c["page"]] += sum(kw.lower() in c["text"].lower() for kw in kws)
        top = max(page_score.values()) if page_score else 0
        pages = sorted(p for p, s in page_score.items() if s == top)[:3]
        if args.write_gold_pages and not hard:
            q["gold_pages"] = pages
        problems += hard
        rows.append((q, msgs, spec, len(others), pages))

    # 终端摘要
    print(f"题数 {len(qa)},覆盖论文 {len(per_paper)}/{len(papers)} 篇;每篇题数 {min(per_paper.values())}–{max(per_paper.values())}")
    missing = [p for p in papers if p not in per_paper]
    if missing:
        print(f"没有题目的论文: {missing}")
    for q, msgs, *_ in rows:
        if msgs:
            print(f"{q['qid']}: " + " | ".join(msgs))
    print(f"\n硬性问题(关键词不在原文等){problems} 个")

    if args.write_gold_pages and problems == 0:
        with open(qa_path, "w", encoding="utf-8") as f:
            for q in qa:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        print("已写回 gold_pages 建议")

    # 审阅表
    md = ["# 评测集审阅表(阶段 7 草稿,待人工确认)", "",
          f"共 {len(qa)} 题,覆盖 {len(per_paper)} 篇论文。请逐条确认:答案确实在该论文里、关键词可靠。", "",
          "“特异性”= gold 论文中含任一关键词的 c400 块占比(越低越好);“他篇”= 同时含全部关键词的其他论文数。", "",
          "| qid | 问题 | gold 论文 | 关键词 | 建议页 | 特异性 | 他篇 | 提示 |", "|---|---|---|---|---|---:|---:|---|"]
    for q, msgs, spec, n_other, pages in rows:
        kw = "; ".join(q["keywords"])
        note = "<br>".join(m.replace("|", "/") for m in msgs if not m.startswith("其他论文")) or ""
        md.append(f"| {q['qid']} | {q['question']} | {q['gold_paper']} | {kw} | {pages} | "
                  f"{'' if spec is None else f'{spec:.0%}'} | {n_other if n_other is not None else ''} | {note} |")
    out = resolve(cfg["paths"]["results_dir"]).parent / "qa_review.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"审阅表: {out.relative_to(resolve('.'))}")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
