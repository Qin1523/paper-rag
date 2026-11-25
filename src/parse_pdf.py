"""阶段 1:PDF 按页解析 → data/pages.jsonl

每页一条记录: {paper_id, title, page(从 1 计), text}
- 双栏论文按"栏 + 纵坐标"给文本块排序,避免左右栏串行;
- 去掉页眉页脚、孤立页码、arXiv 侧边水印;合并连字符换行;压缩空白;
- 不尝试重建公式,公式周边文字原样保留。

用法:
  python src/parse_pdf.py                 # 解析全部 PDF
  python src/parse_pdf.py --inspect 2020_Mildenhall_NeRF --page 3   # 抽检某页
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve  # noqa: E402

EMPTY_PAGE_CHARS = 50          # 少于此字符数视为空页(多为扫描件或纯图页)
MARGIN_RATIO = 0.06            # 页面上下各 6% 视为页眉/页脚区域
REPEAT_RATIO = 0.3             # 在 ≥30% 页面重复出现的边缘行视为页眉页脚

RE_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?\s*$", re.I)
RE_ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[", re.I)
RE_HYPHEN_BREAK = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
# LaTeX 图(latexit)嵌入的 base64 串会漏进文本层,形如 'sha1_base64="..."' 或 '...">AC4nicjV...'
RE_B64_BLOB = re.compile(r"\S*[A-Za-z0-9+/=]{40,}\S*")
RE_SPACES = re.compile(r"[ \t ]+")
RE_HAS_LETTER = re.compile(r"[^\W\d_]")  # 任意语言的字母


def _norm_line(s: str) -> str:
    """用于识别重复页眉页脚:数字统一替换,去空白,小写。"""
    return re.sub(r"\d+", "#", re.sub(r"\s+", "", s)).lower()


def _text_blocks(page: fitz.Page) -> list[tuple[float, float, float, float, str]]:
    blocks = []
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text, _no, btype = b[:7]
        if btype != 0:  # 0 = 文本块, 1 = 图片
            continue
        text = text.strip()
        if text:
            blocks.append((x0, y0, x1, y1, text))
    return blocks


def order_blocks(blocks, page_width: float):
    """栏感知排序:横跨两栏的块作为分隔带,每个带内先左栏(按 y)再右栏(按 y)。"""
    mid = page_width / 2
    tol = page_width * 0.04

    def kind(b):
        x0, _, x1, _, _ = b
        if x1 <= mid + tol:
            return "L"
        if x0 >= mid - tol:
            return "R"
        return "F"  # full width

    wide = sorted([b for b in blocks if kind(b) == "F"], key=lambda b: b[1])
    cols = [b for b in blocks if kind(b) != "F"]

    ordered, prev_y = [], float("-inf")
    for sep in wide + [None]:
        y_cut = sep[1] if sep else float("inf")
        band = [b for b in cols if prev_y <= b[1] < y_cut]
        ordered += sorted([b for b in band if kind(b) == "L"], key=lambda b: (b[1], b[0]))
        ordered += sorted([b for b in band if kind(b) == "R"], key=lambda b: (b[1], b[0]))
        if sep:
            ordered.append(sep)
            prev_y = sep[1]
    return ordered


def find_repeated_edge_lines(doc: fitz.Document) -> set[str]:
    """统计每页上下边缘区域出现的行,在多页重复的视为页眉页脚。"""
    counter: Counter[str] = Counter()
    for page in doc:
        h = page.rect.height
        seen = set()
        for x0, y0, x1, y1, text in _text_blocks(page):
            if y1 < h * MARGIN_RATIO * 1.5 or y0 > h * (1 - MARGIN_RATIO * 1.5):
                for line in text.splitlines():
                    key = _norm_line(line)
                    if key:
                        seen.add(key)
        counter.update(seen)
    threshold = max(3, int(len(doc) * REPEAT_RATIO))
    return {k for k, c in counter.items() if c >= threshold}


def clean_block(text: str) -> str:
    # NFKC:连字 "ﬁ"→"fi"、数学斜体 "𝛼"→"α",保证关键词能字面匹配
    text = unicodedata.normalize("NFKC", text)
    # 不含任何字母的行(图表坐标刻度、孤立数字、残缺公式符号)视为噪声
    text = "\n".join(ln for ln in text.splitlines() if RE_HAS_LETTER.search(ln))
    text = RE_HYPHEN_BREAK.sub(r"\1\2", text)   # "recon-\nstruction" → "reconstruction"
    text = text.replace("\n", " ")
    text = RE_B64_BLOB.sub(" ", text)
    return RE_SPACES.sub(" ", text).strip()


def parse_page(page: fitz.Page, repeated: set[str]) -> str:
    h = page.rect.height
    kept = []
    for b in order_blocks(_text_blocks(page), page.rect.width):
        x0, y0, x1, y1, text = b
        if RE_ARXIV_STAMP.search(text):
            continue
        in_margin = y1 < h * MARGIN_RATIO or y0 > h * (1 - MARGIN_RATIO)
        lines = [ln for ln in text.splitlines() if not RE_PAGE_NUM.match(ln)]
        if in_margin or any(_norm_line(ln) in repeated for ln in lines):
            lines = [ln for ln in lines if _norm_line(ln) not in repeated]
            if in_margin and len(" ".join(lines)) < 80:
                continue  # 边缘区域的短文本:页眉/页脚
        block = clean_block("\n".join(lines))
        if block:
            kept.append(block)
    return "\n".join(kept)


def load_titles(cfg) -> dict[str, str]:
    path = resolve(cfg["paths"]["corpus_file"])
    if not path.exists():
        return {}
    corpus = yaml.safe_load(open(path, encoding="utf-8")) or {}
    return {p["paper_id"]: p["title"] for p in corpus.get("papers", [])}


def parse_pdf(pdf_path: Path, title: str | None) -> list[dict]:
    doc = fitz.open(pdf_path)
    repeated = find_repeated_edge_lines(doc)
    paper_id = pdf_path.stem
    title = title or (doc.metadata or {}).get("title") or paper_id
    records = [
        {"paper_id": paper_id, "title": title, "page": i + 1, "text": parse_page(page, repeated)}
        for i, page in enumerate(doc)
    ]
    doc.close()
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--inspect", metavar="PAPER_ID", help="只打印某篇论文某页的解析结果")
    ap.add_argument("--page", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    papers_dir = resolve(cfg["paths"]["papers_dir"])
    titles = load_titles(cfg)

    if args.inspect:
        recs = parse_pdf(papers_dir / f"{args.inspect}.pdf", titles.get(args.inspect))
        r = recs[args.page - 1]
        print(f"== {r['paper_id']} p.{r['page']}/{len(recs)} ({len(r['text'])} chars) ==\n{r['text']}")
        return 0

    pdfs = sorted(papers_dir.glob("*.pdf"))
    if not pdfs:
        print(f"{papers_dir} 下没有 PDF,先运行 scripts/download_papers.py")
        return 1
    missing_title = [p.stem for p in pdfs if p.stem not in titles]
    if missing_title:
        print(f"警告:以下 PDF 不在语料清单里,标题将取自 PDF 元数据: {missing_title}")

    out_path = resolve(cfg["paths"]["pages_file"])
    total_pages, empty = 0, []
    with open(out_path, "w", encoding="utf-8") as f:
        for pdf in pdfs:
            recs = parse_pdf(pdf, titles.get(pdf.stem))
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if len(r["text"]) < EMPTY_PAGE_CHARS:
                    empty.append((r["paper_id"], r["page"], len(r["text"])))
            total_pages += len(recs)
            print(f"{pdf.stem:<40} {len(recs):>3} 页")

    with open(out_path, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    print(f"\n论文 {len(pdfs)} 篇,总页数 {total_pages},pages.jsonl 行数 {n_lines}"
          f" → {'一致' if n_lines == total_pages else '不一致!'}")
    if empty:
        print(f"\n空文本页 {len(empty)} 个(少于 {EMPTY_PAGE_CHARS} 字符),请确认保留还是剔除:")
        for pid, page, n in empty:
            print(f"  - {pid} p.{page} ({n} chars)")
    else:
        print("没有空文本页。")
    return 0 if n_lines == total_pages else 1


if __name__ == "__main__":
    sys.exit(main())
