"""阶段 3:bge-m3 向量化 + 写入 Chroma(每种粒度一个 collection)

- collection 名 = collection_prefix + size(papers_c200 / papers_c400 / papers_c800),余弦距离;
- 存 documents(原文)、embeddings(归一化)、metadatas(paper_id/title/page/chunk_size)、ids(chunk_id);
- 向量模型名与切块参数写进 collection metadata,避免之后混用;
- 可重复运行:默认跳过已存在且参数一致的 collection;--rebuild 删除重建。

用法:
  python src/embed_index.py                 # 建库(缺哪个建哪个)
  python src/embed_index.py --rebuild       # 全部重建
  python src/embed_index.py --sizes 400     # 只处理某个粒度
  python src/embed_index.py --check         # 只做验收:核对块数 + 3 个手工问题
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_embedder, load_config, pick_device, resolve  # noqa: E402

WRITE_BATCH = 1000  # Chroma 单次写入上限约 5461,分批写入

# 验收用的手工问题:(问题, 期望出现在 top-3 的 paper_id)
CHECK_QUERIES = [
    ("How does the multiresolution hash encoding store trainable feature vectors?",
     "2022_Mueller_Instant-NGP"),
    ("How does incremental structure-from-motion choose the next best view to register?",
     "2016_Schonberger_SfMRevisited"),
    # 原第 3 题 "How are 3D Gaussians projected to 2D screen space ... covariance parameterized?"
    # 在 c400 下 top-3 全是 2DGS:2DGS 第 3 页复述了 3DGS 的 Σ=RSSᵀRᵀ 与投影,答案确实在两篇里,
    # 题目本身有歧义,所以换成只有 3DGS 回答的问题。(评测集出题时同样要避开这类“被复述”的内容。)
    ("In adaptive density control, when are Gaussians cloned versus split?",
     "2023_Kerbl_3DGS"),
]


def collection_meta(cfg: dict, size: int, n_chunks: int) -> dict:
    return {
        "hnsw:space": "cosine",
        "embedding_model": cfg["embedding_model"],
        "chunk_unit": cfg["chunk_unit"],
        "chunk_size": size,
        "chunk_overlap_ratio": cfg["chunk_overlap_ratio"],
        "min_tail_ratio": cfg["min_tail_ratio"],
        "n_chunks": n_chunks,
    }


def get_client(cfg: dict):
    import chromadb

    return chromadb.PersistentClient(path=str(resolve(cfg["paths"]["chroma_dir"])))


def load_chunks(cfg: dict, size: int) -> list[dict]:
    path = resolve(cfg["paths"]["chunks_dir"]) / f"chunks_c{size}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build(cfg: dict, size: int, rebuild: bool) -> None:
    client = get_client(cfg)
    name = f"{cfg['collection_prefix']}{size}"
    chunks = load_chunks(cfg, size)
    meta = collection_meta(cfg, size, len(chunks))

    existing = {c.name for c in client.list_collections()}
    if name in existing:
        col = client.get_collection(name)
        same = all(col.metadata.get(k) == v for k, v in meta.items()) and col.count() == len(chunks)
        if not rebuild and same:
            print(f"[{name}] 已存在且参数一致({col.count()} 块),跳过。用 --rebuild 强制重建。")
            return
        if not rebuild:
            raise SystemExit(f"[{name}] 已存在但参数或块数不一致(现有 {col.count()} 块,"
                             f"应为 {len(chunks)} 块),请加 --rebuild 重建。")
        client.delete_collection(name)
        print(f"[{name}] 已删除,重建中……")

    model = get_embedder(cfg["embedding_model"], cfg["device"])
    t0 = time.time()
    emb = model.encode(
        [c["text"] for c in chunks],
        batch_size=cfg["embedding_batch_size"],
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"[{name}] 编码 {len(chunks)} 块,用时 {time.time() - t0:.0f}s,维度 {emb.shape[1]}")

    col = client.create_collection(name, metadata=meta, embedding_function=None)
    for i in range(0, len(chunks), WRITE_BATCH):
        part = chunks[i:i + WRITE_BATCH]
        col.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=emb[i:i + WRITE_BATCH].tolist(),
            documents=[c["text"] for c in part],
            metadatas=[{"paper_id": c["paper_id"], "title": c["title"],
                        "page": c["page"], "chunk_size": c["chunk_size"]} for c in part],
        )
    print(f"[{name}] 写入完成,count() = {col.count()}")


def check(cfg: dict, sizes: list[int]) -> bool:
    client = get_client(cfg)
    ok = True
    print("块数核对(collection.count() vs 阶段 2 切块结果):")
    for size in sizes:
        name = f"{cfg['collection_prefix']}{size}"
        n_expected = len(load_chunks(cfg, size))
        n = client.get_collection(name).count()
        ok &= n == n_expected
        print(f"  {name}: {n} vs {n_expected} → {'一致' if n == n_expected else '不一致!'}")

    model = get_embedder(cfg["embedding_model"], cfg["device"])
    print("\n手工问题 top-3(score = 1 − 余弦距离):")
    for q, gold in CHECK_QUERIES:
        qv = model.encode([q], normalize_embeddings=True).tolist()
        print(f"\nQ: {q}\n   期望: {gold}")
        for size in sizes:
            col = client.get_collection(f"{cfg['collection_prefix']}{size}")
            r = col.query(query_embeddings=qv, n_results=3, include=["metadatas", "distances"])
            hits = [(m["paper_id"], m["page"], 1 - d) for m, d in zip(r["metadatas"][0], r["distances"][0])]
            hit = any(p == gold for p, _, _ in hits)
            ok &= hit
            shown = "; ".join(f"{p} p.{pg} ({s:.3f})" for p, pg, s in hits)
            print(f"   c{size:<4} {'✓' if hit else '✗'} {shown}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--sizes", type=int, nargs="*", help="只处理这些粒度(默认取配置里的全部)")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--check", action="store_true", help="只做验收检查,不建库")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sizes = args.sizes or cfg["chunk_sizes"]
    print(f"model={cfg['embedding_model']} device={pick_device(cfg['device'])}")
    if not args.check:
        for size in sizes:
            build(cfg, size, args.rebuild)
    ok = check(cfg, sizes)
    print(f"\n验收{'通过' if ok else '未通过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
