"""阶段 4:检索层。只依赖 bge-m3 与 Chroma,不依赖 LLM / Streamlit,评测脚本直接复用。

retrieve(query, chunk_size, k) → [{rank, chunk_id, paper_id, title, page, text, score}]
score = 余弦相似度 = 1 − Chroma 余弦距离。

命令行: python src/retrieve.py "问题" --size 400 --k 5
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_embedder, load_config, resolve  # noqa: E402


_CONFIG_PATH: str | None = None


def configure(config_path: str | None) -> None:
    """切换配置文件(评测脚本的 --config 用),并清空缓存的配置与 collection。"""
    global _CONFIG_PATH
    _CONFIG_PATH = config_path
    _cfg.cache_clear()
    _client.cache_clear()
    get_collection.cache_clear()


@lru_cache(maxsize=1)
def _cfg() -> dict:
    return load_config(_CONFIG_PATH)


@lru_cache(maxsize=1)
def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(resolve(_cfg()["paths"]["chroma_dir"])))


@lru_cache(maxsize=8)
def get_collection(chunk_size: int):
    """取某粒度的 collection;不存在时抛出带提示的错误。"""
    cfg = _cfg()
    name = f"{cfg['collection_prefix']}{chunk_size}"
    try:
        col = _client().get_collection(name)
    except Exception as e:  # chromadb 不同版本抛出的异常类型不同
        raise LookupError(f"collection {name} 不存在,请先运行 python src/embed_index.py") from e
    model_in_index = col.metadata.get("embedding_model")
    if model_in_index != cfg["embedding_model"]:
        raise RuntimeError(f"{name} 用 {model_in_index} 建库,与配置的 {cfg['embedding_model']} 不一致")
    return col


def embed_queries(queries: list[str]):
    """bge-m3 对查询不需要指令前缀;与建库时一样归一化。"""
    cfg = _cfg()
    model = get_embedder(cfg["embedding_model"], cfg["device"])
    return model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)


def retrieve(query: str, chunk_size: int | None = None, k: int | None = None) -> list[dict]:
    return retrieve_many([query], chunk_size, k)[0]


def retrieve_many(queries: list[str], chunk_size: int | None = None, k: int | None = None) -> list[list[dict]]:
    """批量检索(评测用,一次编码所有问题)。"""
    cfg = _cfg()
    chunk_size = chunk_size or cfg["default_chunk_size"]
    k = k or cfg["top_k"]
    col = get_collection(chunk_size)
    r = col.query(
        query_embeddings=embed_queries(queries).tolist(),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for ids, docs, metas, dists in zip(r["ids"], r["documents"], r["metadatas"], r["distances"]):
        results.append([
            {
                "rank": i + 1,
                "chunk_id": cid,
                "paper_id": m["paper_id"],
                "title": m["title"],
                "page": m["page"],
                "text": doc,
                "score": round(1.0 - d, 4),
            }
            for i, (cid, doc, m, d) in enumerate(zip(ids, docs, metas, dists))
        ])
    return results


def main() -> int:
    cfg = _cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--size", type=int, default=cfg["default_chunk_size"], choices=cfg["chunk_sizes"])
    ap.add_argument("--k", type=int, default=cfg["top_k"])
    args = ap.parse_args()

    for h in retrieve(args.query, args.size, args.k):
        snippet = h["text"][:80].replace("\n", " ")
        print(f"[{h['rank']}] {h['score']:.3f}  {h['paper_id']}  p.{h['page']}  | {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
