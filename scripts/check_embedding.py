"""阶段 0 验收:用一句话跑通 bge-m3 编码,输出向量维度与范数。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import get_embedder, load_config, pick_device  # noqa: E402

cfg = load_config()
model = get_embedder(cfg["embedding_model"], cfg["device"])
vec = model.encode(["NeRF 用多层感知机表示连续的辐射场。"], normalize_embeddings=True)
print(f"model={cfg['embedding_model']} device={pick_device(cfg['device'])}")
print(f"shape={vec.shape} dim={vec.shape[1]} norm={float((vec[0] ** 2).sum() ** 0.5):.4f}")
