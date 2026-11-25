"""共享工具:读取配置、解析路径、选择设备、加载向量模型(模块级单例)。"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str) -> Path:
    """把配置里的相对路径解析为相对项目根目录的绝对路径。"""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=2)
def get_embedder(model_name: str, device_pref: str = "auto"):
    """加载 SentenceTransformer 模型;同一进程内只加载一次。"""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=pick_device(device_pref))


@lru_cache(maxsize=2)
def get_tokenizer(model_name: str):
    """bge-m3 自带 tokenizer,用于按 token 计数切块(不加载模型权重)。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)
