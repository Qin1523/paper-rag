"""按 data/corpus.yaml 下载论文 PDF 到 data/papers/<paper_id>.pdf(已存在则跳过)。

PDF 版权归原作者所有,只在本地使用,不提交到仓库。
用法: python scripts/download_papers.py [--only PAPER_ID ...]
"""
import argparse
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import load_config, resolve  # noqa: E402

UA = "paper-rag-downloader/0.1"


def _ssl_context() -> ssl.SSLContext:
    """用操作系统证书库校验 HTTPS(python.org 版 Python 在 macOS 上默认没有 CA 证书)。"""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())


SSL_CTX = _ssl_context()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", nargs="*", help="只下载这些 paper_id")
    args = ap.parse_args()

    cfg = load_config(args.config)
    corpus = yaml.safe_load(open(resolve(cfg["paths"]["corpus_file"]), encoding="utf-8"))["papers"]
    out_dir = resolve(cfg["paths"]["papers_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for p in corpus:
        if args.only and p["paper_id"] not in args.only:
            continue
        dst = out_dir / f"{p['paper_id']}.pdf"
        if dst.exists() and dst.stat().st_size > 0:
            print(f"skip   {dst.name}")
            continue
        try:
            req = urllib.request.Request(p["pdf_url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("响应不是 PDF")
            dst.write_bytes(data)
            print(f"ok     {dst.name} ({len(data) / 1e6:.1f} MB)")
        except Exception as e:  # noqa: BLE001 — 如实报告,继续下一篇
            failed.append((p["paper_id"], str(e)))
            print(f"FAILED {p['paper_id']}: {e}")
        time.sleep(3)  # arXiv 要求礼貌的抓取间隔

    if failed:
        print(f"\n{len(failed)} 篇下载失败,需要手动处理:")
        for pid, err in failed:
            print(f"  - {pid}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
