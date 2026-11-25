"""阶段 6 验收截图:对一个有依据问题、一个无依据问题各截一张图,存入 docs/。

前提:界面已启动(streamlit run src/app.py,默认 http://localhost:8501),且 .env 已配置。
依赖:pip install -r requirements-dev.txt(Playwright,复用本机已安装的 Chrome,不另下浏览器)。
用法:python scripts/take_screenshots.py [--url http://localhost:8501]
"""
import argparse
import sys
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
CASES = [
    ("answered", "In 3D Gaussian Splatting, when are Gaussians cloned versus split?"),
    ("refused", "珠穆朗玛峰顶上水的沸点是多少摄氏度?"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    out_dir = ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        for name, q in CASES:
            page.goto(f"{args.url}/?{urlencode({'q': q, 'size': args.size, 'k': args.k})}")
            # 等到回答或拒答出现(含检索 + LLM 调用)
            page.get_by_text("检索到的原文片段").first.wait_for(timeout=120_000)
            if name == "answered":  # 展开第一个被引用的片段,展示可核查的原文
                page.get_by_text("★ [", exact=False).first.click()
                page.wait_for_timeout(800)
            page.wait_for_timeout(1000)
            path = out_dir / f"ui_{name}.png"
            page.screenshot(path=str(path), full_page=True)
            print(f"saved {path.relative_to(ROOT)}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
