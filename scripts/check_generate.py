"""阶段 5 验收。

  python scripts/check_generate.py --offline   # 不调用 LLM:测 Prompt 拼装、引用抽取、拒答识别
  python scripts/check_generate.py             # 调用 LLM:3 个有依据问题 + 2 个无依据问题

有依据的问题:回答须带 [n],且被引用的片段来自期望论文;
无依据的问题:须返回固定拒答句(refused=True,无引用)。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate import (REFUSAL, LLMCallError, LLMConfigError, answer, build_messages,  # noqa: E402
                      extract_citations, is_refusal)

ANSWERABLE = [
    ("How does the multiresolution hash encoding store trainable feature vectors?", "2022_Mueller_Instant-NGP"),
    ("LoFTR 为什么不需要特征点检测器?它是怎么建立匹配的?", "2021_Sun_LoFTR"),
    ("In 3D Gaussian Splatting's adaptive density control, when are Gaussians cloned versus split?",
     "2023_Kerbl_3DGS"),
]
UNANSWERABLE = [
    "珠穆朗玛峰顶上水的沸点是多少摄氏度?",
    "Which restaurant do the LoFTR authors recommend in Hangzhou?",
]
# 仅作记录,不计入通过/不通过:答案在语料里,但检索没取到(跨语言检索较弱)。
# 2026-11-25 首次运行:c400 top-5 全来自 COLMAP 论文,却没有第 4 页 "Next Best View Selection";
# 取回的片段只讲 PnP 注册、并说方法在 Sec. 4.2,模型按 Prompt 正确拒答。
# 同一问题的英文版能在 top-3 取到第 4 页。
RETRIEVAL_MISS = [
    ("增量式 SfM 如何选择下一张要注册的图像?", "2016_Schonberger_SfMRevisited"),
]


def offline() -> bool:
    passages = [{"title": "T1", "page": 3, "text": "alpha"}, {"title": "T2", "page": 7, "text": "beta"}]
    msgs = build_messages("Q?", passages)
    assert msgs[0]["role"] == "system" and REFUSAL in msgs[0]["content"]
    assert msgs[1]["content"] == "【资料】\n[1] (T1, p.3) alpha\n[2] (T2, p.7) beta\n\n问题:Q?"

    text, cited, dropped = extract_citations("A [2]. B [1][3]. C [2, 9].", k=3)
    assert cited == [2, 1, 3] and dropped == [9] and text == "A [2]. B [1][3]. C [2].", (text, cited, dropped)
    text, cited, dropped = extract_citations("X [0][4] Y [1]", k=3)
    assert cited == [1] and dropped == [0, 4] and text == "X  Y [1]", (text, cited, dropped)

    assert is_refusal(REFUSAL)
    assert is_refusal(f"“{REFUSAL}”")
    assert is_refusal("根据已检索到的资料，无法回答该问题。")      # 全角逗号
    assert not is_refusal(f"{REFUSAL} 不过 NeRF 使用了 MLP [1]。")  # 拒答句后又作答,不算拒答
    print("离线检查通过:Prompt 拼装、引用抽取(含越界丢弃)、拒答识别")
    return True


def online(size: int, k: int) -> bool:
    ok = True
    for q, gold in ANSWERABLE:
        r = answer(q, size, k)
        cited = [r["passages"][i - 1] for i in r["cited_ids"]]
        good = (not r["refused"]) and bool(cited) and any(p["paper_id"] == gold for p in cited)
        ok &= good
        print(f"\n{'✓' if good else '✗'} [有依据] {q}\n  期望论文: {gold}\n  回答: {r['answer']}")
        for i in r["cited_ids"]:
            p = r["passages"][i - 1]
            print(f"  [{i}] → {p['paper_id']} p.{p['page']}: {p['text'][:100]}…")
    for q in UNANSWERABLE:
        r = answer(q, size, k)
        good = r["refused"] and not r["cited_ids"]
        ok &= good
        print(f"\n{'✓' if good else '✗'} [无依据] {q}\n  回答: {r['answer']}  (refused={r['refused']})")
    for q, gold in RETRIEVAL_MISS:
        r = answer(q, size, k)
        pages = sorted({p["page"] for p in r["passages"] if p["paper_id"] == gold})
        print(f"\n· [记录·检索未命中] {q}\n  检索到 {gold} 的页: {pages}"
              f"\n  回答: {r['answer']}  (refused={r['refused']})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    ok = offline()
    if not args.offline:
        try:
            ok &= online(args.size, args.k)
        except (LLMConfigError, LLMCallError) as e:
            print(f"错误: {e}")
            return 2
    if args.offline:
        print("\n(仅离线部分;完整验收需配置 LLM 后去掉 --offline 再跑)")
    else:
        print(f"\n验收{'通过' if ok else '未通过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
