# paper-rag:摄影测量与 NeRF 论文问答系统

> 施工中:阶段 0–8 已完成,完整 README 在阶段 9 补齐。

PDF 按页解析与分块 → bge-m3 向量化 → Chroma 检索 top-k → LLM 生成带 [n] 引用编号的回答,Streamlit 界面同步展示检索到的原文片段;
并用自建评测集以 Hit@1/3/5 对比 200/400/800 三种切块粒度。

```
PDF → 按页文本 → 分块(200/400/800) → bge-m3 向量 → Chroma(每种粒度一个 collection)
问题 → bge-m3 向量 → top-k 检索 → 拼装上下文 + 约束 Prompt → LLM → 带 [n] 引用的回答
                                   └→ 同步展示原文片段(论文名、页码、相似度)
```

## 快速开始(目前可用的步骤)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # 填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
python scripts/check_embedding.py # 验证 bge-m3 可用(首次会下载约 2.3 GB 模型)
python scripts/download_papers.py # 按 data/corpus.yaml 下载论文 PDF(不进 git)
python src/parse_pdf.py           # 生成 data/pages.jsonl
```

## 约定

- 切块单位:bge-m3 tokenizer 的 token(`chunk_unit: tokens`)。
- 所有参数在 `config.yaml`;密钥只从环境变量读取,`.env` 已被 git 忽略。
- 语料清单见 `data/corpus.yaml`。PDF 版权归原作者所有,仓库只放清单和下载脚本。

## 切块粒度评测(Hit@k)

一条命令复现(不调用 LLM):

```bash
python eval/run_eval.py --config config.yaml
```

**评测集**:`data/eval/qa.jsonl`,46 道英文题,覆盖全部 27 篇论文(每篇 1–3 题)。每题标注答案所在论文 `gold_paper` 和 2–4 个关键词;关键词经 `scripts/validate_qa.py` 校验确实出现在该论文里,题目经人工审阅。

**命中定义**:对一道题,若 top-k 检索结果中**至少有一个块来自 `gold_paper` 且文本包含至少一个关键词**(大小写不敏感的子串匹配),则该题在 k 下命中。Hit@k = 命中题数 / 总题数。每种粒度只检索一次 top-5,再截取前 1、3、5 个。

**结果**(直接取自 `eval/results/hit_at_k.md`):

| 切块粒度 (token) | Hit@1 | Hit@3 | Hit@5 |
|---:|---:|---:|---:|
| 200 | 0.435 (20/46) | 0.696 (32/46) | 0.739 (34/46) |
| 400 | 0.500 (23/46) | 0.761 (35/46) | 0.826 (38/46) |
| 800 | 0.609 (28/46) | 0.826 (38/46) | 0.891 (41/46) |

在本评测集上,800 token 的块在三个 k 下都最高,200 最低。逐题结果见 `eval/results/per_question.csv`(含首个命中排名与 gold 论文首次出现的排名)。

**局限(请结合结果一起看)**:

- 跨粒度比较并不完全公平:同样取 top-k,800 token 的块覆盖的原文约是 200 的 3.5 倍(平均 624 vs 177 token),命中关键词的机会天然更大;这里比较的是“同样取 k 个块”,不是“同样多的上下文”。
- 样本量小(46 题),粒度之间相差 3–8 题,差距不一定显著,结论只适用于本评测集。
- 命中判定是关键词子串匹配:块里出现关键词不等于完整给出答案(例如 q09 的 rank 1 只提到 optimal transport,真正的答案 Sinkhorn 在 rank 2),反过来用不同措辞给出答案的块会被判为未命中。
- 评测集全为英文:阶段 5 观察到中文提问检索英文论文效果较差,本结果不代表中文提问的表现。
