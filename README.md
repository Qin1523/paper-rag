# paper-rag:摄影测量与 NeRF 论文问答系统

> 施工中:阶段 0–1 已完成代码,其余阶段待做。完整 README 在阶段 9 补齐。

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
