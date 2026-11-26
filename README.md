# paper-rag:摄影测量与 NeRF 论文问答系统

面向摄影测量、多视图几何与 NeRF / 3D Gaussian Splatting 论文的检索增强(RAG)问答系统:PDF 按页解析与分块,bge-m3 向量化,Chroma 检索 top-k,调用 LLM API(OpenAI 兼容接口)生成带引用编号 [n] 的回答;Prompt 约束模型仅依据检索到的上下文作答、标注来源、无依据则拒答,Streamlit 界面同步展示检索到的原文片段。另有自建评测集,以 Hit@1/3/5 对比 200/400/800 三种切块粒度,评测脚本与结果表均可复现。

```
PDF → 按页文本 → 分块(200/400/800) → bge-m3 向量 → Chroma(每种粒度一个 collection)
问题 → bge-m3 向量 → top-k 检索 → 拼装上下文 + 约束 Prompt → LLM → 带 [n] 引用的回答
                                   └→ 同步展示原文片段(论文名、页码、相似度)
```

| 有依据的问题:回答带引用,可展开核对原文 | 无依据的问题:固定拒答句,仍展示检索片段 |
|---|---|
| ![有依据](docs/ui_answered.png) | ![拒答](docs/ui_refused.png) |

## 从零运行

在 macOS(Apple Silicon)+ Python 3.12 上验证过;按顺序复制执行即可。除第 3 步填写 `.env` 外没有手工步骤,而 `.env` 只有第 9、10 步(生成与界面)需要;评测(第 11 步)不调用 LLM。

```bash
# 1. 获取代码并建立虚拟环境
git clone https://github.com/Qin1523/paper-rag.git paper-rag && cd paper-rag
python3.12 -m venv .venv && source .venv/bin/activate

# 2. 安装依赖(版本已锁定)
pip install -r requirements.txt

# 3. 配置 LLM(OpenAI 兼容接口,如 DeepSeek:https://api.deepseek.com / deepseek-chat)
cp .env.example .env   # 然后编辑 .env,填写 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL

# 4. 验证 bge-m3 可用(首次自动下载约 2.3 GB 模型)
python scripts/check_embedding.py

# 5. 按语料清单下载论文 PDF(27 篇,约 490 MB,不进 git)
python scripts/download_papers.py

# 6. PDF 按页解析 → data/pages.jsonl
python src/parse_pdf.py

# 7. 分块(200/400/800) → data/chunks/ 与 eval/results/chunk_stats.{csv,md}
python src/chunking.py

# 8. 向量化并写入 Chroma(M1 上三种粒度合计约 25 分钟),最后自动核对块数与 3 个手工问题
python src/embed_index.py

# 9. (可选)生成验收:3 个有依据问题 + 2 个无依据问题
python scripts/check_generate.py

# 10. 启动界面:http://localhost:8501
streamlit run src/app.py

# 11. 切块粒度评测 → eval/results/hit_at_k.{csv,md}、per_question.csv
python eval/run_eval.py --config config.yaml
```

其他:`python src/retrieve.py "问题" --size 400 --k 5` 在命令行查看检索结果;`python src/generate.py "问题"` 在命令行问答;界面支持 `?q=问题&size=400&k=5` 打开即提问;`pip install -r requirements-dev.txt` 后可用 `python scripts/take_screenshots.py` 重新生成截图。

## 项目结构

```
config.yaml              所有可调参数(切块、top-k、模型名、路径);密钥只从环境变量 / .env 读取
data/corpus.yaml         语料清单(标题 + 来源链接)
data/eval/qa.jsonl       评测集(46 题);unanswerable.jsonl 为 8 道无依据题,仅用于检查拒答
src/parse_pdf.py         PDF 按页解析与清洗
src/chunking.py          按页、按 token 分块
src/embed_index.py       bge-m3 向量化 + Chroma 入库与验收
src/retrieve.py          检索层(不依赖 LLM / 界面,评测复用)
src/generate.py          约束 Prompt、LLM 调用、引用抽取、拒答识别
src/app.py               Streamlit 界面
eval/run_eval.py         Hit@k 评测;eval/results/ 为结果表
scripts/                 下载、校验、验收、截图等辅助脚本
```

## 语料

27 篇开放获取论文,覆盖 NeRF 系列、相机位姿与深度监督、大场景、表面重建与高斯泼溅、多视图几何与特征匹配。标题与链接于 2026-11-25 通过 arXiv API、HAL API 与 CVF 页面核对。**PDF 版权归原作者所有**,仓库只提交清单和下载脚本,不提交 PDF 及由其解析出的全文(`data/pages.jsonl`、`data/chunks/`)。

| # | 论文 | 年份 | 来源 |
|---:|---|---:|---|
| 1 | Bundle Adjustment -- A Modern Synthesis | 2000 | [inria.hal.science](https://inria.hal.science/inria-00548290) |
| 2 | Structure-From-Motion Revisited | 2016 | [openaccess.thecvf.com](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) |
| 3 | MVSNet: Depth Inference for Unstructured Multi-view Stereo | 2018 | [arxiv.org](https://arxiv.org/abs/1804.02505) |
| 4 | SuperGlue: Learning Feature Matching with Graph Neural Networks | 2019 | [arxiv.org](https://arxiv.org/abs/1911.11763) |
| 5 | NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis | 2020 | [arxiv.org](https://arxiv.org/abs/2003.08934) |
| 6 | NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections | 2020 | [arxiv.org](https://arxiv.org/abs/2008.02268) |
| 7 | pixelNeRF: Neural Radiance Fields from One or Few Images | 2020 | [arxiv.org](https://arxiv.org/abs/2012.02190) |
| 8 | NeRF--: Neural Radiance Fields Without Known Camera Parameters | 2021 | [arxiv.org](https://arxiv.org/abs/2102.07064) |
| 9 | Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields | 2021 | [arxiv.org](https://arxiv.org/abs/2103.13415) |
| 10 | LoFTR: Detector-Free Local Feature Matching with Transformers | 2021 | [arxiv.org](https://arxiv.org/abs/2104.00680) |
| 11 | BARF: Bundle-Adjusting Neural Radiance Fields | 2021 | [arxiv.org](https://arxiv.org/abs/2104.06405) |
| 12 | NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction | 2021 | [arxiv.org](https://arxiv.org/abs/2106.10689) |
| 13 | Depth-supervised NeRF: Fewer Views and Faster Training for Free | 2021 | [arxiv.org](https://arxiv.org/abs/2107.02791) |
| 14 | Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields | 2021 | [arxiv.org](https://arxiv.org/abs/2111.12077) |
| 15 | Plenoxels: Radiance Fields without Neural Networks | 2021 | [arxiv.org](https://arxiv.org/abs/2112.05131) |
| 16 | Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs | 2021 | [arxiv.org](https://arxiv.org/abs/2112.10703) |
| 17 | Instant Neural Graphics Primitives with a Multiresolution Hash Encoding | 2022 | [arxiv.org](https://arxiv.org/abs/2201.05989) |
| 18 | Block-NeRF: Scalable Large Scene Neural View Synthesis | 2022 | [arxiv.org](https://arxiv.org/abs/2202.05263) |
| 19 | TensoRF: Tensorial Radiance Fields | 2022 | [arxiv.org](https://arxiv.org/abs/2203.09517) |
| 20 | Nerfstudio: A Modular Framework for Neural Radiance Field Development | 2023 | [arxiv.org](https://arxiv.org/abs/2302.04264) |
| 21 | Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields | 2023 | [arxiv.org](https://arxiv.org/abs/2304.06706) |
| 22 | Neuralangelo: High-Fidelity Neural Surface Reconstruction | 2023 | [arxiv.org](https://arxiv.org/abs/2306.03092) |
| 23 | 3D Gaussian Splatting for Real-Time Radiance Field Rendering | 2023 | [arxiv.org](https://arxiv.org/abs/2308.04079) |
| 24 | DUSt3R: Geometric 3D Vision Made Easy | 2023 | [arxiv.org](https://arxiv.org/abs/2312.14132) |
| 25 | 2D Gaussian Splatting for Geometrically Accurate Radiance Fields | 2024 | [arxiv.org](https://arxiv.org/abs/2403.17888) |
| 26 | Grounding Image Matching in 3D with MASt3R | 2024 | [arxiv.org](https://arxiv.org/abs/2406.09756) |
| 27 | Global Structure-from-Motion Revisited | 2024 | [arxiv.org](https://arxiv.org/abs/2407.20219) |

## 实现要点

**解析**(PyMuPDF):逐页取文本块,双栏论文按“栏 + 纵坐标”排序;去掉页眉页脚、孤立页码与 arXiv 侧边水印;NFKC 规范化(连字 ﬁ→fi);合并连字符换行;丢弃不含字母的图表刻度行和 LaTeX 图漏出的 base64 串;不尝试重建公式。27 篇共 534 页,无空文本页。

**分块**:单位为 **bge-m3 tokenizer 的 token**(不含特殊符号);**不跨页**,因此每个块的页码准确;断点优先落在句子边界,否则落在词边界;相邻块**重叠约 12%**(`chunk_overlap_ratio: 0.12`,三种粒度同一比例,按整词回退);短于块长 30% 的尾块并入前一块。

| 切块粒度 | 重叠 token | 块数 | 平均 token | 最大 token |
|---:|---:|---:|---:|---:|
| 200 | 24 | 3239 | 176.5 | 235 |
| 400 | 48 | 1606 | 348.4 | 468 |
| 800 | 96 | 866 | 624.2 | 934 |

**检索**:bge-m3 dense 向量(1024 维、归一化),Chroma 本地持久化、余弦距离,每种粒度一个 collection(`papers_c200/c400/c800`),collection 元数据记录向量模型与切块参数;相似度 = 1 − 余弦距离。

**生成**:上下文为编号资料 [1]..[k](与检索排名一致,带论文标题与页码),系统 Prompt 要求只依据资料作答、每个结论标注 [编号]、资料不足时只回答固定句“根据已检索到的资料,无法回答该问题。”。拒答完全由模型按 Prompt 判断,不设检索分数阈值。后处理抽取 [n] 并丢弃 1..k 以外的编号。`temperature=0`,超时与限流有限次重试。

## 切块粒度评测(Hit@k)

**评测集**:`data/eval/qa.jsonl`,**46 道英文题,覆盖全部 27 篇论文**(每篇 1–3 题),题型含概念定义、方法细节、实验设置。每题标注答案所在论文 `gold_paper` 与 2–4 个关键词。题目不照抄原文句子;关键词经 `scripts/validate_qa.py` 校验确实出现在该论文里,并检查关键词是否过泛、是否被其他论文复述;全部题目经人工审阅后才运行评测。

**命中定义**:对一道题,若 top-k 检索结果中**至少有一个块来自 `gold_paper` 且文本包含至少一个关键词**(大小写不敏感的子串匹配),则该题在 k 下命中。Hit@k = 命中题数 / 总题数。每种粒度只检索一次 top-5,再截取前 1、3、5 个。

**结果**(直接取自 `eval/results/hit_at_k.md`,`python eval/run_eval.py --config config.yaml` 可逐字节复现):

| 切块粒度 (token) | Hit@1 | Hit@3 | Hit@5 |
|---:|---:|---:|---:|
| 200 | 0.435 (20/46) | 0.696 (32/46) | 0.739 (34/46) |
| 400 | 0.500 (23/46) | 0.761 (35/46) | 0.826 (38/46) |
| 800 | 0.609 (28/46) | 0.826 (38/46) | 0.891 (41/46) |

**结论**:在本评测集上,800 token 的块在 k=1、3、5 下都最高,200 最低,400 居中;粒度从 200 增到 800,Hit@5 从 0.739 升到 0.891。但同样取 k 个块时,大块覆盖的原文更多(见下),所以这个差距有一部分来自“看到的文本更多”,而不只是“切得更好”。样本只有 46 题,相邻粒度只差 3–5 题,不能据此下普遍结论。逐题结果(含首个命中排名、gold 论文首次出现的排名)见 `eval/results/per_question.csv`。

**局限**:

- 跨粒度比较并不完全公平:同样取 top-k,800 token 的块覆盖的原文约是 200 的 3.5 倍(平均 624 vs 177 token),命中关键词的机会天然更大;这里比较的是“同样取 k 个块”,不是“同样多的上下文”。
- 样本量小(46 题),粒度之间相差 3–8 题,差距不一定显著,结论只适用于本评测集。
- 命中判定是关键词子串匹配:块里出现关键词不等于完整给出答案(例如 q09 的 rank 1 只提到 optimal transport,真正的答案 Sinkhorn 在 rank 2),反过来用不同措辞给出答案的块会被判为未命中。
- 评测集全为英文:开发中观察到中文提问检索英文论文效果较差(例如“增量式 SfM 如何选择下一张要注册的图像”没有取到 COLMAP 论文的对应页,模型因此正确拒答),本结果不代表中文提问的表现。

## 已知局限

- **公式**:只保留公式周边文字,不重建公式;公式密集段落的文本质量较差。
- **扫描件**:只处理有文本层的 PDF;本语料无扫描页,但扫描版论文需要另做 OCR。
- **图表**:图中文字、表格按文本块抽取,表格结构不保留(例如部分附录页主要是数字)。
- **只用 dense 检索**:没有关键词 / 混合检索,专有名词、编号类问题可能召回不足。
- **无 rerank**:top-k 直接按向量相似度排序送入 LLM。
- **单轮问答**:没有多轮对话与历史记录。
- **跨语言**:中文提问检索英文论文弱于英文提问。
- **生成可复现性**:同一问题多次提问,回答措辞可能略有不同(服务端在 `temperature=0` 下仍非完全确定);引用与拒答行为在验收中保持一致。评测不调用 LLM,不受影响。

## 后续

以下是可以尝试但**本项目没有实现**的改进,未计入任何结果:混合检索(BM25 + dense)、rerank、按“相同上下文 token 数”而非“相同 k”比较粒度、扩充评测集并加入中文题、答案级(而非关键词级)评测。

## 约定

- 所有可调参数在 `config.yaml`,代码中不写死。
- 密钥只从环境变量 / `.env` 读取,`.env` 已被 git 忽略;仓库中不含任何密钥。
- 每个开发阶段(0–9)各有一个独立的 git commit。
