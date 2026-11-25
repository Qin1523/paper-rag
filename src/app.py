"""阶段 6:Streamlit 界面。  启动: streamlit run src/app.py

- 主区域:问题输入 + “提问”;回答在上,引用编号 [n] 原样保留;
- 侧边栏:切块粒度(200/400/800,默认取配置)、top-k(1–10);
- 回答下方“检索到的原文片段”:每条一个可展开块,标题“[n] 论文标题 · p.页码 · 相似度”,被引用的片段有标记;
- 拒答时明确提示,并照常展示检索到的片段;
- bge-m3 与 Chroma 客户端用 st.cache_resource 缓存;出错只给提示,不展示堆栈;
- 只有单轮问答,不做登录、历史记录、多轮对话。
- 支持 URL 参数 ?q=问题&size=400&k=5:打开即自动提问(用于演示链接和截图)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_embedder, load_config  # noqa: E402
from generate import LLMCallError, LLMConfigError, generate_from_passages  # noqa: E402
import retrieve as R  # noqa: E402

st.set_page_config(page_title="摄影测量与 NeRF 论文问答", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="正在加载 bge-m3 与向量库(首次约需十几秒)……")
def load_resources() -> dict:
    """预热并缓存向量模型与 Chroma 客户端;retrieve 模块内部复用这两个单例。"""
    cfg = load_config()
    get_embedder(cfg["embedding_model"], cfg["device"])
    R._client()
    return cfg


def md_escape(text: str) -> str:
    """避免 [n][m] 被当成 Markdown 链接、$ 被当成公式。"""
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]").replace("$", "\\$")


def int_param(name: str, default: int, allowed) -> int:
    try:
        v = int(st.query_params.get(name, default))
    except ValueError:
        return default
    return v if v in allowed else default


try:
    cfg = load_resources()
except Exception as e:  # noqa: BLE001
    st.error(f"向量模型或向量库加载失败:{type(e).__name__}。请确认已运行 `python src/embed_index.py`。")
    st.stop()

sizes = cfg["chunk_sizes"]

# ---------- 侧边栏 ----------
with st.sidebar:
    st.header("检索设置")
    default_size = int_param("size", cfg["default_chunk_size"], sizes)
    chunk_size = st.selectbox("切块粒度(token)", sizes, index=sizes.index(default_size))
    k = st.slider("top-k", 1, 10, int_param("k", cfg["top_k"], range(1, 11)))
    st.caption(f"向量模型:{cfg['embedding_model']}\n\n向量库:{cfg['collection_prefix']}{chunk_size}")

# ---------- 主区域 ----------
st.title("摄影测量与 NeRF 论文问答")
st.caption("仅依据检索到的论文片段作答并标注来源 [n];资料不足时拒答。")

url_q = st.query_params.get("q", "")
with st.form("ask"):
    question = st.text_input("问题", value=url_q, placeholder="例如:Instant-NGP 的多分辨率哈希编码如何存储特征?")
    submitted = st.form_submit_button("提问", type="primary")

auto = bool(url_q) and "result" not in st.session_state  # URL 带问题时自动提问一次
if (submitted or auto) and question.strip():
    q = question.strip()
    passages, result, error = [], None, None
    try:
        with st.spinner("检索中……"):
            passages = R.retrieve(q, chunk_size, k)
        with st.spinner("生成回答中……"):
            result = generate_from_passages(q, passages, cfg)
    except LookupError:
        error = f"向量库中没有 {cfg['collection_prefix']}{chunk_size},请先运行 `python src/embed_index.py`。"
    except LLMConfigError as e:
        error = f"{e}。请在项目根目录的 .env 中填写后重启界面。"
    except LLMCallError as e:
        error = f"{e}。检索结果仍展示在下方。"
    except Exception as e:  # noqa: BLE001 — 不向页面暴露堆栈
        error = f"出错了({type(e).__name__}),请查看终端日志。"
    st.session_state["result"] = {"q": q, "size": chunk_size, "k": k,
                                  "result": result, "passages": passages, "error": error}
elif submitted:
    st.warning("请输入问题。")

state = st.session_state.get("result")
if state:
    if (state["size"], state["k"]) != (chunk_size, k):
        st.info(f"下面是用 粒度 {state['size']} / top-{state['k']} 得到的结果;设置已改变,请重新点“提问”。")
    st.markdown(f"**问题:** {md_escape(state['q'])}")

    res = state["result"]
    if state["error"]:
        st.error(state["error"])
    elif res["refused"]:
        st.warning(f"**拒答:** {res['answer']}")
        st.caption("检索到的片段不足以回答该问题。下面仍列出检索到的内容,便于核查。")
    else:
        st.subheader("回答")
        st.markdown(md_escape(res["answer"]))

    passages = res["passages"] if res else state["passages"]
    if passages:
        st.subheader("检索到的原文片段")
        if res and not res["refused"]:
            st.caption("★ 表示该片段被回答引用。")
        for i, p in enumerate(passages, 1):
            star = "★ " if p.get("cited") else ""
            label = f"{star}[{i}] {p['title']} · p.{p['page']} · 相似度 {p['score']:.3f}"
            with st.expander(md_escape(label)):
                st.caption(f"{p['paper_id']} · chunk {p['chunk_id']}")
                st.text(p["text"])
