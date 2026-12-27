"""Streamlit 界面：个人知识库助手。

启动方式（在项目根目录）：
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from personal_kb.config import load_settings  # noqa: E402
from personal_kb.logging_utils import setup_logging  # noqa: E402
from personal_kb.providers import (  # noqa: E402
    build_chat_client,
    build_embedding_client,
)
from personal_kb.rag import RagAssistant  # noqa: E402
from personal_kb.vector_store import Retriever, load_index_status  # noqa: E402

st.set_page_config(page_title="个人知识库助手", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner=False)
def get_assistant():
    settings = load_settings()
    setup_logging(settings.log_level, settings.logs_dir / "pkb.log")
    chat_client = build_chat_client(settings)
    embedding_client = build_embedding_client(settings)
    retriever = Retriever(settings, embedding_client=embedding_client)
    assistant = RagAssistant(
        settings, retriever=retriever, chat_client=chat_client
    )
    return settings, assistant, retriever


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"参考来源（{len(sources)}）"):
        for number, source in enumerate(sources, 1):
            label = source.get("label") or source.get("source") or "未知来源"
            url = source.get("url") or ""
            if url:
                st.markdown(f"**[{number}] [{label}]({url})**")
            else:
                st.markdown(f"**[{number}] {label}**")
            st.caption(
                f"{source.get('source', '')} · 相关度 {float(source.get('score', 0.0)):.2f}"
            )
            snippet = str(source.get("text") or "")
            if len(snippet) > 1000:
                snippet = snippet[:1000] + "……"
            if snippet:
                st.code(snippet, language=None)


try:
    settings, assistant, retriever = get_assistant()
except Exception as exc:  # 配置或 SDK 初始化失败时给出可执行提示
    st.error(f"启动失败：{exc}")
    st.info(
        "请先完成配置：复制 `.env.example` 为 `.env`，填入模型 API Key；"
        "再运行 `python -m personal_kb index` 构建索引。"
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("📚 个人知识库助手")
st.caption("RAG：从知识库检索片段，再让大模型基于片段回答，并给出参考来源。")

# ---------- 索引状态 ----------
index_status = load_index_status(settings)
index_ready = False
index_error = ""
vector_count = 0
try:
    vector_count = retriever.count()
    index_ready = vector_count > 0
except Exception as exc:
    index_error = str(exc)

with st.sidebar:
    st.header("知识库")
    if index_ready:
        st.metric("向量片段数", vector_count)
    else:
        st.warning("索引未就绪")
    if index_error:
        st.error(index_error)

    top_k = st.slider(
        "检索片段数 top-k",
        min_value=1,
        max_value=10,
        value=min(max(int(settings.retrieval_k), 1), 10),
        disabled=not index_ready,
    )

    st.divider()
    st.markdown(f"**对话模型**：`{settings.llm_provider} / {settings.llm_model}`")
    st.markdown(
        f"**向量模型**：`{settings.embedding_provider} / {settings.embedding_model}`"
    )
    st.caption(f"数据目录：{settings.data_dir}")
    if index_status:
        st.caption(
            f"索引构建于 {index_status.get('built_at', '未知时间')}，"
            f"共 {index_status.get('chunks', '未知')} 个片段。"
        )

    st.divider()
    if st.button("刷新索引连接", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not index_ready:
    st.warning("向量索引尚未构建，当前不能问答。")
    if index_error:
        st.code(index_error, language=None)
    st.info("在项目根目录执行：")
    st.code("python -m personal_kb index", language="bash")
    st.markdown(
        "如果还没有知识库文档，请先把 `.md` / `.txt` / `.pdf` 放进 "
        "`data/knowledge/`，或先运行 `fetch` 和 `summarize` 生成 README 摘要。"
    )
    st.stop()

# ---------- 对话历史 ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

if not st.session_state.messages:
    st.info("知识库已就绪。直接输入问题开始对话，回答下方可以展开查看参考来源。")

prompt = st.chat_input("输入你的问题，例如：这个知识库里讲了什么？")
if prompt:
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages[-settings.max_history_messages :]
    ]

    with st.chat_message("user"):
        st.markdown(prompt)

    result = None
    with st.chat_message("assistant"):
        with st.spinner("正在检索并生成回答……"):
            try:
                result = assistant.answer(prompt, history=history, k=top_k)
            except Exception as exc:
                st.error(f"回答失败：{exc}")
        if result is not None:
            st.markdown(result.answer)
            source_dicts = [
                {
                    "label": source.label,
                    "source": source.source,
                    "url": source.url,
                    "score": source.score,
                    "text": source.text,
                }
                for source in result.sources
            ]
            render_sources(source_dicts)

    if result is not None:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": source_dicts,
            }
        )

st.caption("提示：摘要与回答由模型生成，可能存在误差；重要信息请展开参考来源核对原文。")
