"""
Streamlit 前端 —— 企业知识库智能问答演示

启动命令:streamlit run app.py
默认端口:http://localhost:8501
"""

import os
import time
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# 在导入 RAGSystem 前先加载环境变量
load_dotenv()

from rag_core import RAGSystem


# ==================== 页面配置 ====================

st.set_page_config(
    page_title="企业知识库 RAG 问答系统",
    page_icon="📚",
    layout="wide",
)


# ==================== 初始化 RAG 系统(只加载一次) ====================

@st.cache_resource
def get_rag_system():
    """缓存 RAGSystem 实例,避免每次页面刷新都重新加载模型。"""
    return RAGSystem()


# ==================== 侧边栏:文档管理 ====================

with st.sidebar:
    st.title("📚 知识库管理")

    # API Key 检查(支持新老变量名)
    has_key = any(
        os.environ.get(k)
        for k in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "XAI_API_KEY")
    )
    if not has_key:
        st.error("⚠️ 未配置 LLM API Key")
        st.markdown(
            "请在项目根目录的 `.env` 文件中配置:\n"
            "```\n"
            "LLM_API_KEY=sk-xxxxxxxxx\n"
            "LLM_BASE_URL=https://api.deepseek.com/v1\n"
            "LLM_MODEL=deepseek-chat\n"
            "```"
        )
        st.stop()

    try:
        rag = get_rag_system()
    except Exception as e:
        st.error(f"初始化失败: {e}")
        st.stop()

    st.divider()
    st.subheader("📤 上传文档")
    uploaded_files = st.file_uploader(
        "支持 PDF / Word / Markdown / TXT",
        type=["pdf", "docx", "md", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("开始入库", type="primary", use_container_width=True):
        progress = st.progress(0, text="准备中...")
        total = len(uploaded_files)
        for i, f in enumerate(uploaded_files):
            progress.progress((i + 0.5) / total, text=f"正在处理 {f.name} ...")
            # 写入临时文件
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(f.name).suffix, prefix="rag_"
            ) as tmp:
                tmp.write(f.getbuffer())
                tmp_path = tmp.name
            try:
                # 用真实文件名作为 source,而不是临时文件名
                count = rag.add_document(tmp_path)
                # 重命名 source(简单做法:覆盖 metadata)
                # 为简化代码,我们直接用上传时的文件名
                # 实际上 add_document 会用 tmp 文件名,这里我们重命名 collection 中的 source
                all_data = rag.collection.get(where={"source": Path(tmp_path).name})
                if all_data["ids"]:
                    new_metadatas = [
                        {**m, "source": f.name} for m in all_data["metadatas"]
                    ]
                    rag.collection.update(ids=all_data["ids"], metadatas=new_metadatas)
                rag._rebuild_bm25_index()
                st.success(f"✓ {f.name}:切分为 {count} 个片段")
            except Exception as e:
                st.error(f"× {f.name}:{e}")
            finally:
                os.unlink(tmp_path)
            progress.progress((i + 1) / total)
        progress.empty()

    st.divider()
    st.subheader("📋 已入库文档")
    docs = rag.list_documents()
    if not docs:
        st.info("还没有上传任何文档")
    else:
        for source, count in docs:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"📄 **{source}**  \n`{count} 个片段`")
            with col2:
                if st.button("🗑️", key=f"del_{source}", help="删除"):
                    rag.delete_document(source)
                    st.rerun()

    st.divider()
    if st.button("⚠️ 清空知识库", use_container_width=True):
        rag.reset()
        st.rerun()


# ==================== 主区域:问答 ====================

st.title("📚 企业知识库智能问答")
st.caption("基于 DeepSeek + BGE 中文向量 + ChromaDB + 混合检索(向量 + BM25)")

# 会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []

# 历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"📎 引用来源({len(msg['citations'])} 个片段)"):
                for c in msg["citations"]:
                    st.markdown(f"**[{c['source']}:片段{c['index']}]**")
                    st.markdown(f"> {c['text']}...")
        if msg.get("meta"):
            st.caption(msg["meta"])

# 输入框
if user_input := st.chat_input("请输入您的问题..."):
    if not docs:
        st.warning("请先在左侧上传文档!")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("正在检索并生成答案..."):
            result = rag.answer(user_input)

        st.markdown(result["answer"])

        if result.get("citations"):
            with st.expander(f"📎 引用来源({len(result['citations'])} 个片段)"):
                for c in result["citations"]:
                    st.markdown(f"**[{c['source']}:片段{c['index']}]**")
                    st.markdown(f"> {c['text']}...")

        meta = (
            f"⏱️ 耗时 {result['latency']}s  |  "
            f"Tokens: 输入 {result['tokens']['prompt']} / 输出 {result['tokens']['completion']}"
        )
        st.caption(meta)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "citations": result.get("citations", []),
            "meta": meta,
        })

# ==================== 底部:演示提示 ====================

if not st.session_state.messages and docs:
    st.info("💡 试试问:\n- 公司加班政策是什么?\n- 出差报销标准如何?\n- 员工年假天数")
