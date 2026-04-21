import time
import streamlit as st
from rag.knowledge_base import KnowledgeBaseService

st.set_page_config(page_title="知识库管理", page_icon="📂")
st.title("📂 知识库管理")
st.caption("上传你自己的学习笔记或文档，加入知识库后助手就能回答相关问题")
st.divider()

if "kb_service" not in st.session_state:
    st.session_state["kb_service"] = KnowledgeBaseService()

uploaded_file = st.file_uploader(
    "上传 TXT 文件",
    type=["txt"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    file_name = uploaded_file.name
    file_size = uploaded_file.size / 1024

    st.subheader(f"文件名：{file_name}")
    st.write(f"大小：{file_size:.2f} KB")

    text = uploaded_file.getvalue().decode("utf-8")

    with st.spinner("正在写入知识库..."):
        time.sleep(0.5)
        result = st.session_state["kb_service"].upload_by_str(text, file_name)

    if "成功" in result:
        st.success(result)
    else:
        st.info(result)