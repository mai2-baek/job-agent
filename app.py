import time
import streamlit as st
from agent.react_agent import ReactAgent
from rag.vector_store import VectorStoreService

st.set_page_config(page_title="LangChain 学习助手", page_icon="📚")
st.title("📚 LangChain 学习助手")
st.caption("基于 RAG + ReAct Agent，回答 LangChain 学习问题，支持出练习题")
st.divider()

# 初始化：只执行一次
if "agent" not in st.session_state:
    with st.spinner("正在加载知识库，首次启动稍慢..."):
        vs = VectorStoreService()
        vs.load_documents()         # 批量加载 data/ 目录知识库
        st.session_state["agent"] = ReactAgent()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "你好！我是 LangChain 学习助手。\n\n你可以问我：\n- LangChain 概念和用法\n- RAG、Agent、ChromaDB 等技术问题\n- 遇到的报错怎么解决\n- 让我出练习题考考你"}
    ]

# 渲染历史消息
for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

# 用户输入
prompt = st.chat_input("问我任何 LangChain 相关问题...")

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    response_chunks = []

    with st.spinner("思考中..."):
        res_stream = st.session_state["agent"].execute_stream(prompt)

        def capture(generator, cache):
            for chunk in generator:
                cache.append(chunk)
                for char in chunk:
                    time.sleep(0.01)
                    yield char

        st.chat_message("assistant").write_stream(capture(res_stream, response_chunks))

    full_response = "".join(response_chunks)
    st.session_state["messages"].append({"role": "assistant", "content": full_response})
    st.rerun()