"""
ReactAgent：基于 LCEL Chain + RunnableWithMessageHistory
沿用 RAG 项目的写法，对话历史用 FileChatMessageHistory 持久化到本地
"""
import os
import json
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from langchain_community.chat_models.tongyi import ChatTongyi

from rag.vector_store import VectorStoreService
from utils.config import rag_conf, prompts_conf, load_prompt_text
from utils.path import get_abs_path
from utils.logger import logger

HISTORY_DIR = get_abs_path(rag_conf["history_dir"])
os.makedirs(HISTORY_DIR, exist_ok=True)


class FileChatMessageHistory(BaseChatMessageHistory):
    """对话历史持久化到本地 JSON，来自 RAG 项目的 file_history_store.py"""

    def __init__(self, file_path: str):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

    def add_message(self, message: BaseMessage) -> None:
        all_messages = list(self.messages)
        all_messages.append(message)
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump([message_to_dict(m) for m in all_messages], f, ensure_ascii=False, indent=2)

    def clear(self) -> None:
        if os.path.exists(self.file_path):
            os.remove(self.file_path)

    @property
    def messages(self) -> list[BaseMessage]:
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                return messages_from_dict(json.load(f))
        except FileNotFoundError:
            return []


def get_history(session_id: str) -> FileChatMessageHistory:
    path = os.path.join(HISTORY_DIR, f"{session_id}.json")
    return FileChatMessageHistory(path)


class ReactAgent:
    def __init__(self):
        self.vs = VectorStoreService()
        self.retriever = self.vs.get_retriever()
        self.model = ChatTongyi(model=rag_conf["chat_model_name"])
        self.chain = self._build_chain()

    def _format_docs(self, docs: list[Document]) -> str:
        if not docs:
            return "知识库中未找到相关内容"
        result = ""
        for i, doc in enumerate(docs, 1):
            result += f"【参考{i}】{doc.page_content}\n来源：{doc.metadata.get('source', '未知')}\n\n"
        return result.strip()

    def _build_chain(self):
        system_prompt = load_prompt_text(prompts_conf["system_prompt_path"])

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt + """

已检索到的知识库参考资料：
{context}

如果用户要求出题或练习，请直接根据主题生成3道由浅入深的练习题并附参考答案。
如果是知识问答，以参考资料为主回答，资料不足时结合自身知识补充。
"""),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ])

        def get_input(value: dict) -> str:
            return value["input"]

        def merge(value: dict) -> dict:
            return {
                "input":   value["input"]["input"],
                "context": value["context"],
                "history": value["input"]["history"],
            }

        chain = (
            {
                "input":   RunnablePassthrough(),
                "context": RunnableLambda(get_input) | self.retriever | self._format_docs,
            }
            | RunnableLambda(merge)
            | prompt
            | self.model
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _config(self, session_id: str) -> dict:
        return {"configurable": {"session_id": session_id}}

    def execute_stream(self, query: str, session_id: str = "default"):
        """流式输出，供 Streamlit write_stream 使用"""
        try:
            for chunk in self.chain.stream({"input": query}, self._config(session_id)):
                yield chunk
        except Exception as e:
            logger.error(f"[Agent] 流式执行失败: {e}", exc_info=True)
            yield f"抱歉，发生错误：{str(e)}"

    def execute(self, query: str, session_id: str = "default") -> str:
        """同步调用，供 FastAPI 使用"""
        try:
            return self.chain.invoke({"input": query}, self._config(session_id))
        except Exception as e:
            logger.error(f"[Agent] 执行失败: {e}", exc_info=True)
            return f"抱歉，发生错误：{str(e)}"


if __name__ == '__main__':
    agent = ReactAgent()
    res = agent.execute("LCEL的管道符是什么意思？")
    print(res)