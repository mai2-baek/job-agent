"""
RAG 检索工具：核心合并点
将 RAG 检索能力包装成 Agent 可以调用的 @tool
"""
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool
from rag.vector_store import VectorStoreService
from utils.config import rag_conf, prompts_conf, load_prompt_text
from utils.logger import logger
from langchain_community.chat_models.tongyi import ChatTongyi

# 模块级初始化，避免每次调用重复创建
_vs = VectorStoreService()
_retriever = _vs.get_retriever()
_model = ChatTongyi(model=rag_conf["chat_model_name"])
_rag_prompt_text = load_prompt_text(prompts_conf["rag_prompt_path"])
_rag_prompt = ChatPromptTemplate.from_messages([
    ("system", _rag_prompt_text),
])
_chain = _rag_prompt | _model | StrOutputParser()


def _format_docs(docs: list[Document]) -> str:
    if not docs:
        return "知识库中未找到相关内容"
    result = ""
    for i, doc in enumerate(docs, 1):
        result += f"【参考{i}】{doc.page_content}\n来源：{doc.metadata.get('source', '未知')}\n\n"
    return result.strip()


@tool
def search_knowledge_base(query: str) -> str:
    """
    在 LangChain 学习知识库中检索相关内容并生成回答。
    当用户询问 LangChain 概念、用法、RAG、Agent、报错解决方案、
    Python 工程化等学习相关问题时，使用此工具。
    输入用户的问题或关键词。
    """
    try:
        docs = _retriever.invoke(query)
        context = _format_docs(docs)
        logger.info(f"[RAG检索] query={query}, 检索到{len(docs)}条")
        result = _chain.invoke({"context": context, "input": query})
        return result
    except Exception as e:
        logger.error(f"[RAG检索] 失败: {e}", exc_info=True)
        return f"检索时发生错误：{str(e)}"


if __name__ == '__main__':
    res = search_knowledge_base.invoke("LCEL管道符怎么用")
    print(res)