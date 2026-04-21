"""
练习题生成工具：根据用户指定的 LangChain 主题生成练习题
"""
from langchain.tools import tool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config import rag_conf
from utils.logger import logger

_model = ChatTongyi(model=rag_conf["chat_model_name"])

_quiz_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个 LangChain 学习助手，负责出练习题帮助用户巩固知识。
根据用户指定的主题，生成 3 道由浅入深的练习题，格式如下：

【题目1】（基础）
题目内容

【题目2】（进阶）
题目内容

【题目3】（综合）
题目内容

每道题后附上简要参考答案。"""),
    ("human", "请针对以下主题出题：{topic}"),
])

_chain = _quiz_prompt | _model | StrOutputParser()


@tool
def generate_quiz(topic: str) -> str:
    """
    根据指定的 LangChain 学习主题生成练习题。
    当用户想要测试自己的掌握程度、需要练习题、
    或者说"出题"、"考考我"、"练习一下"时使用此工具。
    输入具体的主题，例如：RAG、LCEL、ReAct Agent、ChromaDB。
    """
    try:
        logger.info(f"[练习题生成] topic={topic}")
        result = _chain.invoke({"topic": topic})
        return result
    except Exception as e:
        logger.error(f"[练习题生成] 失败: {e}", exc_info=True)
        return f"生成练习题时发生错误：{str(e)}"


if __name__ == '__main__':
    res = generate_quiz.invoke("LCEL")
    print(res)