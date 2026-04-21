"""
配置加载器：统一从 config/ 目录读取 YAML 配置
合并了 agent 项目的多文件配置 + RAG 项目的扁平配置风格
"""
import yaml
from utils.path import get_abs_path
from dotenv import load_dotenv
load_dotenv()

def _load(path: str) -> dict:
    with open(get_abs_path(path), "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_prompt_text(path: str) -> str:
    """直接读取提示词文本文件"""
    with open(get_abs_path(path), "r", encoding="utf-8") as f:
        return f.read()


# 各模块配置，直接在模块级加载，其他文件 import 即用
chroma_conf = _load("config/chroma.yml")
rag_conf    = _load("config/rag.yml")
agent_conf  = _load("config/agent.yml")
prompts_conf = _load("config/prompts.yml")


if __name__ == '__main__':
    print("chroma:", chroma_conf)
    print("rag:", rag_conf)
    print("agent:", agent_conf)
