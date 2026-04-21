"""
文件处理工具：合并 agent 项目的文件读取 + RAG 项目的字符串MD5能力
"""
import os
import hashlib
from utils.logger import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


# ───────── MD5 相关 ─────────

def get_file_md5(filepath: str) -> str | None:
    """计算文件内容的MD5（基于文件内容，用于离线文件去重）"""
    if not os.path.exists(filepath):
        logger.error(f"[MD5] 文件不存在: {filepath}")
        return None
    if not os.path.isfile(filepath):
        logger.error(f"[MD5] 路径不是文件: {filepath}")
        return None

    md5_obj = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(4096):
                md5_obj.update(chunk)
        return md5_obj.hexdigest()
    except Exception as e:
        logger.error(f"[MD5] 计算失败 {filepath}: {e}")
        return None


def get_string_md5(text: str, encoding: str = "utf-8") -> str:
    """计算字符串内容的MD5（用于动态上传文本去重，来自RAG项目）"""
    md5_obj = hashlib.md5()
    md5_obj.update(text.encode(encoding))
    return md5_obj.hexdigest()


# ───────── 文件列表 ─────────

def listdir_with_allowed_type(path: str, allowed_types: tuple) -> tuple:
    """返回目录下指定后缀的文件路径列表"""
    if not os.path.isdir(path):
        logger.error(f"[listdir] 路径不是文件夹: {path}")
        return ()

    files = []
    for f in os.listdir(path):
        if f.endswith(allowed_types):
            files.append(os.path.join(path, f))
    return tuple(files)


# ───────── 文档加载 ─────────

def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    return PyPDFLoader(filepath, passwd).load()


def txt_loader(filepath: str) -> list[Document]:
    return TextLoader(filepath, encoding="utf-8").load()
