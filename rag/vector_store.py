"""
向量库服务：合并 agent 项目的离线批量加载 + RAG 项目的动态检索能力
"""
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from utils.config import chroma_conf, rag_conf
from utils.path import get_abs_path
from utils.file import get_file_md5, txt_loader, pdf_loader, listdir_with_allowed_type
from utils.logger import logger
import os


class VectorStoreService:
    def __init__(self):
        os.makedirs(get_abs_path(chroma_conf["persist_directory"]), exist_ok=True)

        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=DashScopeEmbeddings(model=rag_conf["embedding_model_name"]),
            persist_directory=get_abs_path(chroma_conf["persist_directory"]),
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(
            search_kwargs={"k": chroma_conf["k"]}
        )

    # ───────── MD5 去重工具（来自 agent 项目）─────────

    def _md5_store_path(self) -> str:
        return get_abs_path(chroma_conf["md5_store"])

    def _check_md5(self, md5: str) -> bool:
        path = self._md5_store_path()
        if not os.path.exists(path):
            open(path, "w", encoding="utf-8").close()
            return False
        with open(path, "r", encoding="utf-8") as f:
            return any(line.strip() == md5 for line in f)

    def _save_md5(self, md5: str):
        with open(self._md5_store_path(), "a", encoding="utf-8") as f:
            f.write(md5 + "\n")

    # ───────── 离线批量加载（来自 agent 项目）─────────

    def load_documents(self):
        """
        启动时从 data/ 文件夹批量读取文件入库，MD5去重跳过已处理文件
        """
        allowed_paths = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_file_types"]),
        )

        for path in allowed_paths:
            md5 = get_file_md5(path)
            if not md5:
                continue

            if self._check_md5(md5):
                logger.info(f"[批量加载] 已存在，跳过: {path}")
                continue

            try:
                if path.endswith("txt"):
                    docs = txt_loader(path)
                elif path.endswith("pdf"):
                    docs = pdf_loader(path)
                else:
                    continue

                if not docs:
                    logger.warning(f"[批量加载] 无有效内容: {path}")
                    continue

                split_docs = self.splitter.split_documents(docs)
                self.vector_store.add_documents(split_docs)
                self._save_md5(md5)
                logger.info(f"[批量加载] 成功: {path}")

            except Exception as e:
                logger.error(f"[批量加载] 失败 {path}: {e}", exc_info=True)

    # ───────── 动态上传入库（来自 RAG 项目）─────────

    def add_texts(self, text: str, filename: str, md5: str) -> str:
        """
        将字符串内容向量化入库（由 KnowledgeBaseService 调用）
        md5 由调用方传入，避免重复计算
        """
        chunks = self.splitter.split_text(text)
        if not chunks:
            return "[跳过] 文本分割后无有效内容"

        from datetime import datetime
        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.vector_store.add_texts(
            chunks,
            metadatas=[metadata for _ in chunks],
        )
        self._save_md5(md5)
        return "[成功] 内容已载入向量库"


if __name__ == '__main__':
    vs = VectorStoreService()
    vs.load_documents()

    retriever = vs.get_retriever()
    res = retriever.invoke("LCEL是什么")
    for r in res:
        print(r.page_content)
        print("-" * 20)