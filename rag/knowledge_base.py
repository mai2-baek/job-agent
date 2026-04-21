"""
知识库动态上传服务：来自 RAG 项目，对接新的 VectorStoreService
负责接收用户上传的文本，去重后交给 VectorStoreService 入库
"""
from rag.vector_store import VectorStoreService
from utils.file import get_string_md5
from utils.logger import logger


class KnowledgeBaseService:
    def __init__(self):
        self.vs = VectorStoreService()

    def upload_by_str(self, text: str, filename: str) -> str:
        """
        接收字符串内容，MD5去重后入库
        对应 RAG 项目的 upload_by_str，接口保持一致
        """
        if not text or not text.strip():
            return "[跳过] 内容为空"

        md5 = get_string_md5(text)

        if self.vs._check_md5(md5):
            logger.info(f"[动态上传] 已存在，跳过: {filename}")
            return "[跳过] 内容已存在知识库中"

        result = self.vs.add_texts(text, filename, md5)
        logger.info(f"[动态上传] {filename}: {result}")
        return result


if __name__ == '__main__':
    service = KnowledgeBaseService()
    result = service.upload_by_str("LangChain是一个AI应用开发框架。", "test.txt")
    print(result)