"""
FastAPI 服务：将 ReactAgent 暴露为 HTTP 接口，供 Dify 调用
启动命令：uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from agent.react_agent import ReactAgent
from rag.vector_store import VectorStoreService
from utils.logger import logger

app = FastAPI(title="LangChain 学习助手 API")

# 启动时加载知识库
@app.on_event("startup")
async def startup():
    vs = VectorStoreService()
    vs.load_documents()
    app.state.agent = ReactAgent()
    logger.info("[API] 服务启动，知识库加载完成")


class QueryRequest(BaseModel):
    query: str
    session_id: str = "dify_default"


class QueryResponse(BaseModel):
    result: str
    session_id: str


@app.post("/chat", response_model=QueryResponse)
async def chat(req: QueryRequest):
    """
    同步问答接口，Dify HTTP节点调用此接口
    """
    logger.info(f"[API] 收到请求: query={req.query}, session_id={req.session_id}")
    result = app.state.agent.execute(req.query, req.session_id)
    return QueryResponse(result=result, session_id=req.session_id)


@app.get("/health")
async def health():
    """健康检查，确认服务是否正常运行"""
    return {"status": "ok"}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)