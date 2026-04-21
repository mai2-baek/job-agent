 📚 LangChain 学习助手

> 用 LangChain 本身构建的 LangChain 学习问答助手——用你学到的技术解决你学习中遇到的问题。

 项目简介

在学习 LangChain 的过程中，文档分散、报错难排查是最常见的痛点。本项目基于 **RAG + LCEL Chain + 多轮对话记忆**，构建了一个能回答 LangChain 学习问题、生成练习题的智能助手，同时对接 **Dify** 实现可视化工作流交互。

 技术栈

| 技术 | 用途 |
|------|------|
| LangChain | LCEL Chain 编排、RAG 流程 |
| ChromaDB | 向量数据库，本地持久化存储 |
| 通义千问 | 对话模型（qwen-plus） |
| text-embedding-v3 | 文本向量化 |
| Streamlit | 对话 Web 界面 |
| FastAPI | HTTP 接口，供 Dify 调用 |
| Dify | 可视化工作流编排 |

 项目架构

```
job-agent/
├── agent/
│   ├── react_agent.py        # 核心：LCEL Chain + 多轮对话记忆
│   └── tools/
│       ├── rag_tool.py       # RAG 检索工具（@tool 封装）
│       └── quiz_tool.py      # 练习题生成工具
├── rag/
│   ├── vector_store.py       # 向量库：批量加载 + 动态上传
│   └── knowledge_base.py     # 知识库管理：MD5去重入库
├── api/
│   └── main.py               # FastAPI 服务，供 Dify 调用
├── utils/
│   ├── config.py             # 统一配置加载
│   ├── file.py               # 文件处理 + MD5 工具
│   ├── logger.py             # 日志管理
│   └── path.py               # 统一路径工具
├── config/                   # YAML 配置文件
├── prompts/                  # 提示词文本
├── data/                     # 内置知识库（5个主题）
├── app.py                    # Streamlit 主界面
└── app_uploader.py           # 知识库上传页面
```

 核心功能

**知识库问答**：内置 5 个主题的 LangChain 学习知识库，覆盖核心概念、RAG 原理、Agent 开发、常见报错、Python 工程化，用自然语言提问即可获得准确回答。

**动态知识库扩展**：通过上传页面上传自己的 TXT 学习笔记，实时向量化入库，助手立即能回答相关内容，MD5 去重避免重复入库。

**练习题生成**：告诉助手"考考我 LCEL"或"出几道 RAG 的题"，自动生成由浅入深的练习题并附参考答案。

**多轮对话记忆**：对话历史持久化到本地 JSON 文件，支持追问和上下文理解。

**Dify 工作流对接**：FastAPI 服务暴露 `/chat` 接口，Dify 通过 HTTP 节点调用 LangChain 后端，实现可视化工作流编排。

 快速开始

 1. 克隆项目

```bash
git clone https://github.com/你的用户名/job-agent.git
cd job-agent
```

 2. 安装依赖

```bash
conda create -n job-agent python=3.11
conda activate job-agent
pip install -r requirements.txt
```

 3. 配置 API Key

复制 `.env.example` 为 `.env`，填入阿里云 DashScope API Key：

```bash
cp .env.example .env
```

```
DASHSCOPE_API_KEY=your_api_key_here
```

> 前往 [阿里云百炼平台](https://bailian.console.aliyun.com/) 获取 API Key

 4. 启动对话界面

```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501`，首次启动会自动加载知识库。

 5. 启动知识库上传页面（可选）

```bash
streamlit run app_uploader.py --server.port 8502
```

 6. 启动 FastAPI 服务（Dify 对接用）

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

健康检查：`http://localhost:8000/health`

API 文档：`http://localhost:8000/docs`

 内置知识库

| 文件 | 内容 |
|------|------|
| `langchain_core_concepts.txt` | LCEL、Prompt、OutputParser 等核心概念 |
| `langchain_rag_interview.txt` | RAG 原理、ChromaDB、向量检索 |
| `langchain_agent_guide.txt` | ReAct Agent、Tool 开发、调试技巧 |
| `langchain_errors.txt` | 11 个常见报错及解决方案 |
| `python_engineering.txt` | 装饰器、异步、Pydantic、Git 工程化基础 |

 架构设计说明

本项目融合了两个独立项目的核心能力：

- **RAG 项目**贡献了动态上传入库（`knowledge_base.py`）、字符串级 MD5 去重、对话历史持久化（`FileChatMessageHistory`）
- **Agent 项目**贡献了 LCEL Chain 编排、流式输出、工程化配置管理

在此基础上新增了 FastAPI 层对接 Dify，形成"**Dify 可视化编排 + LangChain 引擎**"的双层架构。

 配置说明

所有参数通过 `config/` 目录下的 YAML 文件管理，无需修改代码：

```yaml
 config/rag.yml
chat_model_name: "qwen-plus"      # 换模型只改这里
embedding_model_name: "text-embedding-v3"

 config/chroma.yml
chunk_size: 300                    # 文本分块大小
k: 3                               # 检索返回文档数
```

 注意事项

- `.env` 文件已加入 `.gitignore`，API Key 不会提交到仓库
- 首次运行会自动创建 `chroma_db/` 和 `chat_history/` 目录
- 知识库数据在 `data/` 目录，可自由增删 txt 文件
