# 科研助手智能体

基于 LangChain/LangGraph 的科研辅助智能体，提供学术文献检索、科研概念解释、研究方向建议、代码模板生成等功能。

## 功能特性

- **学术文献检索** - 支持本地知识库检索和 arXiv 论文搜索
- **科研概念解释** - 基于知识库的专业概念解释
- **研究方向建议** - 根据研究领域和兴趣提供方向建议
- **代码模板生成** - 生成 PyTorch、TensorFlow 等深度学习代码模板
- **数据可视化** - 生成 matplotlib/plotly 可视化代码
- **文献综述生成** - 结构化整理和分析领域文献

## 项目结构

```
.
├── agent/                      # 智能体核心
│   ├── react_agent.py          # ReAct 模式智能体
│   └── tools/
│       ├── agent_tools.py      # 工具定义
│       └── middleware.py       # 中间件
├── app.py                      # Streamlit Web 界面
├── config/                     # 配置文件
│   ├── agent.yml
│   ├── chroma.yml
│   ├── prompts.yml
│   └── rag.yml
├── data/                       # 数据目录
│   └── knowledge_base/         # 本地知识库
│       ├── papers/             # 论文 PDF
│       ├── notes/              # 笔记
│       └── structured/         # 结构化知识
├── model/                      # 模型工厂
│   └── factory.py             # ChatModel 和 Embeddings 工厂
├── prompts/                    # 提示词模板
│   ├── main_prompt.txt
│   ├── rag_summarize.txt
│   ├── research_direction_prompt.txt
│   ├── literature_review_prompt.txt
│   └── code_generation_prompt.txt
├── rag/                        # RAG 服务
│   ├── rag_service.py          # 检索总结服务
│   ├── vector_store.py         # 向量存储服务
│   └── update_knowledge_base.py # 知识库更新脚本
└── utils/                      # 工具模块
    ├── config_handler.py
    ├── file_handler.py
    ├── logger_handler.py
    ├── path_tool.py
    └── prompt_loader.py
```

## 快速开始

### 1. 安装依赖

```bash
pip install langchain langchain-core langchain-community
pip install langchain-chroma
pip install dashscope
pip install streamlit
pip install requests
```

### 2. 配置

修改 `config/rag.yml` 中的模型配置：

```yaml
chat_model_name: qwen3-max
embedding_model_name: text-embedding-v4
```

### 3. 更新知识库（可选）

```bash
# 从本地文件更新
python -m rag.update_knowledge_base local

# 从 arXiv 搜索添加
python -m rag.update_knowledge_base arxiv "transformer attention" 10
```

### 4. 启动应用

```bash
streamlit run app.py
```

## 工具集

| 工具 | 描述 |
|------|------|
| `rag_summarize` | 检索本地知识库中的学术文献 |
| `search_arxiv` | 搜索 arXiv 论文数据库 |
| `explain_concept` | 解释科研概念 |
| `suggest_research_direction` | 提供研究方向建议 |
| `generate_code_template` | 生成深度学习代码模板 |
| `generate_visualization` | 生成数据可视化代码 |
| `write_literature_review` | 生成文献综述 |

## 配置说明

### Chroma 向量库配置 (`config/chroma.yml`)

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `collection_name` | 集合名称 | research_assistant |
| `persist_directory` | 持久化目录 | chroma_db_research |
| `chunk_size` | 文本分块大小 | 500 |
| `chunk_overlap` | 分块重叠大小 | 50 |
| `k` | 检索返回数量 | 5 |

### 提示词配置 (`config/prompts.yml`)

```yaml
main_prompt_path: prompts/main_prompt.txt
rag_summarize_prompt_path: prompts/rag_summarize.txt
report_prompt_path: prompts/research_direction_prompt.txt
literature_review_prompt_path: prompts/literature_review_prompt.txt
code_generation_prompt_path: prompts/code_generation_prompt.txt
```

## 使用示例

```
问：解释一下什么是注意力机制
答：【问题回答】注意力机制是一种让模型能够自动学习...

问：搜索一下 BERT 相关的论文
答：找到 5 篇相关论文...

问：给我一个图像分类的 PyTorch 代码模板
答：【代码模板】...
```

## 日志

日志文件位于 `logs/` 目录下，按日期自动生成。