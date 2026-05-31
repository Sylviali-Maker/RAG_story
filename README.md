# RAG_story — 金庸小说 RAG 知识库问答系统

基于 RAG（检索增强生成）架构的个人知识库问答系统，以金庸小说《射雕英雄传》为知识源，实现从文本加载、向量化、检索到智能问答的完整流程。

## 项目特色

- **完整 RAG 链路**：离线知识库构建 + 在线检索问答，端到端实现
- **中文优化**：采用 bge-m3 向量模型 + bge-reranker-v2-m3 重排模型，针对中文场景优化
- **父子块架构**：父块保留完整上下文，子块用于精细检索，兼顾语义粒度和上下文完整性
- **三级评估体系**：检索层（召回率/精确率）、生成层（准确性/幻觉检测）、匹配度（相关性/冗余度）
- **本地轻量部署**：基于 Milvus Lite 本地向量数据库，无需 Docker，开箱即用

## 系统架构

```
离线知识库构建                          在线查询流程
┌──────────────┐                    ┌──────────────────┐
│  TXT 小说文件  │                    │    用户 Query     │
└──────┬───────┘                    └────────┬─────────┘
       │                                     │
       ▼                                     ▼
┌──────────────┐                    ┌──────────────────┐
│  章节解析器   │ 第N回 → 父块        │  bge-m3 向量化    │
└──────┬───────┘                    └────────┬─────────┘
       │                                     │
       ▼                                     ▼
┌──────────────┐                    ┌──────────────────┐
│  文本分块器   │ 父块 → 子块(600字)  │  Milvus 向量检索  │ Top-5 子块
└──────┬───────┘                    └────────┬─────────┘
       │                                     │
       ▼                                     ▼
┌──────────────┐                    ┌──────────────────┐
│  bge-m3 向量化 │ 子块 → 1024维向量  │ bge-reranker 重排 │ Top-2 子块
└──────┬───────┘                    └────────┬─────────┘
       │                                     │
       ▼                                     ▼
┌──────────────┐                    ┌──────────────────┐
│  Milvus 入库   │                    │ 查 parent_map     │ 去重 → 父块全文
└──────────────┘                    └────────┬─────────┘
                                             │
                                             ▼
                                    ┌──────────────────┐
                                    │  百炼 LLM 生成    │ qwen-max
                                    └────────┬─────────┘
                                             │
                                             ▼
                                    ┌──────────────────┐
                                    │   返回回答+引用    │
                                    └──────────────────┘
```

## 技术栈

| 组件 | 技术选型 | 说明 |
|------|----------|------|
| 向量模型 | bge-m3 | 1024 维，中英双语，8bit 量化 |
| 重排模型 | bge-reranker-v2-m3 | 568M 参数，中文 rerank 首选 |
| 向量数据库 | Milvus Lite | 本地文件数据库，无需 Docker |
| LLM | 百炼 qwen-max | 阿里云通义千问，OpenAI 兼容 API |
| Python 框架 | FlagEmbedding, PyMilvus | 模型加载与向量操作 |

## 项目结构

```
RAG_PERSONAL/
├── rag_personal/               # 核心代码包
│   ├── loader/                 # 数据加载模块
│   │   ├── models.py           #   数据模型 (Book/ParentChunk/ChildChunk)
│   │   ├── chapter_parser.py   #   章回解析器 (第N回 → 父块)
│   │   ├── text_chunker.py     #   文本分块器 (段落→句子→合并→重叠)
│   │   └── document_loader.py  #   文档加载器 (TXT→章节→父子块)
│   ├── embedder/               # 向量化模块
│   │   └── embedder.py         #   bge-m3 批量向量编码
│   ├── milvus_lite/            # 向量存储模块
│   │   ├── store.py            #   集合管理/索引/插入/检索
│   │   └── mydb.db/            #   Milvus Lite 本地数据库
│   └── logger.py               # 日志模块
├── retrieve/                   # 在线查询模块
│   ├── pipeline.py             #   检索流水线 (向量化→检索→Rerank→查父块)
│   ├── reranker.py             #   Rerank 重排模型
│   ├── llm.py                  #   百炼 API 调用
│   └── __init__.py             #   query_rag() 一站式入口
├── evaluation/                 # RAG 评估系统
│   ├── retrieval_eval.py       #   检索层评估 (召回率/精确率/F1)
│   ├── generation_eval.py      #   生成层评估 (准确性/完整性/幻觉检测)
│   ├── match_eval.py           #   匹配度评估 (相关性/冗余度/简洁度)
│   ├── runner.py               #   三层评估串联运行器
│   └── eval_dataset.json       #   评估数据集
├── scripts/                    # 工具脚本
│   ├── import_to_milvus.py     #   导入小说到 Milvus
│   ├── generate_parent_map.py  #   生成父块映射 JSON
│   ├── chat.py                 #   命令行问答入口
│   └── run_eval.py             #   运行评估
├── parent_map.json             # 父块映射 (parent_id → 章节全文)
├── config.json                 # API 配置 (已 gitignore)
├── requirements.txt            # Python 依赖
└── CLAUDE.md                   # 项目协作规范
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

```bash
# Embedding 模型
modelscope download --model BAAI/bge-m3 --local_dir models/BAAI/bge-m3

# Rerank 模型
modelscope download --model BAAI/bge-reranker-v2-m3 --local_dir models/BAAI/bge-reranker-v2-m3
```

### 3. 配置 API

创建 `config.json`：

```json
{
  "bailian_api_key": "你的百炼 API Key",
  "bailian_model": "qwen-max",
  "bailian_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
}
```

### 4. 导入知识库

```bash
python scripts/import_to_milvus.py "你的小说.txt"
python scripts/generate_parent_map.py "你的小说.txt"
```

### 5. 开始问答

```bash
python scripts/chat.py
```

### 6. 运行评估

```bash
# 完整评估（三层全做）
python scripts/run_eval.py

# 仅检索层评估（快速）
python scripts/run_eval.py --skip-generation --skip-match
```

## 当前数据

| 指标 | 数值 |
|------|------|
| 知识源 | 《射雕英雄传》 |
| 章节数 | 40 回 |
| 子块数 | 1957 个 |
| 向量维度 | 1024 维 |
| 索引类型 | IVF_FLAT, COSINE |

## 评估体系

| 层级 | 维度 | 方法 | 评分 |
|------|------|------|------|
| 检索层 | 召回率、精确率、F1 | 检索结果 vs 标准答案 | 0-1 |
| 生成层 | 准确性 | LLM 评判 vs 参考内容 | 1-5 |
| | 完整性 | LLM 评判 vs 参考内容 | 1-5 |
| | 逻辑通顺度 | LLM 评判 | 1-5 |
| | 幻觉检测 | LLM 评判 vs 参考内容 | 1-5 |
| 匹配度 | 相关性 | LLM 评判 vs 用户问题 | 1-5 |
| | 冗余度 | LLM 评判 | 1-5 |
| | 简洁度 | LLM 评判 | 1-5 |

## 开发记录

详见 [Task progress.txt](Task progress.txt) 和 [bug_correction.txt](bug_correction.txt)。

## License

MIT
