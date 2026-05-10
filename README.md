# 合同审查助手 v2

基于 LLM + RAG 的智能合同审查系统，支持多类型合同的自动审查。

## v2 新特性

- **混合检索**：BM25（关键词）+ 向量（语义）+ RRF 融合，替代纯向量检索
- **重排序**：BGE-Reranker cross-encoder 精排，bi-encoder 粗排后二次筛选
- **PDF 解析增强**：版面感知 + 表格提取 + 坐标排序，可选配 RAGFlow deepdoc 深度学习模型
- **更大分块**：chunk 从 200 → 800 字，适配 bge-m3 的 8192 token 上下文

## 功能

- **多格式解析**：支持 TXT / DOCX / PDF（含 OCR 降级）
- **多维度审查**：逻辑漏洞、规则违规、内容完整性、通过判断
- **RAG 增强**：混合检索（BM25 + 向量）→ RRF 融合 → BGE-Reranker 重排序
- **意图路由**：自动识别合同类型
- **并行审查**：多个审查维度异步并行执行
- **幻觉过滤**：过滤无依据的审查结果
- **Web 界面**：基于 Streamlit 的可视化操作

## 检索架构

```
合同文本
  → 多路查询生成（3 段）
  → [BM25 关键词 top20] + [向量语义 top10]    ← 粗排（bi-encoder）
  → RRF 融合去重，取 top15
  → BGE-Reranker cross-encoder 精排           ← 精排
  → top5 结果送给 reviewer
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 拉取 embedding 模型（二选一）
ollama pull bge-m3           # 推荐：BAAI 多语言，8192 token 上下文
ollama pull mxbai-embed-large # 备选：轻量

# 配置 API Key
cp config/settings.example.yaml config/settings.yaml
# 编辑 config/settings.yaml，填入你的 API Key

# 构建知识库索引
python -m indexer -t labor

# 启动 Web 界面
streamlit run app/app.py

# 或使用 CLI
python main.py review contract.docx -t labor
```

## 项目结构

```
├── app/                    # Streamlit 前端
├── src/
│   ├── parsers/            # 文件解析器（含 deepdoc）
│   ├── llm/                # LLM 模型 & Chain
│   ├── rag/                # 向量检索 + 混合检索 + 重排序
│   ├── reviewers/          # 审查器
│   ├── annotators/         # 结果标注
│   ├── pipeline/           # 主流程编排
│   └── utils/              # 工具
├── indexer/                # 知识库索引
├── config/                 # 配置 & Prompt
├── knowledge_base/         # 法规文档
└── data/                   # 数据 & 输出
```
