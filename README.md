# 合同审查助手

基于 LLM + RAG 的智能合同审查系统，支持多类型合同的自动审查。

## 功能

- **多格式解析**：支持 TXT / DOCX / PDF（含 OCR 降级）
- **多维度审查**：逻辑漏洞、规则违规、内容完整性、通过判断
- **RAG 增强**：基于 ChromaDB 的法规知识库检索
- **意图路由**：自动识别合同类型
- **并行审查**：多个审查维度异步并行执行
- **幻觉过滤**：过滤无依据的审查结果
- **Web 界面**：基于 Streamlit 的可视化操作

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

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
├── app/              # Streamlit 前端
├── src/
│   ├── parsers/      # 文件解析器
│   ├── llm/          # LLM 模型 & Chain
│   ├── rag/          # 向量检索
│   ├── reviewers/    # 审查器
│   ├── annotators/   # 结果标注
│   ├── pipeline/     # 主流程编排
│   └── utils/        # 工具
├── indexer/          # 知识库索引
├── config/           # 配置 & Prompt
├── knowledge_base/   # 法规文档
└── data/             # 数据 & 输出
```
