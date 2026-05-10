"""知识库索引器 - 从 knowledge_base/ 加载文档并索引到向量数据库"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.vector_store import vector_store
from src.utils.config_loader import config
from src.utils.logger import logger


class KnowledgeIndexer:
    """知识库索引器：读取文档 → 分块 → 向量化 → 写入ChromaDB"""

    def __init__(self):
        self._chunk_size = config.get("rag.chunk_size", 500)
        self._chunk_overlap = config.get("rag.chunk_overlap", 50)
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=["\n\n", "\n", "。", "；", "，", " ", ""],
        )
        self._kb_dir = Path(config.get("paths.knowledge_base", "knowledge_base"))
        if not self._kb_dir.is_absolute():
            self._kb_dir = project_root / self._kb_dir

    def index(self, contract_type: str) -> int:
        """
        索引指定合同类型的知识文档到向量库

        会同时加载 common/ 公共目录和 {contract_type}/ 专属目录的文档。
        重新索引时先删除旧 collection 再创建，避免残留数据。

        Args:
            contract_type: 合同类型 (labor/sales/lease/service)

        Returns:
            索引的 chunk 数量
        """
        # 加载文档：公共 + 专属
        documents = self._load_documents("common")
        documents += self._load_documents(contract_type)

        if not documents:
            logger.warning(f"合同类型 {contract_type} 无知识文档，跳过索引")
            return 0

        logger.info(f"加载 {contract_type} 知识文档: {len(documents)}个 (含common公共文档)")

        # 分块
        chunks = self._text_splitter.split_documents(documents)
        logger.info(f"分块完成: {len(documents)}个文档 → {len(chunks)}个chunk")

        # 删除旧 collection 再创建（避免残留）
        try:
            vector_store.delete_collection(contract_type)
            logger.info(f"已删除旧collection: contract_{contract_type}")
        except Exception:
            pass  # collection 不存在时忽略

        # 获取新 collection
        collection = vector_store.get_or_create_collection(contract_type)

        # 生成向量并写入（逐批发送，避免超出Ollama上下文长度）
        embeddings = vector_store.embeddings
        batch_size = 5
        all_ids = [f"{contract_type}_{i}" for i in range(len(chunks))]
        all_texts = [chunk.page_content for chunk in chunks]
        all_metadatas = [chunk.metadata for chunk in chunks]

        for start in range(0, len(chunks), batch_size):
            end = min(start + batch_size, len(chunks))
            batch_ids = all_ids[start:end]
            batch_texts = all_texts[start:end]
            batch_metadatas = all_metadatas[start:end]

            # 尝试批量嵌入，失败则逐个嵌入
            try:
                vectors = embeddings.embed_documents(batch_texts)
            except Exception:
                vectors = [embeddings.embed_query(t) for t in batch_texts]

            collection.upsert(
                ids=batch_ids,
                embeddings=vectors,
                documents=batch_texts,
                metadatas=batch_metadatas,
            )
            logger.info(f"索引进度: {end}/{len(chunks)}")

        logger.info(f"索引完成: contract_{contract_type}, {len(chunks)}个chunk")
        return len(chunks)

    def index_all(self) -> dict[str, int]:
        """索引所有合同类型的知识文档"""
        results = {}
        for contract_type in ["labor", "sales", "lease", "service"]:
            results[contract_type] = self.index(contract_type)
        return results

    # 支持的文件类型及对应读取函数
    _TEXT_EXTS = {".txt", ".md", ".yaml", ".yml"}
    _DOCX_EXTS = {".docx"}
    _PDF_EXTS = {".pdf"}

    def _load_documents(self, directory_name: str) -> list[Document]:
        """加载指定目录的知识文档"""
        kb_path = self._kb_dir / directory_name
        if not kb_path.exists():
            return []

        documents = []
        for file_path in kb_path.rglob("*"):
            if not file_path.is_file():
                continue
            try:
                text = self._read_file(file_path)
                if not text:
                    continue
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": str(file_path),
                        "contract_type": directory_name,
                        "file_name": file_path.name,
                    },
                )
                documents.append(doc)
            except Exception as e:
                logger.error(f"读取文件失败 {file_path}: {e}")

        if documents:
            logger.info(f"加载 {directory_name} 知识文档: {len(documents)}个")
        return documents

    def _read_file(self, file_path: Path) -> str:
        """根据文件类型读取文本内容"""
        ext = file_path.suffix.lower()
        if ext in self._TEXT_EXTS:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        elif ext in self._DOCX_EXTS:
            return self._read_docx(file_path)
        elif ext in self._PDF_EXTS:
            return self._read_pdf(file_path)
        return ""

    @staticmethod
    def _read_docx(file_path: Path) -> str:
        """读取docx文件"""
        from docx import Document as DocxDocument
        doc = DocxDocument(str(file_path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    @staticmethod
    def _read_pdf(file_path: Path) -> str:
        """读取pdf文件（优先用 deepdoc，不可用时回退到 pdfplumber）"""
        # 尝试 deepdoc（如果配置了可用）
        try:
            ragflow_path = config.get("parser.deepdoc.ragflow_path", "")
            if ragflow_path and Path(ragflow_path).exists():
                import sys
                if ragflow_path not in sys.path:
                    sys.path.insert(0, ragflow_path)
                from deepdoc.parser import PdfParser as RfPdfParser
                chunks = RfPdfParser()(str(file_path))
                return "\n\n".join(c.get("text", "") for c in chunks if c.get("text"))
        except Exception:
            pass

        # 回退 pdfplumber
        import pdfplumber
        texts = []
        with pdfplumber.open(str(file_path)) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    texts.append(text)
        return "\n".join(texts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="知识库索引工具")
    parser.add_argument(
        "--type", "-t",
        choices=["labor", "sales", "lease", "service"],
        help="合同类型",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="索引全部合同类型",
    )
    args = parser.parse_args()

    if not args.type and not args.all:
        parser.print_help()
        sys.exit(1)

    config.load(str(project_root / "config" / "settings.yaml"))
    idx = KnowledgeIndexer()

    if args.all:
        results = idx.index_all()
        total = 0
        for ct, count in results.items():
            print(f"  {ct}: {count}个chunk")
            total += count
        print(f"\n全部索引完成: 共{total}个chunk")
    else:
        count = idx.index(args.type)
        print(f"索引完成: {args.type}, {count}个chunk")
