"""Word文档解析器"""

from src.parsers.base import BaseParser, ParseResult


class DocxParser(BaseParser):
    """Word文档解析器"""

    def parse(self, file_path: str) -> ParseResult:
        from docx import Document

        doc = Document(file_path)

        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        # 提取表格内容
        tables_text = []
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    tables_text.append(row_text)

        full_text = "\n".join(paragraphs)
        if tables_text:
            full_text += "\n\n--- 表格内容 ---\n" + "\n".join(tables_text)

        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type="docx",
            pages=[full_text],
            metadata={"paragraph_count": len(paragraphs), "table_count": len(doc.tables)},
            parse_method="direct",
        )

    def supported_extensions(self) -> list[str]:
        return [".docx"]
