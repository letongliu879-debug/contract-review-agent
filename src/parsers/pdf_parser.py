"""PDF解析器，含降级链路"""

from src.parsers.base import BaseParser, ParseResult
from src.utils.logger import logger


class PdfParser(BaseParser):
    """PDF解析器，支持文本提取降级"""

    def parse(self, file_path: str) -> ParseResult:
        # 先尝试pdfplumber提取
        try:
            result = self._parse_with_pdfplumber(file_path)
            if result and len(result.text.strip()) > 50:
                logger.info(f"PDF文本提取成功: {file_path}")
                return result
        except Exception as e:
            logger.warning(f"pdfplumber提取失败: {e}")

        # 降级到pypdf2
        try:
            result = self._parse_with_pypdf2(file_path)
            if result and len(result.text.strip()) > 50:
                logger.info(f"pypdf2提取成功: {file_path}")
                return result
        except Exception as e:
            logger.warning(f"pypdf2提取失败: {e}")

        # 文本提取均失败，返回空结果，由外部降级到OCR
        logger.warning(f"PDF文本提取均失败，需降级到OCR: {file_path}")
        return ParseResult(
            text="",
            source_file=file_path,
            file_type="pdf",
            metadata={"needs_ocr": True},
            parse_method="text_extract_failed",
        )

    def _parse_with_pdfplumber(self, file_path: str) -> ParseResult:
        import pdfplumber

        pages = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                pages.append(text)

        full_text = "\n\n".join(pages)
        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type="pdf",
            pages=pages,
            parse_method="pdfplumber",
        )

    def _parse_with_pypdf2(self, file_path: str) -> ParseResult:
        from PyPDF2 import PdfReader

        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)

        full_text = "\n\n".join(pages)
        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type="pdf",
            pages=pages,
            parse_method="pypdf2",
        )

    def supported_extensions(self) -> list[str]:
        return [".pdf"]
