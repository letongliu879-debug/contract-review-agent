"""解析器模块入口 - 统一的文件解析接口"""

from pathlib import Path

from src.parsers.base import BaseParser, ParseResult
from src.parsers.deepdoc_pdf import DeepdocPdfParser
from src.parsers.docx_parser import DocxParser
from src.parsers.ocr_fallback import OcrFallback
from src.parsers.pdf_parser import PdfParser
from src.parsers.text_parser import TextParser
from src.utils.config_loader import config
from src.utils.logger import logger


class ParserFactory:
    """解析器工厂，自动选择解析器，支持降级"""

    def __init__(self):
        # PDF 解析器：优先用 deepdoc（如果启用且可用），否则用原版 PdfParser
        # DeepdocPdfParser 内部有自动降级机制（deepdoc → structured pdfplumber）
        self._parsers: list[BaseParser] = [
            TextParser(),
            DocxParser(),
        ]
        if config.get("parser.deepdoc.enabled", False):
            logger.info("启用 deepdoc PDF 解析器")
            self._parsers.append(DeepdocPdfParser())
        else:
            self._parsers.append(PdfParser())
        self._ocr_fallback = OcrFallback()

    def parse(self, file_path: str) -> ParseResult:
        """
        解析文件，自动选择解析器，失败时降级到OCR

        Args:
            file_path: 文件路径

        Returns:
            ParseResult: 解析结果
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()

        # 查找合适的解析器
        parser = None
        for p in self._parsers:
            if ext in p.supported_extensions():
                parser = p
                break

        if parser is None:
            raise ValueError(f"不支持的文件类型: {ext}")

        # 执行解析
        result = parser.parse(file_path)

        # 如果文本提取失败（PDF），降级到OCR
        if result.metadata.get("needs_ocr", False) or len(result.text.strip()) < 20:
            logger.info(f"文本提取不足，降级到OCR解析: {file_path}")
            result = self._ocr_fallback.parse(file_path)

        logger.info(
            f"文件解析完成: {file_path}, "
            f"方法={result.parse_method}, "
            f"字数={len(result.text)}"
        )
        return result
