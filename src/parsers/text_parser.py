"""纯文本解析器"""

from src.parsers.base import BaseParser, ParseResult


class TextParser(BaseParser):
    """纯文本文件解析器"""

    def parse(self, file_path: str) -> ParseResult:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        return ParseResult(
            text=text,
            source_file=file_path,
            file_type="txt",
            pages=[text],
            parse_method="direct",
        )

    def supported_extensions(self) -> list[str]:
        return [".txt", ".text", ".md"]
