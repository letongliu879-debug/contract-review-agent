"""解析器基类"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ParseResult:
    """解析结果数据类"""
    text: str
    source_file: str
    file_type: str
    pages: list = field(default_factory=list)  # 每页文本
    metadata: dict = field(default_factory=dict)  # 额外元数据
    parse_method: str = "direct"  # 解析方式: direct/ocr/multimodal


class BaseParser(ABC):
    """解析器基类"""

    @abstractmethod
    def parse(self, file_path: str) -> ParseResult:
        """解析文件，返回ParseResult"""
        pass

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """支持的文件扩展名"""
        pass

    def can_parse(self, file_path: str) -> bool:
        """判断是否能解析该文件"""
        ext = Path(file_path).suffix.lower()
        return ext in self.supported_extensions()
