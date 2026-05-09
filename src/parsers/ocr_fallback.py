"""OCR降级解析器 - 文本提取失败时的降级方案"""

import base64
from io import BytesIO
from pathlib import Path

from src.parsers.base import BaseParser, ParseResult
from src.utils.config_loader import config
from src.utils.logger import logger


class OcrFallback(BaseParser):
    """OCR降级解析器，支持easyocr和多模态LLM"""

    def parse(self, file_path: str) -> ParseResult:
        """OCR解析，按降级链路尝试"""
        # 第一步：尝试OCR
        try:
            result = self._parse_with_easyocr(file_path)
            if result and len(result.text.strip()) > 20:
                logger.info(f"OCR解析成功: {file_path}")
                return result
        except Exception as e:
            logger.warning(f"OCR解析失败: {e}")

        # 第二步：降级到多模态LLM
        try:
            result = self._parse_with_multimodal_llm(file_path)
            if result and len(result.text.strip()) > 20:
                logger.info(f"多模态LLM解析成功: {file_path}")
                return result
        except Exception as e:
            logger.error(f"多模态LLM解析也失败: {e}")

        # 全部失败
        raise RuntimeError(f"所有解析方式均失败: {file_path}")

    def _parse_with_easyocr(self, file_path: str) -> ParseResult:
        """使用easyocr进行OCR"""
        import easyocr

        languages = config.get("ocr.languages", ["ch_sim", "en"])
        reader = easyocr.Reader(languages)

        # 如果是PDF，先转为图片
        if Path(file_path).suffix.lower() == ".pdf":
            images = self._pdf_to_images(file_path)
            all_text = []
            for img in images:
                results = reader.readtext(img)
                text = " ".join([item[1] for item in results])
                all_text.append(text)
            full_text = "\n\n".join(all_text)
        else:
            results = reader.readtext(file_path)
            full_text = "\n".join([item[1] for item in results])

        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type=Path(file_path).suffix.lstrip("."),
            parse_method="easyocr",
        )

    def _parse_with_multimodal_llm(self, file_path: str) -> ParseResult:
        """使用多模态LLM进行解析"""
        from src.llm.model_factory import ModelFactory

        llm = ModelFactory.create_multimodal_model()

        # 将文件转为base64图片
        images = self._get_images(file_path)
        all_text = []

        for img_b64 in images:
            from langchain_core.messages import HumanMessage

            message = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": "请仔细识别并提取这张图片中的所有文字内容，保持原始格式和结构。只输出识别的文字，不要添加任何解释。",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ]
            )
            response = llm.invoke([message])
            all_text.append(response.content)

        full_text = "\n\n".join(all_text)
        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type=Path(file_path).suffix.lstrip("."),
            parse_method="multimodal_llm",
        )

    def _pdf_to_images(self, file_path: str) -> list:
        """PDF转图片列表"""
        try:
            from pdf2image import convert_from_path

            return convert_from_path(file_path)
        except ImportError:
            logger.warning("pdf2image未安装，尝试使用pymupdf")
            try:
                import fitz  # pymupdf

                doc = fitz.open(file_path)
                images = []
                for page in doc:
                    pix = page.get_pixmap()
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    images.append(img)
                return images
            except ImportError:
                raise RuntimeError("需要安装pdf2image或pymupdf来将PDF转为图片")

    def _get_images(self, file_path: str) -> list[str]:
        """获取文件的base64编码图片列表"""
        from PIL import Image

        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            images = self._pdf_to_images(file_path)
        elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
            images = [Image.open(file_path)]
        else:
            # 对于其他格式，尝试直接作为图片打开
            try:
                images = [Image.open(file_path)]
            except Exception:
                raise ValueError(f"不支持的文件格式: {ext}")

        b64_list = []
        for img in images:
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            b64_list.append(base64.b64encode(buffer.getvalue()).decode("utf-8"))

        return b64_list

    def supported_extensions(self) -> list[str]:
        return [".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
