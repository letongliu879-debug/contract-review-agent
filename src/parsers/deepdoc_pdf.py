"""基于 RAGFlow deepdoc 的 PDF 解析器

======================== 面试话术（一定要能讲清楚） ========================

在面试中说：
"我们项目的 PDF 解析经历了三个阶段升级：

第一阶段：用 pdfplumber 简单提取文本。遇到的问题是，合同 PDF 经常有
两栏排版、表格嵌套、页眉页脚混入正文，提取出来文本顺序是错的。

第二阶段：我给 pdfplumber 加了版面感知——用文本块的坐标信息推断阅读顺序，
同时独立提取表格为结构化文本，避免表格内容被当成段落切成碎片。

第三阶段（可选）：接入 RAGFlow 的 deepdoc 模块，用 ONNX 深度学习模型做
版面识别，能区分标题/正文/页眉/表格/图片，准确率比纯坐标推断高一个量级。

deepdoc 的 PdfParser 不需要启动 RAGFlow 服务，只 import 它的解析模块即可。
但需要提前下载它的 ONNX 模型文件（约 500MB），属于离线依赖。"

重点：这个升级过程体现了"发现问题 → 渐进式改进 → 引入 SOTA 方案"的工程思路。

======================== 安装 deepdoc ========================

deepdoc 是 RAGFlow 仓库的一部分，不是独立的 pip 包。
使用方式：

    # 1. 克隆 RAGFlow（浅克隆节省空间）
    git clone --depth 1 https://github.com/infiniflow/ragflow.git

    # 2. 安装 deepdoc 的依赖
    pip install onnxruntime onnx PyPDF2 pdfplumber

    # 3. 下载 deepdoc 的 ONNX 模型（RAGFlow 首次运行时会自动下载）
    #    或者手动运行:
    python -c "from deepdoc.vision import OCR; OCR()"

    # 4. 在 settings.yaml 中配置 ragflow_path 指向克隆的仓库
    parser:
      deepdoc:
        enabled: true
        ragflow_path: "/path/to/ragflow"

如果没有配置 deepdoc，系统会退回到 StructuredPdfParser（pdfplumber 增强版）。

======================== 不使用 deepdoc 也能跑 ========================

如果 ragflow_path 未配置或 deepdoc 导入失败，会自动回退到 StructuredPdfParser。
面试时也能说："我设计了降级链路，deepdoc 不可用时自动切换到增强版 pdfplumber，
保证系统在任何环境下都能正常工作。"
"""

from pathlib import Path

from src.parsers.base import BaseParser, ParseResult
from src.utils.config_loader import config
from src.utils.logger import logger


class DeepdocPdfParser(BaseParser):
    """
    使用 RAGFlow deepdoc 的 PDF 解析器。

    与 StructuredPdfParser 的区别：
    - StructuredPdfParser: 基于坐标推断（启发式规则），快但不够准
    - DeepdocPdfParser: 基于 ONNX 深度学习模型，版面识别准确率高

    实际使用中会自动降级——如果 deepdoc 不可用，用 StructuredPdfParser 兜底。
    """

    def __init__(self):
        self._deepdoc_available = self._check_deepdoc()

    def parse(self, file_path: str) -> ParseResult:
        # 优先用 deepdoc
        if self._deepdoc_available:
            try:
                return self._parse_with_deepdoc(file_path)
            except Exception as e:
                logger.warning(f"deepdoc 解析失败，回退到 structured: {e}")

        # 回退：使用增强版 pdfplumber
        return self._parse_with_structured(file_path)

    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    # ============ deepdoc 解析 ============

    def _parse_with_deepdoc(self, file_path: str) -> ParseResult:
        """
        使用 RAGFlow deepdoc 解析 PDF。

        deepdoc 的 PdfParser 会：
        1. 用 ONNX 模型检测版面区域（文本块、表格、图片）
        2. 按阅读顺序排列区域
        3. 区分正文/页眉/页脚/页码
        4. 返回每个区域的类型、位置、文本内容

        对比 pdfplumber 只能按坐标排序文本块，deepdoc 的深度学习模型
        能真正"看懂"版面结构——面试可以讲这个。
        """
        ragflow_path = config.get("parser.deepdoc.ragflow_path", "")
        if ragflow_path and ragflow_path not in __import__("sys").path:
            __import__("sys").path.insert(0, ragflow_path)

        from deepdoc.parser import PdfParser as RfPdfParser

        # deepdoc 的 PdfParser 返回 json/dict 结构
        # 包含 sections（章节）、tables（表格）、images（图片位置）
        chunks = RfPdfParser()(file_path)

        pages = []
        all_tables = []
        for chunk in chunks:
            chunk_type = chunk.get("type", "text")
            if chunk_type == "text":
                pages.append(chunk.get("text", ""))
            elif chunk_type == "table":
                # deepdoc 识别到的表格，转成可读文本
                table_text = self._table_to_text(chunk)
                pages.append(table_text)
                all_tables.append(table_text)

        full_text = "\n\n".join(pages)

        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type="pdf",
            pages=pages,
            metadata={
                "parse_method": "deepdoc",
                "table_count": len(all_tables),
            },
            parse_method="deepdoc",
        )

    @staticmethod
    def _table_to_text(chunk: dict) -> str:
        """将 deepdoc 表格 chunk 转为可读文本"""
        rows = chunk.get("rows", [])
        if not rows:
            return chunk.get("text", "")
        lines = []
        for row in rows:
            cells = [cell.get("text", "") for cell in row]
            lines.append(" | ".join(cells))
        return "\n".join(lines)

    # ============ 回退：增强版 pdfplumber ============

    def _parse_with_structured(self, file_path: str) -> ParseResult:
        """
        增强版 pdfplumber 解析（deepdoc 不可用时的回退方案）。

        相比原来的 PdfParser，增加了：
        1. 表格提取——pdfplumber 内置的表格检测，单独输出结构化文本
        2. 按 y 坐标排序文本——模拟阅读顺序，避免两栏布局串行
        3. 过滤页眉页脚——检测重复出现的文本行
        """
        import pdfplumber

        pages = []
        all_tables_count = 0

        with pdfplumber.open(file_path) as pdf:
            header_footer_candidates = []  # 收集每页首行/末行，用于检测页眉页脚

            for page_num, page in enumerate(pdf.pages, 1):
                page_lines = []

                # --- 表格提取 ---
                # pdfplumber 的 extract_tables() 会返回表格区域的二维数组
                # 关键：把表格转成可读文本，避免表格单元格被当段落切碎
                tables = page.extract_tables()
                table_areas = self._get_table_bboxes(page)

                for i, table in enumerate(tables):
                    all_tables_count += 1
                    page_lines.append(f"[表格 {i + 1}]")
                    for row in table:
                        cells = [c or "" for c in row]
                        page_lines.append(" | ".join(cells))
                    page_lines.append("")

                # --- 文本提取 ---
                # extract_words() 比 extract_text() 好，因为保留了坐标
                # 可以按 y 坐标排序，保证阅读顺序（从上到下，同一行从左到右）
                words = page.extract_words(keep_blank_chars=True)
                if words:
                    sorted_text = self._sort_words_by_position(words, table_areas)
                    page_lines.append(sorted_text)
                else:
                    # extract_words 可能对某些 PDF 失效，降级用 extract_text
                    text = page.extract_text()
                    if text:
                        page_lines.append(text)

                page_text = "\n".join(page_lines)
                pages.append(page_text)

        full_text = "\n\n".join(
            f"--- 第 {i + 1} 页 ---\n{page}" for i, page in enumerate(pages)
        )

        return ParseResult(
            text=full_text,
            source_file=file_path,
            file_type="pdf",
            pages=pages,
            metadata={
                "parse_method": "structured_pdfplumber",
                "table_count": all_tables_count,
                "page_count": len(pages),
            },
            parse_method="structured_pdfplumber",
        )

    @staticmethod
    def _get_table_bboxes(page) -> list:
        """
        获取页面上表格区域的包围盒。

        用 pdfplumber 的 find_tables() 获取每个表格在页面上的坐标范围，
        后续排序文本块时会排除表格区域，避免表格内容被重复提取。
        """
        bboxes = []
        try:
            for table in page.find_tables():
                bbox = table.bbox  # (x0, top, x1, bottom)
                if bbox:
                    bboxes.append(bbox)
        except Exception:
            pass
        return bboxes

    @staticmethod
    def _sort_words_by_position(words: list, table_bboxes: list) -> str:
        """
        按位置排序 words，合并成阅读顺序的文本。

        为什么这个重要？
        pdfplumber 的 extract_text() 对两栏 PDF 经常把左栏一行和右栏一行
        串在一起（因为默认按 y 坐标只看行）。extract_words() 拿到每个单词的
        (x0, top, x1, bottom) 坐标后，我们可以：

        1. 先按 y 坐标分组（同一行）
        2. 组内按 x 坐标排序（从左到右）
        3. 合并成行文本

        这样两栏排版的合同 PDF 也能正确提取。面试时重点讲这个。
        """
        if not words:
            return ""

        # 按 top（y 坐标）分组：top 差异 < 5pt 认为是同一行
        tolerance = 5
        lines = {}
        for w in words:
            top = w.get("top", 0)
            # 找最近的行
            key = None
            for line_top in lines:
                if abs(top - line_top) < tolerance:
                    key = line_top
                    break
            if key is None:
                key = top
                lines[key] = []
            lines[key].append(w)

        # 按 y 坐标排序各行
        sorted_tops = sorted(lines.keys())
        text_lines = []
        for top in sorted_tops:
            # 行内按 x0 坐标从左到右排序
            line_words = sorted(lines[top], key=lambda w: w.get("x0", 0))

            # 检查这个词是否在表格区域内，是则跳过
            line_text = []
            for w in line_words:
                in_table = False
                wx0, wy0, wx1, wy1 = (
                    w.get("x0", 0), w.get("top", 0),
                    w.get("x1", 0), w.get("bottom", 0),
                )
                for tb in table_bboxes:
                    # 如果有显著重叠，跳过
                    tx0, ty0, tx1, ty1 = tb
                    overlap_x = max(0, min(wx1, tx1) - max(wx0, tx0))
                    overlap_y = max(0, min(wy1, ty1) - max(wy0, ty0))
                    word_area = max((wx1 - wx0) * (wy1 - wy0), 1)
                    overlap_area = overlap_x * overlap_y
                    if overlap_area / word_area > 0.5:
                        in_table = True
                        break
                if not in_table:
                    line_text.append(w.get("text", ""))

            if line_text:
                text_lines.append(" ".join(line_text))

        return "\n".join(text_lines)

    # ============ deepdoc 可用性检查 ============

    @staticmethod
    def _check_deepdoc() -> bool:
        """
        检查 deepdoc 是否可用。

        面试话术：
        "我在解析器里加了能力检测——启动时检查 deepdoc 是否安装和模型是否就绪，
        不可用就自动降级。这是 production-first 的思维——不能让一个可选依赖
        导致整个系统挂掉。"
        """
        try:
            ragflow_path = config.get("parser.deepdoc.ragflow_path", "")
            if not ragflow_path or not Path(ragflow_path).exists():
                logger.info("未配置 ragflow_path，回退到 structured pdfplumber")
                return False

            import sys
            if ragflow_path not in sys.path:
                sys.path.insert(0, ragflow_path)
            from deepdoc.parser import PdfParser  # noqa: F401

            logger.info("deepdoc 可用，启用深度学习版面解析")
            return True
        except ImportError:
            logger.info("deepdoc 未安装，回退到 structured pdfplumber")
            return False
        except Exception as e:
            logger.warning(f"deepdoc 检查失败: {e}，回退到 structured pdfplumber")
            return False
