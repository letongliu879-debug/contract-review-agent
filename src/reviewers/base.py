"""审查器基类与通用审查器"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from src.utils.logger import logger


@dataclass
class ReviewIssue:
    """审查发现的问题"""
    issue_type: str          # logic / rule / completeness
    description: str         # 问题描述
    location: str            # 问题位置
    severity: str            # high / medium / low
    confidence: float        # 0.0 - 1.0
    suggestion: str = ""     # 修改建议
    violated_rule: str = ""  # 违反的法规（仅rule类型）
    missing_item: str = ""   # 缺失项（仅completeness类型）


@dataclass
class ReviewResult:
    """审查结果"""
    reviewer_name: str
    issues: list[ReviewIssue] = field(default_factory=list)
    summary: str = ""
    raw_output: dict = field(default_factory=dict)


class BaseReviewer(ABC):
    """审查器基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def review(self, contract_text: str, contract_type: str,
               reference_laws: str = "", **kwargs) -> ReviewResult:
        pass

    async def areview(self, contract_text: str, contract_type: str,
                      reference_laws: str = "", **kwargs) -> ReviewResult:
        return self.review(contract_text, contract_type, reference_laws, **kwargs)

    def _parse_issues(self, raw_issues: list[dict]) -> list[ReviewIssue]:
        """将原始dict列表转为ReviewIssue列表"""
        issues = []
        for item in raw_issues:
            issues.append(ReviewIssue(
                issue_type=item.get("issue_type", self.name),
                description=item.get("description", ""),
                location=item.get("location", ""),
                severity=item.get("severity", "medium"),
                confidence=float(item.get("confidence", 0.5)),
                suggestion=item.get("suggestion", ""),
                violated_rule=item.get("violated_rule", ""),
                missing_item=item.get("missing_item", ""),
            ))
        return issues

    def _parse_result(self, result) -> tuple[list[ReviewIssue], str, dict]:
        """解析LLM输出为issues和summary"""
        from src.llm.chains import parse_json_from_text

        if isinstance(result, dict):
            parsed = result
        elif isinstance(result, str):
            parsed = parse_json_from_text(result)
        else:
            parsed = {"issues": []}

        issues = self._parse_issues(parsed.get("issues", []))
        summary = parsed.get("summary", "")
        return issues, summary, parsed


# ========== 辅助函数（completeness 和 pass 专用）==========

_CONTRACT_TYPES_FILE = Path(__file__).parent.parent.parent / "config" / "contract_types.yaml"
_contract_types_cache = None


def _load_contract_types() -> dict:
    """加载contract_types.yaml并缓存"""
    global _contract_types_cache
    if _contract_types_cache is None:
        if _CONTRACT_TYPES_FILE.exists():
            with open(_CONTRACT_TYPES_FILE, "r", encoding="utf-8") as f:
                _contract_types_cache = yaml.safe_load(f) or {}
        else:
            _contract_types_cache = {}
    return _contract_types_cache


def load_required_clauses(contract_type: str) -> str:
    """加载该类型合同的必要条款配置"""
    types_config = _load_contract_types()
    type_cfg = types_config.get(contract_type, {})
    clauses = type_cfg.get("required_clauses", [])
    if not clauses:
        return "暂无必要条款参考"
    return "\n".join(f"- {clause}" for clause in clauses)


def parse_pass_result(result) -> tuple[bool, float, str, str, dict]:
    """解析通过判断结果"""
    if isinstance(result, dict):
        data = result
    else:
        data = json.loads(result) if isinstance(result, str) else {}

    can_pass = data.get("can_pass", False)
    confidence = float(data.get("confidence", 0.5))
    reason = data.get("reason", "")
    risk_level = data.get("risk_level", "medium")
    raw = result if isinstance(result, dict) else {}
    return can_pass, confidence, reason, risk_level, raw


def build_pass_issues(can_pass: bool, confidence: float, reason: str) -> list[ReviewIssue]:
    """构建通过判断的问题列表"""
    if can_pass:
        return []
    return [ReviewIssue(
        issue_type="pass_judgment",
        description=f"合同未通过自动审核: {reason}",
        location="整体合同",
        severity="high" if confidence > 0.7 else "medium",
        confidence=confidence,
        suggestion="建议人工详细审核",
    )]


# ========== 通用审查器 ==========

class Reviewer(BaseReviewer):
    """通用审查器，通过参数化替代多个子类"""

    def __init__(self, name: str, prompt_name: str,
                 extra_input_fn: Callable = None,
                 parse_fn: Callable = None):
        self._name = name
        self._prompt_name = prompt_name
        self._extra_input_fn = extra_input_fn
        self._parse_fn = parse_fn  # None → 使用默认 _parse_result

    @property
    def name(self) -> str:
        return self._name

    def _build_chain_input(self, contract_text: str, contract_type: str,
                           reference_laws: str) -> dict:
        """构建链输入"""
        base = {
            "contract_text": contract_text,
            "contract_type": contract_type,
            "reference_laws": reference_laws or "暂无相关法规参考",
        }
        if self._extra_input_fn:
            base = self._extra_input_fn(base, contract_type)
        return base

    def review(self, contract_text: str, contract_type: str,
               reference_laws: str = "", **kwargs) -> ReviewResult:
        from src.llm.chains import create_review_chain
        from src.llm.callbacks import DetailedLoggingCallbackHandler
        from src.llm.model_factory import ModelFactory

        llm = kwargs.get("llm") or ModelFactory.create_chat_model()
        logging_handler = DetailedLoggingCallbackHandler(self._name)
        chain = create_review_chain(self._prompt_name, llm)

        try:
            result = chain.invoke(
                self._build_chain_input(contract_text, contract_type, reference_laws),
                config={"callbacks": [logging_handler]},
            )
            issues, summary, raw_dict = self._do_parse(result)
            logger.info(f"{self._name}审查完成: 发现{len(issues)}个问题")
            return ReviewResult(reviewer_name=self._name, issues=issues, summary=summary, raw_output=raw_dict)
        except Exception as e:
            logger.error(f"{self._name}审查失败: {e}")
            return ReviewResult(reviewer_name=self._name, summary=f"审查失败: {str(e)}")

    async def areview(self, contract_text: str, contract_type: str,
                      reference_laws: str = "", **kwargs) -> ReviewResult:
        from src.llm.chains import create_review_chain, parse_json_from_text
        from src.llm.callbacks import DetailedLoggingCallbackHandler
        from src.llm.model_factory import ModelFactory

        llm = kwargs.get("llm") or ModelFactory.create_chat_model(model_key=kwargs.get("model_key"))
        logging_handler = DetailedLoggingCallbackHandler(self._name)
        chain = create_review_chain(self._prompt_name, llm)

        try:
            result = await chain.ainvoke(
                self._build_chain_input(contract_text, contract_type, reference_laws),
                config={"callbacks": [logging_handler]},
            )
            if isinstance(result, str):
                result = parse_json_from_text(result)
            issues, summary, raw_dict = self._do_parse(result)
            logger.info(f"{self._name}审查完成: 发现{len(issues)}个问题")
            return ReviewResult(reviewer_name=self._name, issues=issues, summary=summary, raw_output=raw_dict)
        except Exception as e:
            logger.error(f"{self._name}审查失败: {e}")
            return ReviewResult(reviewer_name=self._name, summary=f"审查失败: {str(e)}")

    def _do_parse(self, result):
        """解析结果：使用自定义parse_fn或默认_parse_result"""
        if self._parse_fn:
            return self._parse_fn(result)
        return self._parse_result(result)
