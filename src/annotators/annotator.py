"""问题标注模块 - 置信度分级标注和报告生成"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.reviewers.base import ReviewIssue, ReviewResult
from src.utils.config_loader import config
from src.utils.logger import logger


@dataclass
class Annotation:
    """问题标注"""
    issue_index: int
    label: str              # 需修改 / 人工审核 / 建议关注
    confidence: float
    priority: str           # high / medium / low
    human_review_needed: bool


@dataclass
class ReviewReport:
    """审查报告"""
    contract_file: str
    contract_type: str
    review_time: str
    total_issues: int
    issues: list[dict] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    overall_risk_level: str = "low"
    recommendation: str = ""
    can_pass: bool = False


class Annotator:
    """问题标注器，根据置信度分级"""

    def __init__(self):
        thresholds = config.get("review.confidence_thresholds", {})
        self._high_threshold = thresholds.get("high", 0.8)
        self._medium_threshold = thresholds.get("medium", 0.5)
        self._output_dir = Path(config.get("paths.output", "data/output"))
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def annotate(self, results: list[ReviewResult], contract_file: str = "",
                 contract_type: str = "", contract_text: str = "",
                 reference_laws: str = "", hallucination_filter: bool = True) -> ReviewReport:
        all_issues = []
        reviewer_map = {}
        for result in results:
            for issue in result.issues:
                reviewer_map[id(issue)] = result.reviewer_name
                all_issues.append(issue)

        # 按置信度排序（高到低）
        all_issues.sort(key=lambda x: x.confidence, reverse=True)

        # 幻觉过滤：移除无依据的问题
        if hallucination_filter:
            grounded_issues = []
            for issue in all_issues:
                if self._is_issue_grounded(issue, reference_laws, contract_text):
                    grounded_issues.append(issue)
                else:
                    logger.info(
                        f"幻觉过滤: 移除无依据问题 [{issue.issue_type}] "
                        f"{issue.description[:50]}..."
                    )
            filtered_count = len(all_issues) - len(grounded_issues)
            if filtered_count > 0:
                logger.info(f"幻觉过滤: 共移除{filtered_count}个无依据问题")
            all_issues = grounded_issues

        # 逐个标注
        annotations = []
        for i, issue in enumerate(all_issues):
            label = self._classify_confidence(issue.confidence, issue.severity)
            annotations.append(Annotation(
                issue_index=i,
                label=label,
                confidence=issue.confidence,
                priority=issue.severity,
                human_review_needed=label in ("需修改", "人工审核"),
            ))

        # 计算总体风险等级
        overall_risk = self._calculate_overall_risk(annotations)

        # 判断是否可以通过
        can_pass = len([a for a in annotations if a.label == "需修改"]) == 0 and overall_risk != "high"

        report = ReviewReport(
            contract_file=contract_file,
            contract_type=contract_type,
            review_time=datetime.now().isoformat(),
            total_issues=len(all_issues),
            issues=[
                self._issue_to_dict(i, issue, reviewer_map.get(id(issue), ""), contract_text)
                for i, issue in enumerate(all_issues)
            ],
            annotations=annotations,
            overall_risk_level=overall_risk,
            recommendation=self._generate_recommendation(annotations, overall_risk),
            can_pass=can_pass,
        )

        logger.info(
            f"标注完成: {len(all_issues)}个问题, "
            f"风险等级={overall_risk}, 通过={can_pass}"
        )
        return report

    @staticmethod
    def lookup_original_text(contract_text: str, location: str) -> str:
        """根据location在合同原文中查找对应的原文片段"""
        if not contract_text or not location:
            return ""

        # 按条款切分原文：匹配 "第X条" 开头的行
        article_pattern = re.compile(r'^(第[一二三四五六七八九十百千]+条\s*.*)', re.MULTILINE)
        articles = list(article_pattern.finditer(contract_text))

        # 如果没有按"第X条"分段，尝试按数字编号分段
        if not articles:
            section_pattern = re.compile(r'^(\d+\.\d+\s*.*)', re.MULTILINE)
            articles = list(section_pattern.finditer(contract_text))

        if not articles:
            return ""

        # 构建数字编号的子条款索引
        sub_section_pattern = re.compile(r'^(\d+\.\d+)\s', re.MULTILINE)
        sub_sections = list(sub_section_pattern.finditer(contract_text))

        cn_refs = re.findall(r'第[一二三四五六七八九十百千]+条', location)
        num_refs = re.findall(r'(?<!\d)(\d+\.\d+)(?!\d)', location)

        found_texts = []

        # 策略1：按中文条号查找
        for ref in cn_refs:
            for i, match in enumerate(articles):
                if ref in match.group(1):
                    start = match.start()
                    end = articles[i + 1].start() if i + 1 < len(articles) else len(contract_text)
                    text = contract_text[start:end].strip()
                    sub_text = _narrow_by_sub_refs(text, num_refs)
                    found_texts.append(sub_text if sub_text else text)
                    break

        # 策略2：用数字编号在子条款索引中查找
        if not found_texts and num_refs:
            for ref in num_refs:
                for i, match in enumerate(sub_sections):
                    if match.group(1) == ref:
                        start = match.start()
                        end = len(contract_text)
                        for j in range(i + 1, len(sub_sections)):
                            end = sub_sections[j].start()
                            break
                        for art in articles:
                            if art.start() > start:
                                end = min(end, art.start())
                                break
                        found_texts.append(contract_text[start:end].strip())
                        break

        # 策略3：用数字编号在条款索引中查找
        if not found_texts and num_refs:
            for ref in num_refs:
                for i, match in enumerate(articles):
                    if match.group(1).startswith(ref):
                        start = match.start()
                        end = articles[i + 1].start() if i + 1 < len(articles) else len(contract_text)
                        found_texts.append(contract_text[start:end].strip())
                        break

        # 去重并截断
        seen = set()
        result = []
        for t in found_texts:
            if len(t) > 500:
                t = t[:500] + "..."
            if t not in seen:
                seen.add(t)
                result.append(t)

        return "\n---\n".join(result) if result else ""

    @staticmethod
    def _is_issue_grounded(issue: ReviewIssue, reference_laws: str,
                           contract_text: str) -> bool:
        """判断问题是否有依据（非幻觉）"""
        if issue.issue_type == "completeness":
            return True

        if issue.issue_type == "rule":
            if issue.violated_rule:
                normalized_rule = re.sub(r'[《》\s]', '', issue.violated_rule)
                normalized_laws = re.sub(r'[《》\s]', '', reference_laws)
                law_names = re.findall(r'[\u4e00-\u9fff]+法', normalized_rule)
                article_nums = re.findall(r'[一二三四五六七八九十百千]+', normalized_rule)
                law_name_match = False
                if law_names and any(name in normalized_laws for name in law_names):
                    law_name_match = True
                if not law_names and len(normalized_rule) >= 4 and normalized_rule[:8] in normalized_laws:
                    law_name_match = True
                article_match = True
                if article_nums:
                    article_match = any(num in normalized_laws for num in article_nums if len(num) >= 2)
                if law_name_match and article_match:
                    return True
            if not reference_laws or reference_laws == "暂无相关法规参考":
                return True
            return False

        if issue.issue_type == "logic":
            if issue.location and contract_text:
                original = Annotator.lookup_original_text(contract_text, issue.location)
                if original:
                    return True
                if issue.location[:20] in contract_text:
                    return True
            if not issue.location or not contract_text:
                return True
            return False

        return True

    def _classify_confidence(self, confidence: float, severity: str) -> str:
        """根据置信度和严重程度分类"""
        if confidence >= self._high_threshold:
            return "需修改"
        if confidence >= self._medium_threshold:
            return "人工审核"
        return "建议关注"

    def _calculate_overall_risk(self, annotations: list[Annotation]) -> str:
        """计算总体风险等级"""
        if not annotations:
            return "low"

        high_count = sum(1 for a in annotations if a.label == "需修改")
        medium_count = sum(1 for a in annotations if a.label == "人工审核")

        if high_count >= 2 or (high_count >= 1 and medium_count >= 2):
            return "high"
        if high_count >= 1 or medium_count >= 3:
            return "medium"
        return "low"

    def _generate_recommendation(self, annotations: list[Annotation],
                                 risk_level: str) -> str:
        """生成总体建议"""
        high = sum(1 for a in annotations if a.label == "需修改")
        medium = sum(1 for a in annotations if a.label == "人工审核")
        low = sum(1 for a in annotations if a.label == "建议关注")

        if risk_level == "high":
            return f"合同存在{high}个需修改问题和{medium}个人工审核项，风险较高，建议修改后重新审查。"
        elif risk_level == "medium":
            return f"合同存在{medium}个人工审核项和{low}个建议关注项，建议人工重点审核后决定。"
        else:
            if low > 0:
                return f"合同整体风险较低，有{low}个建议关注项，可酌情处理。"
            return "合同审查通过，未发现明显问题。"

    def _issue_to_dict(self, index: int, issue: ReviewIssue,
                       reviewer_name: str = "", contract_text: str = "") -> dict:
        original_text = self.lookup_original_text(contract_text, issue.location)
        return {
            "index": index,
            "reviewer": reviewer_name,
            "issue_type": issue.issue_type,
            "description": issue.description,
            "location": issue.location,
            "original_text": original_text,
            "severity": issue.severity,
            "confidence": issue.confidence,
            "suggestion": issue.suggestion,
            "violated_rule": issue.violated_rule,
            "missing_item": issue.missing_item,
        }

    def save_report(self, report: ReviewReport, output_path: str = None) -> str:
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self._output_dir / f"review_report_{timestamp}.json"

        report_dict = {
            "contract_file": report.contract_file,
            "contract_type": report.contract_type,
            "review_time": report.review_time,
            "total_issues": report.total_issues,
            "overall_risk_level": report.overall_risk_level,
            "can_pass": report.can_pass,
            "recommendation": report.recommendation,
            "issues": report.issues,
            "annotations": [
                {
                    "issue_index": a.issue_index,
                    "label": a.label,
                    "confidence": a.confidence,
                    "priority": a.priority,
                    "human_review_needed": a.human_review_needed,
                }
                for a in report.annotations
            ],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)

        logger.info(f"审查报告已保存: {output_path}")
        return str(output_path)


def _narrow_by_sub_refs(article_text: str, sub_refs: list[str]) -> str:
    """根据子编号（如10.1, 10.3）在条款内进一步定位"""
    if not sub_refs:
        return ""

    matched = []
    for ref in sub_refs:
        pattern = re.compile(rf'^{re.escape(ref)}\s.*$', re.MULTILINE)
        m = pattern.search(article_text)
        if m:
            start = m.start()
            next_pattern = re.compile(rf'^\d+\.\d+\s', re.MULTILINE)
            remaining = next_pattern.finditer(article_text, m.end())
            end = len(article_text)
            for nm in remaining:
                end = nm.start()
                break
            matched.append(article_text[start:end].strip())

    return "\n---\n".join(matched) if matched else ""
