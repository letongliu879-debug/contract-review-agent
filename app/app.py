"""合同审查助手 - Streamlit前端"""

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

# 将项目根目录加入路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config_loader import config

# 加载配置
config.load(str(project_root / "config" / "settings.yaml"))


# ========== 页面配置 ==========
st.set_page_config(
    page_title="合同审查助手",
    page_icon="📋",
    layout="wide",
)

st.title("📋 合同审查助手")


# ========== 显示辅助 ==========
SEVERITY_BADGE = {"high": "🔴", "medium": "🟡", "low": "🟢"}
RISK_COLOR = {"high": "🔴", "medium": "🟡", "low": "🟢"}
REVIEWER_NAMES = {
    "logic": "逻辑漏洞", "rule": "规则漏洞",
    "completeness": "内容缺失", "pass": "通过判断",
}


def _display_issue(issue: dict):
    """渲染单个问题卡片"""
    st.markdown(
        f"**{SEVERITY_BADGE.get(issue.get('severity', ''), '')} "
        f"[{issue.get('issue_type', '')}]** "
        f"置信度: {issue.get('confidence', 0):.0%}"
    )
    st.markdown(f"- **描述**: {issue.get('description', '')}")
    if issue.get("original_text"):
        st.markdown(f"- **原文**: {issue['original_text']}")
    if issue.get("suggestion"):
        st.markdown(f"- **建议**: {issue['suggestion']}")
    if issue.get("violated_rule"):
        st.markdown(f"- **违反法规**: {issue['violated_rule']}")
    if issue.get("missing_item"):
        st.markdown(f"- **缺失项**: {issue['missing_item']}")
    st.divider()


# ========== 侧边栏 ==========
with st.sidebar:
    st.header("设置")

    contract_type = st.selectbox(
        "合同类型",
        ["auto", "labor", "sales", "lease", "service"],
        index=0,
        format_func=lambda x: {
            "auto": "自动识别", "labor": "劳动合同",
            "sales": "买卖合同", "lease": "租赁合同", "service": "服务合同",
        }[x],
    )

    review_types = st.multiselect(
        "审查维度",
        ["logic", "rule", "completeness", "pass"],
        default=["rule"],
        format_func=lambda x: {
            "logic": "逻辑漏洞", "rule": "规则漏洞",
            "completeness": "内容缺失", "pass": "直接通过判断",
        }[x],
    )

    try:
        from src.llm.model_factory import ModelFactory
        available_models = ModelFactory.list_available_models()
        chat_models = available_models.get("chat_models", [])
        models_config = config.get("llm.models", {})
        valid_models = [m for m in chat_models if models_config.get(m, {}).get("api_key")]
        if not valid_models:
            valid_models = chat_models
        model_key = st.selectbox("使用模型", valid_models)
    except Exception:
        model_key = st.text_input("模型名称", value="zhipu")

    st.divider()

    hf_default = config.get("hallucination_filter.enabled", True)
    hallucination_filter = st.checkbox("幻觉过滤", value=hf_default,
                                       help="过滤无法规或合同文本依据的问题")

    st.header("知识库")
    st.caption("将法规文档放入 `knowledge_base/{type}/` 目录")
    st.code("python -m indexer -t labor", language="bash")
    st.caption("运行以上命令构建向量索引")


# ========== 主区域 ==========
tab_review, tab_history = st.tabs(["合同审查", "审查历史"])

with tab_review:
    uploaded_file = st.file_uploader(
        "上传合同文件", type=["txt", "docx", "pdf"],
        help="支持 txt、docx、pdf 格式",
    )

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as f:
            f.write(uploaded_file.getvalue())
            tmp_file_path = f.name

        st.info(f"文件: {uploaded_file.name} | 大小: {uploaded_file.size} bytes")

        with st.expander("预览合同内容", expanded=False):
            with st.spinner("解析文件..."):
                from src.parsers import ParserFactory
                parser = ParserFactory()
                parse_result = parser.parse(tmp_file_path)
                st.text_area("合同内容", value=parse_result.text[:5000], height=300, disabled=True)
                if len(parse_result.text) > 5000:
                    st.caption(f"（仅显示前5000字，共{len(parse_result.text)}字）")
                st.caption(f"解析方式: {parse_result.parse_method}")

        if st.button("开始审查", type="primary", use_container_width=True):
            if not review_types:
                st.error("请至少选择一个审查维度")
            else:
                with st.spinner("正在审查合同..."):
                    from src.pipeline.contract_pipeline import ContractPipeline
                    pipeline = ContractPipeline()
                    report = pipeline.run(
                        file_path=tmp_file_path,
                        contract_type=contract_type,
                        review_types=review_types,
                        model_key=model_key,
                        hallucination_filter=hallucination_filter,
                    )
                    st.session_state["last_report"] = report

    if "last_report" in st.session_state:
        report = st.session_state["last_report"]
        st.divider()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("问题总数", report.total_issues)
        with col2:
            st.metric("风险等级", f"{RISK_COLOR.get(report.overall_risk_level, '')} {report.overall_risk_level}")
        with col3:
            st.metric("是否通过", "✅" if report.can_pass else "❌")
        with col4:
            need_fix = sum(1 for a in report.annotations if a.label == "需修改")
            st.metric("需修改", need_fix)

        st.info(f"💡 {report.recommendation}")

        if report.issues:
            st.subheader("问题详情")
            for label, color in [("需修改", "🔴"), ("人工审核", "🟡"), ("建议关注", "🟢")]:
                label_issues = [
                    (i, issue, report.annotations[i])
                    for i, issue in enumerate(report.issues)
                    if i < len(report.annotations) and report.annotations[i].label == label
                ]
                if label_issues:
                    with st.expander(f"{color} {label} ({len(label_issues)}个)", expanded=(label == "需修改")):
                        for idx, (i, issue, annotation) in enumerate(label_issues):
                            _display_issue(issue)
        else:
            st.success("✅ 未发现问题，合同审查通过！")

with tab_history:
    st.subheader("审查历史")
    output_dir = project_root / "data" / "output"
    if output_dir.exists():
        reports = sorted(output_dir.glob("review_report_*.json"), reverse=True)
        if reports:
            for report_file in reports[:10]:
                with open(report_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                with st.expander(
                    f"{RISK_COLOR.get(data.get('overall_risk_level', ''), '')} "
                    f"{data.get('contract_file', '未知')} - "
                    f"{data.get('review_time', '')[:19]} - "
                    f"{data.get('total_issues', 0)}个问题"
                ):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("问题总数", data.get("total_issues", 0))
                    with c2:
                        st.metric("风险等级", f"{RISK_COLOR.get(data.get('overall_risk_level', ''), '')} {data.get('overall_risk_level', '')}")
                    with c3:
                        st.metric("是否通过", "✅ 是" if data.get("can_pass") else "❌ 否")

                    issues = data.get("issues", [])
                    annotations = data.get("annotations", [])

                    # 按reviewer分组
                    reviewer_groups = {}
                    for i, issue in enumerate(issues):
                        reviewer = issue.get("reviewer", "unknown")
                        if reviewer not in reviewer_groups:
                            reviewer_groups[reviewer] = []
                        annotation = annotations[i] if i < len(annotations) else {}
                        reviewer_groups[reviewer].append((issue, annotation))

                    for reviewer, group_issues in reviewer_groups.items():
                        display_name = REVIEWER_NAMES.get(reviewer, reviewer)
                        high_count = sum(1 for _, a in group_issues if a.get("label") == "需修改")
                        med_count = sum(1 for _, a in group_issues if a.get("label") == "人工审核")

                        with st.expander(
                            f"🔍 {display_name} - {len(group_issues)}个问题 "
                            f"(🔴{high_count} 🟡{med_count})",
                            expanded=(high_count > 0),
                        ):
                            for issue, annotation in group_issues:
                                _display_issue(issue)
        else:
            st.info("暂无审查历史")
    else:
        st.info("暂无审查历史")
