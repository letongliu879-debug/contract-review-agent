"""合同审查主Pipeline"""

import asyncio
import concurrent.futures

from src.annotators.annotator import Annotator, ReviewReport
from src.llm.chains import create_review_chain, parse_json_from_text
from src.llm.langsmith_setup import setup_langsmith
from src.llm.model_factory import ModelFactory
from src.parsers import ParserFactory
from src.rag.hybrid_retriever import hybrid_retriever
from src.rag.reranker import reranker
from src.reviewers.base import Reviewer, load_required_clauses, parse_pass_result, build_pass_issues
from src.utils.config_loader import config
from src.utils.logger import logger


def _run_async(coro):
    """安全地从同步上下文运行异步协程"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)


def _completeness_input(base: dict, contract_type: str) -> dict:
    """completeness审查器的额外输入"""
    base["required_clauses"] = load_required_clauses(contract_type)
    return base


def _do_parse_pass(result):
    """pass审查器的结果解析"""
    can_pass, confidence, reason, risk_level, raw_dict = parse_pass_result(result)
    issues = build_pass_issues(can_pass, confidence, reason)
    summary = f"{'可以直接通过' if can_pass else '需要进一步审核'}: {reason}"
    return issues, summary, raw_dict


def _format_retrieval_results(results: list[dict]) -> str:
    """将检索结果列表格式化为 reviewer 可消费的文本"""
    if not results:
        return "暂无相关法规参考"
    formatted = []
    for i, r in enumerate(results, 1):
        source = r["metadata"].get("file_name", "未知来源")
        score_info = r.get("rerank_score") or r.get("score", 0)
        formatted.append(
            f"[{i}] 来源: {source} (相关度: {score_info:.3f})\n{r['text']}"
        )
    return "\n\n".join(formatted)


class ContractPipeline:
    """合同审查主流程编排"""

    def __init__(self):
        self._parser_factory = ParserFactory()
        self._annotator = Annotator()

        self._reviewers = {
            "logic": Reviewer("logic", "logic_review"),
            "rule": Reviewer("rule", "rule_review"),
            "completeness": Reviewer("completeness", "completeness_check",
                                     extra_input_fn=_completeness_input),
            "pass": Reviewer("pass", "pass_judgment", parse_fn=_do_parse_pass),
        }

        setup_langsmith()

    def run(
        self,
        file_path: str,
        contract_type: str,
        review_types: list[str] = None,
        model_key: str = None,
        hallucination_filter: bool = None,
    ) -> ReviewReport:
        """执行合同审查完整流程（同步）"""
        return _run_async(self.arun(
            file_path=file_path,
            contract_type=contract_type,
            review_types=review_types,
            model_key=model_key,
            hallucination_filter=hallucination_filter,
        ))

    async def arun(
        self,
        file_path: str,
        contract_type: str,
        review_types: list[str] = None,
        model_key: str = None,
        hallucination_filter: bool = None,
    ) -> ReviewReport:
        """执行合同审查完整流程（异步，并行执行审查）"""
        if hallucination_filter is None:
            hallucination_filter = config.get("hallucination_filter.enabled", True)
        logger.info(f"开始合同审查: {file_path}, 类型={contract_type}")

        # 1. 解析文件
        parse_result = self._parser_factory.parse(file_path)
        contract_text = parse_result.text
        logger.info(f"文件解析完成: {parse_result.parse_method}, 字数={len(contract_text)}")

        # 1.5 意图路由：自动识别合同类型
        llm = ModelFactory.create_chat_model(model_key) if model_key else ModelFactory.create_chat_model()
        if contract_type == "auto":
            contract_type = self._classify_contract_type(contract_text, llm)
            logger.info(f"自动识别合同类型: {contract_type}")

        # 2. RAG 检索（混合检索 + 重排序）
        # 阶段一：混合检索（BM25 + 向量 → RRF 融合），召回 top 10
        hybrid_enabled = config.get("rag.hybrid.enabled", True)
        rerank_enabled = config.get("rag.reranker.enabled", True)

        if hybrid_enabled:
            from src.rag.hybrid_retriever import hybrid_retriever
            hybrid_retriever._ensure_bm25_index(contract_type)
            # 先获取粗排结果
            queries = hybrid_retriever._generate_queries(contract_text)
            all_results = []
            for q in queries:
                results = hybrid_retriever.retrieve(contract_type, q, top_k=10)
                all_results.extend(results)
            # 去重
            seen = set()
            unique_results = []
            for r in all_results:
                key = r["text"][:100]
                if key not in seen:
                    seen.add(key)
                    unique_results.append(r)
            unique_results.sort(key=lambda r: r.get("score", 0), reverse=True)
            unique_results = unique_results[:15]

            # 阶段二：重排序（cross-encoder 精排）
            if rerank_enabled and unique_results:
                # 用合同的前 256 字作为精排查询（reranker 的 max_length 限制）
                rerank_query = contract_text[:256]
                reranked = reranker.rerank(rerank_query, unique_results, top_k=5)
                if reranked:
                    reference_laws = reranker.rerank_text(rerank_query, unique_results, top_k=5)
                else:
                    # reranker 不可用，用 RRF 分数格式化输出
                    reference_laws = _format_retrieval_results(unique_results[:5])
            else:
                reference_laws = _format_retrieval_results(unique_results[:5])
        else:
            # 降级：使用旧的纯向量检索
            from src.rag.retriever import retriever
            reference_laws = retriever.retrieve_for_review(contract_type, contract_text)

        is_empty = reference_laws == "暂无相关法规参考"
        logger.info(f"RAG检索完成: {'无结果' if is_empty else f'{len(reference_laws)}字'}")

        # 3. 并行执行审查
        if review_types is None:
            review_types = ["rule"]

        review_coroutines = []
        active_review_types = []
        for review_type in review_types:
            if review_type not in self._reviewers:
                logger.warning(f"未知审查类型: {review_type}，跳过")
                continue
            reviewer = self._reviewers[review_type]
            active_review_types.append(review_type)
            review_coroutines.append(
                reviewer.areview(
                    contract_text=contract_text,
                    contract_type=contract_type,
                    reference_laws=reference_laws,
                    llm=llm,
                    model_key=model_key,
                )
            )

        logger.info(f"并行执行{len(review_coroutines)}个审查: {active_review_types}")
        review_results = await asyncio.gather(*review_coroutines)

        # 4. 标注
        report = self._annotator.annotate(
            results=list(review_results),
            contract_file=file_path,
            contract_type=contract_type,
            contract_text=contract_text,
            reference_laws=reference_laws,
            hallucination_filter=hallucination_filter,
        )

        # 5. 保存报告
        self._annotator.save_report(report)

        logger.info(
            f"审查完成: {report.total_issues}个问题, "
            f"风险={report.overall_risk_level}, "
            f"通过={report.can_pass}"
        )
        return report

    @staticmethod
    def _classify_contract_type(contract_text: str, llm) -> str:
        """通过LLM意图路由自动识别合同类型"""
        valid_types = {"labor", "sales", "lease", "service"}
        try:
            chain = create_review_chain("intent_routing", llm)
            result = chain.invoke({"contract_text": contract_text[:2000]})
            parsed = parse_json_from_text(result)
            detected = parsed.get("contract_type", "")
            if detected in valid_types:
                return detected
            logger.warning(f"意图路由返回无效类型: {detected}, 回退到lease")
        except Exception as e:
            logger.warning(f"意图路由失败: {e}, 回退到lease")
        return "lease"
