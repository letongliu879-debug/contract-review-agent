"""合同审查助手 - CLI入口"""

import argparse
import asyncio
import sys

from src.utils.config_loader import config
from src.utils.logger import logger


def main():
    parser = argparse.ArgumentParser(description="合同审查助手")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # 审查命令
    review_parser = subparsers.add_parser("review", help="审查合同")
    review_parser.add_argument("file", help="合同文件路径")
    review_parser.add_argument(
        "--type", "-t",
        required=True,
        choices=["auto", "labor", "sales", "lease", "service"],
        help="合同类型（auto=自动识别）",
    )
    review_parser.add_argument(
        "--reviews", "-r",
        nargs="+",
        choices=["logic", "rule", "completeness", "pass"],
        default=None,
        help="审查维度（默认全部）",
    )
    review_parser.add_argument("--model", "-m", default=None, help="使用的模型")
    review_parser.add_argument(
        "--no-hallucination-filter", action="store_true",
        help="关闭幻觉过滤",
    )

    # 列出模型
    subparsers.add_parser("models", help="列出可用模型")

    # RAG检索测试
    rag_parser = subparsers.add_parser("rag", help="测试RAG检索")
    rag_parser.add_argument(
        "--type", "-t",
        required=True,
        choices=["labor", "sales", "lease", "service"],
        help="合同类型",
    )
    rag_parser.add_argument("--query", "-q", default=None, help="检索查询文本")
    rag_parser.add_argument("--file", "-f", default=None, help="用合同文件生成查询")
    rag_parser.add_argument("--top-k", "-k", type=int, default=3, help="返回结果数")

    # 索引状态
    subparsers.add_parser("status", help="查看索引状态")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # 加载配置
    config.load()

    if args.command == "review":
        from src.pipeline.contract_pipeline import ContractPipeline

        pipeline = ContractPipeline()
        hf = not args.no_hallucination_filter
        report = asyncio.run(pipeline.arun(
            file_path=args.file,
            contract_type=args.type,
            review_types=args.reviews,
            model_key=args.model,
            hallucination_filter=hf,
        ))

        print(f"\n{'='*60}")
        print(f"审查报告")
        print(f"{'='*60}")
        print(f"合同文件: {report.contract_file}")
        print(f"合同类型: {report.contract_type}")
        print(f"审查时间: {report.review_time}")
        print(f"问题总数: {report.total_issues}")
        print(f"风险等级: {report.overall_risk_level}")
        print(f"是否通过: {'是' if report.can_pass else '否'}")
        print(f"建议: {report.recommendation}")
        print(f"{'='*60}")

        if report.issues:
            print("\n问题详情:")
            for issue in report.issues:
                print(f"\n  [{issue['severity'].upper()}] {issue['issue_type']}")
                print(f"  描述: {issue['description']}")
                print(f"  位置: {issue['location']}")
                print(f"  置信度: {issue['confidence']}")
                if issue.get('suggestion'):
                    print(f"  建议: {issue['suggestion']}")

    elif args.command == "models":
        from src.llm.model_factory import ModelFactory

        models = ModelFactory.list_available_models()
        print("可用Chat模型:", models["chat_models"])
        print("可用多模态模型:", models["multimodal_models"])

    elif args.command == "rag":
        from src.rag.retriever import retriever

        if args.file:
            from src.parsers import ParserFactory
            text = ParserFactory().parse(args.file).text
            result = retriever.retrieve_for_review(args.type, text)
            print(f"\nRAG检索结果 (基于合同文件):")
            print(f"结果长度: {len(result)} 字")
            is_fallback = result == "暂无相关法规参考"
            print(f"是否为空: {'是' if is_fallback else '否'}")
            if not is_fallback:
                print(f"\n{'='*60}")
                print(result[:2000])
                if len(result) > 2000:
                    print(f"\n... (共{len(result)}字，仅显示前2000字)")
        elif args.query:
            results = retriever.retrieve(args.type, args.query, top_k=args.top_k)
            print(f"\nRAG检索结果 (query='{args.query}'):")
            print(f"命中: {len(results)} 条")
            for i, r in enumerate(results, 1):
                src = r["metadata"].get("file_name", "未知")
                print(f"\n[{i}] 来源: {src} | 距离: {r['distance']:.4f}")
                print(f"  {r['text'][:200]}")
        else:
            print("请指定 --query 或 --file")

    elif args.command == "status":
        from src.rag.vector_store import vector_store
        from pathlib import Path as _Path

        print("ChromaDB状态:")
        print(f"  路径: {vector_store._persist_dir}")
        collections = vector_store.list_collections()
        if not collections:
            print("  无collection（未建索引）")
        for name in collections:
            col = vector_store.get_or_create_collection(name.replace("contract_", ""))
            print(f"  {name}: {col.count()} 条")
        print(f"\n知识库目录:")
        kb_dir = _Path(config.get("paths.knowledge_base", "knowledge_base"))
        if not kb_dir.is_absolute():
            kb_dir = _Path(__file__).parent / kb_dir
        for subdir in sorted(kb_dir.iterdir()):
            if subdir.is_dir():
                doc_files = [f for f in subdir.rglob("*") if f.is_file()]
                print(f"  {subdir.name}/: {len(doc_files)} 个文件")


if __name__ == "__main__":
    main()
