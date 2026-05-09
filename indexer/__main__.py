"""知识库索引命令行入口

用法:
    python -m indexer -t labor        # 索引劳动合同知识库
    python -m indexer -t sales        # 索引买卖合同知识库
    python -m indexer --all           # 索引全部知识库
"""

import argparse
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils.config_loader import config


def main():
    parser = argparse.ArgumentParser(description="知识库索引工具")
    parser.add_argument(
        "--type", "-t",
        choices=["labor", "sales", "lease", "service"],
        help="合同类型",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="索引全部合同类型",
    )

    args = parser.parse_args()

    if not args.type and not args.all:
        parser.print_help()
        sys.exit(1)

    # 加载配置
    config.load(str(project_root / "config" / "settings.yaml"))

    from indexer.index import KnowledgeIndexer
    indexer = KnowledgeIndexer()

    if args.all:
        results = indexer.index_all()
        total = 0
        for ct, count in results.items():
            print(f"  {ct}: {count}个chunk")
            total += count
        print(f"\n全部索引完成: 共{total}个chunk")
    else:
        count = indexer.index(args.type)
        print(f"索引完成: {args.type}, {count}个chunk")


if __name__ == "__main__":
    main()
