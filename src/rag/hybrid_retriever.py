"""混合检索器：BM25（关键词） + 向量（语义） + RRF 融合

======================== 面试话术（核心亮点，必须能讲清楚） ========================

### 为什么不能用纯向量检索？
法律/合同文本的关键特点是术语精确匹配很重要。比如"违约金"和"违约赔偿金"
在语义向量空间里余弦相似度很高（都是 0.9+），但在法律实务中这两个词
对应的法条可能完全不同。纯向量检索会导致：

1. 召回偏差——只召回语义相似但法条不匹配的内容
2. 稀有词丢失——"第 X 条"、"不得"、"应当"这类法律关键词在嵌入模型中被稀释

### BM25 解决什么问题？
BM25 是经典的词频-逆文档频率算法，它：
- **精确匹配关键词**——"违约金"只匹配"违约金"，不会混淆"违约赔偿金"
- **对法律条文ID敏感**——"第563条"、"民法典"这类精确匹配
- **与向量检索互补**——一个看语义，一个看关键词

### RRF（Reciprocal Rank Fusion）为什么比加权求和好？
两种检索结果的分数不在同一量纲：
- 向量检索：余弦相似度，范围 [-1, 1] 或 [0, 1]
- BM25：词频加权和，范围 [0, +∞)，与文档长度相关

直接加权求和需要做分数归一化（min-max 或 z-score），但归一化依赖于
"假设返回结果里有足够多样本"——如果某次检索只返回了 3 个相关结果，
归一化后分数差异会失真。

RRF 绕开这个问题：不管原始分数，只看排名。
    RRF_score(d) = Σ 1 / (k + rank_i(d))
    其中 k=60（经验值），rank_i 是文档在第 i 个检索器中的排名

这样做的好处：
- 不需要关心原始分数的量纲
- 对异常值不敏感
- k=60 的物理意义：排名第 61 的文档贡献约等于 0

### 面试中可以主动提到的延伸
"如果资源允许，还可以加第三路检索——基于知识图谱的实体检索，
用合同中的当事人/标的/金额做实体链接，找到相关判例。"
"""

from src.rag.vector_store import vector_store
from src.utils.config_loader import config
from src.utils.logger import logger


class HybridRetriever:
    """
    混合检索器：BM25 + 向量，RRF 融合。

    使用方式：
        retriever = HybridRetriever()
        # 为指定合同类型构建 BM25 索引（从 ChromaDB 加载文档）
        retriever._ensure_bm25_index("labor")
        results = retriever.retrieve("labor", "违约金怎么算", top_k=10)
    """

    # RRF 常数。k=60 是学术界通用值，来自 TREC 实验的最佳实践。
    # 为什么是 60？因为排名第 60 的文档 RRF 得分约为 1/(60+60) ≈ 0.008，
    # 排名第 1 的文档得分约为 1/(60+1) ≈ 0.016，差距约 2 倍，合理。
    RRF_K = 60

    def __init__(self):
        self._top_k = config.get("rag.retrieval_top_k", 5)
        # BM25 召回数：向量检索的 top_k 通常不够覆盖，BM25 多召回一些候选
        self._bm25_top_k = config.get("rag.hybrid.bm25_top_k", 20)
        self._vector_top_k = config.get("rag.hybrid.vector_top_k", 10)
        self._bm25_indices: dict[str, "BM25Okapi"] = {}
        self._bm25_corpora: dict[str, list[str]] = {}
        self._bm25_id_maps: dict[str, list[str]] = {}  # BM25 索引位置 → ChromaDB ID

    # ============ BM25 索引管理 ============

    def _ensure_bm25_index(self, contract_type: str):
        """
        确保 BM25 索引已构建（惰性加载）。

        从 ChromaDB 中读取该合同类型的所有文档 chunk，
        用 jieba 分词后构建 BM25 索引。

        为什么从 ChromaDB 加载而不是单独存 BM25 索引文件？
        - ChromaDB 是唯一的真实数据源（single source of truth）
        - BM25 索引构建很快（几千个 chunk 几秒就够），不值得维护两份数据
        - 避免了索引文件和向量库不同步的问题
        """
        if contract_type in self._bm25_indices:
            return

        collection = vector_store.get_or_create_collection(contract_type)
        if collection.count() == 0:
            logger.warning(f"合同类型 {contract_type} 的向量库为空，BM25 索引不可用")
            return

        # 从 ChromaDB 拉取所有文档（metadata + documents）
        all_data = collection.get(include=["documents", "metadatas"])
        documents = all_data.get("documents", [])
        ids = all_data.get("ids", [])

        if not documents:
            logger.warning(f"合同类型 {contract_type} 无文档")
            return

        # 对中文文本分词
        # 为什么用 jieba？
        # 中文没有天然空格分隔，直接按字切会丢失"违约金"这种多字词。
        # jieba 是中文 NLP 标配分词工具，轻量、无外部依赖。
        try:
            import jieba
        except ImportError:
            # 如果 jieba 没装，用单字 ngram（2-gram）作为降级方案
            logger.warning("jieba 未安装，使用 2-gram 分词（效果会下降）")
            jieba = None

        def tokenize(text: str) -> list[str]:
            if jieba:
                # jieba 分词 + 去除停用标点
                tokens = jieba.lcut(text)
                return [t.strip() for t in tokens if t.strip() and len(t.strip()) > 0]
            else:
                # 降级：2-gram
                chars = [c for c in text if c.strip()]
                return [chars[i:i + 2] for i in range(len(chars) - 1)]

        corpus = [tokenize(doc) for doc in documents]

        from rank_bm25 import BM25Okapi
        self._bm25_indices[contract_type] = BM25Okapi(corpus)
        self._bm25_corpora[contract_type] = corpus
        # 保留 ChromaDB 的 doc ID 映射，方便调试和追溯
        self._bm25_id_maps[contract_type] = ids

        logger.info(
            f"BM25 索引构建完成: {contract_type}, "
            f"{len(corpus)} 个文档, "
            f"分词方式: {'jieba' if jieba else '2-gram'}"
        )

    # ============ 检索 ============

    def retrieve(self, contract_type: str, query: str, top_k: int = None) -> list[dict]:
        """
        混合检索：BM25 + 向量 → RRF 融合。

        Returns:
            [{"text": ..., "metadata": ..., "score": RRF分数, "sources": ["bm25", "vector"]}, ...]
        """
        k = top_k or self._top_k

        # 1. BM25 检索
        bm25_results = self._bm25_search(contract_type, query, self._bm25_top_k)

        # 2. 向量检索
        vector_results = self._vector_search(contract_type, query, self._vector_top_k)

        # 3. RRF 融合
        fused = self._rrf_fuse(bm25_results, vector_results, k)

        logger.info(
            f"混合检索: query='{query[:30]}...', "
            f"BM25={len(bm25_results)}条, "
            f"向量={len(vector_results)}条, "
            f"融合后={len(fused)}条"
        )
        return fused

    def retrieve_for_review(self, contract_type: str, contract_text: str) -> str:
        """
        为审查准备检索结果。

        用合同文本生成多个查询 → 各查询混合检索 → 去重 → 格式化。
        """
        # 先确保 BM25 索引就绪
        self._ensure_bm25_index(contract_type)

        queries = self._generate_queries(contract_text)
        all_results = []

        for query in queries:
            results = self.retrieve(contract_type, query, top_k=5)
            all_results.extend(results)

        # 去重
        seen = set()
        unique_results = []
        for r in all_results:
            key = r["text"][:100]
            if key not in seen:
                seen.add(key)
                unique_results.append(r)

        if not unique_results:
            return "暂无相关法规参考"

        # 按 RRF 分数排序
        unique_results.sort(key=lambda r: r.get("score", 0), reverse=True)

        formatted = []
        for i, r in enumerate(unique_results[:10], 1):
            source = r["metadata"].get("file_name", "未知来源")
            retrieval_sources = "+".join(r.get("sources", ["unknown"]))
            formatted.append(
                f"[{i}] 来源: {source} (检索: {retrieval_sources})\n{r['text']}"
            )

        return "\n\n".join(formatted)

    # ============ BM25 检索 ============

    def _bm25_search(self, contract_type: str, query: str, top_k: int) -> list[dict]:
        """BM25 关键词检索"""
        if contract_type not in self._bm25_indices:
            return []

        bm25 = self._bm25_indices[contract_type]
        ids = self._bm25_id_maps[contract_type]

        # BM25 需要对查询分词，否则中文查询会被当单个长字符串处理
        query_tokens = self._tokenize_query(query)

        try:
            scores = bm25.get_scores(query_tokens)
        except Exception:
            return []

        # 取 top_k
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_indices = ranked_indices[:top_k]

        # 从 ChromaDB 获取实际文档内容
        collection = vector_store.get_or_create_collection(contract_type)
        chroma_ids = [ids[i] for i in top_indices if i < len(ids)]
        if not chroma_ids:
            return []

        fetched = collection.get(
            ids=chroma_ids,
            include=["documents", "metadatas"],
        )

        results = []
        for i, idx in enumerate(top_indices):
            if idx >= len(ids):
                continue
            chroma_idx = chroma_ids.index(ids[idx]) if ids[idx] in chroma_ids else -1
            if chroma_idx >= 0:
                doc_text = fetched["documents"][chroma_idx] if fetched.get("documents") else ""
                metadata = fetched["metadatas"][chroma_idx] if fetched.get("metadatas") else {}
            else:
                continue

            results.append({
                "text": doc_text,
                "metadata": metadata,
                "bm25_score": float(scores[idx]),
                "bm25_rank": i + 1,
                "sources": ["bm25"],
            })

        return results

    # ============ 向量检索 ============

    def _vector_search(self, contract_type: str, query: str, top_k: int) -> list[dict]:
        """向量语义检索（复用现有 ChromaDB 逻辑）"""
        try:
            collection = vector_store.get_or_create_collection(contract_type)
            if collection.count() == 0:
                return []

            query_embedding = vector_store.embeddings.embed_query(query)
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, collection.count()),
                include=["documents", "metadatas", "distances"],
            )

            retrieved = []
            if results and results["documents"]:
                for i, doc in enumerate(results["documents"][0]):
                    retrieved.append({
                        "text": doc,
                        "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                        "distance": results["distances"][0][i] if results["distances"] else 0,
                        "sources": ["vector"],
                    })
            return retrieved
        except Exception as e:
            logger.error(f"向量检索失败: {e}")
            return []

    # ============ RRF 融合 ============

    def _rrf_fuse(
        self,
        bm25_results: list[dict],
        vector_results: list[dict],
        top_k: int,
    ) -> list[dict]:
        """
        RRF（Reciprocal Rank Fusion）融合两路检索结果。

        算法：
            RRF_score(d) = 1/(k + rank_bm25(d)) + 1/(k + rank_vector(d))

        只有一路检索返回的文档，另一路贡献为 0。

        面试重点：
        - 为什么不直接加权求和？因为 BM25 分数和余弦距离量纲不同
        - 为什么 k=60？学术界的经验值，让排名差异平滑，不会过度奖励排名第 1
        - 为什么不用学习排序（LTR）？LTR 需要标注数据，法律领域标注成本高
        """
        # 用文档文本的 MD5 前 100 字符做去重 key
        def make_key(text: str) -> str:
            import hashlib
            return hashlib.md5(text[:100].encode()).hexdigest()

        # 建立文档索引：key → 合并后的结果
        doc_map = {}

        # BM25 结果
        for rank, result in enumerate(bm25_results, 1):
            key = make_key(result["text"])
            doc_map[key] = {
                "text": result["text"],
                "metadata": result.get("metadata", {}),
                "sources": ["bm25"],
                "_rrf": 1.0 / (self.RRF_K + rank),
            }

        # 向量结果
        for rank, result in enumerate(vector_results, 1):
            key = make_key(result["text"])
            rrf_score = 1.0 / (self.RRF_K + rank)
            if key in doc_map:
                doc_map[key]["_rrf"] += rrf_score
                doc_map[key]["sources"].append("vector")
            else:
                doc_map[key] = {
                    "text": result["text"],
                    "metadata": result.get("metadata", {}),
                    "sources": ["vector"],
                    "_rrf": rrf_score,
                }

        # 按 RRF 总分排序
        sorted_docs = sorted(doc_map.values(), key=lambda d: d["_rrf"], reverse=True)

        # 输出格式
        result = []
        for doc in sorted_docs[:top_k]:
            result.append({
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": round(doc["_rrf"], 6),
                "sources": doc["sources"],
            })

        return result

    # ============ 查询处理 ============

    def _tokenize_query(self, query: str) -> list[str]:
        """对查询分词（中文必须分词，否则 BM25 会把整段当单个词）"""
        try:
            import jieba
            return [t.strip() for t in jieba.lcut(query) if t.strip()]
        except ImportError:
            # 降级：2-gram
            chars = [c for c in query if c.strip()]
            return [chars[i:i + 2] for i in range(len(chars) - 1)] or chars

    @staticmethod
    def _generate_queries(contract_text: str) -> list[str]:
        """
        从合同文本生成多路查询。

        为什么要多路查询？
        只用合同全文当查询词，embedding 模型的上下文窗口不够（mxbai 最大 512 token），
        而且全文的语义信息被稀释。用合同的不同部分各查一次，能覆盖更多相关法规。
        """
        queries = []
        text_len = len(contract_text)

        # 开头（合同的标的/双方信息最密集）
        queries.append(contract_text[:100] if text_len > 100 else contract_text)

        # 中间部分（条款主体）
        if text_len > 500:
            mid = text_len // 2
            queries.append(contract_text[mid:mid + 100])

        # 标题/开头几行（合同类型信号）
        first_lines = contract_text.split("\n")[:3]
        queries.append("\n".join(first_lines))

        return queries


# 全局实例
hybrid_retriever = HybridRetriever()
