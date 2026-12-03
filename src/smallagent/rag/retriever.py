"""
检索器 - RAG 检索引擎
"""

from typing import Any, Dict, List, Optional
from ..logging import get_logger

from .vector_store import VectorStore

logger = get_logger(__name__)


class Retriever:
    """
    RAG 检索器
    
    职责：
    1. 接收查询
    2. 从向量存储中检索相关文档
    3. 对结果进行重排序和过滤
    4. 返回增强后的上下文
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        k: int = 5,
        score_threshold: float = 0.5
    ):
        self.vector_store = vector_store
        self.k = k
        self.score_threshold = score_threshold
    
    def retrieve(self, query: str) -> List[Dict]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
        
        Returns:
            检索结果列表
        """
        results = self.vector_store.search(query, k=self.k)
        
        # 过滤低分结果
        filtered = [r for r in results if r.get("score", 0) >= self.score_threshold]
        
        logger.info(f"检索到 {len(results)} 个结果，过滤后 {len(filtered)} 个")
        
        return filtered
    
    def retrieve_as_context(self, query: str) -> str:
        """
        检索并格式化为 LLM 上下文
        
        Args:
            query: 查询文本
        
        Returns:
            格式化的上下文字符串
        """
        results = self.retrieve(query)
        
        if not results:
            return ""
        
        parts = ["=== 检索到的相关知识 ==="]
        for i, r in enumerate(results, 1):
            content = r.get("content", "")
            source = r.get("metadata", {}).get("source", "未知")
            score = r.get("score", 0)
            parts.append(f"\n[{i}] (来源: {source}, 相关度: {score:.2f})")
            parts.append(content)
        
        parts.append("\n=== 请基于以上知识回答问题 ===")
        
        return "\n".join(parts)
    
    def retrieve_with_rerank(self, query: str, reranker=None) -> List[Dict]:
        """
        检索并重排序
        
        Args:
            query: 查询文本
            reranker: 重排序器（可选）
        
        Returns:
            重排序后的结果
        """
        results = self.retrieve(query)
        
        if reranker and results:
            try:
                results = reranker.rerank(query, results)
            except Exception as e:
                logger.warning(f"重排序失败: {e}")
        
        return results
