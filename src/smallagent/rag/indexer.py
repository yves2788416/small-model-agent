"""
索引器 - 文档分块和索引构建
"""

import os
import glob
from typing import Dict, List, Optional
from ..logging import get_logger

from .vector_store import VectorStore

logger = get_logger(__name__)


class DocumentIndexer:
    """
    文档索引器
    
    职责：
    1. 读取各种格式的文档
    2. 文本分块（chunking）
    3. 构建向量索引
    4. 增量更新索引
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def index_directory(
        self,
        directory: str,
        extensions: List[str] = None
    ) -> int:
        """
        索引整个目录
        
        Args:
            directory: 目录路径
            extensions: 文件扩展名过滤
        
        Returns:
            索引的文档数
        """
        if extensions is None:
            extensions = [".txt", ".md", ".py", ".json", ".yaml"]
        
        all_docs = []
        all_metas = []
        all_ids = []
        
        for ext in extensions:
            pattern = os.path.join(directory, f"**/*{ext}")
            files = glob.glob(pattern, recursive=True)
            
            for filepath in files:
                try:
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                    
                    # 分块
                    chunks = self._chunk_text(content)
                    
                    for i, chunk in enumerate(chunks):
                        doc_id = f"{os.path.basename(filepath)}_chunk_{i}"
                        all_docs.append(chunk)
                        all_metas.append({
                            "source": filepath,
                            "chunk_index": i,
                            "total_chunks": len(chunks),
                            "filename": os.path.basename(filepath)
                        })
                        all_ids.append(doc_id)
                    
                    logger.debug(f"索引文件: {filepath} ({len(chunks)} 块)")
                    
                except Exception as e:
                    logger.error(f"索引文件失败 {filepath}: {e}")
        
        if all_docs:
            self.vector_store.add_documents(all_docs, all_metas, all_ids)
            logger.info(f"索引完成: {len(all_docs)} 个文档块")
        
        return len(all_docs)
    
    def index_text(self, text: str, source: str = "manual") -> int:
        """
        索引单段文本
        
        Args:
            text: 文本内容
            source: 来源标识
        
        Returns:
            索引的块数
        """
        chunks = self._chunk_text(text)
        
        docs = chunks
        metas = [
            {"source": source, "chunk_index": i, "total_chunks": len(chunks)}
            for i in range(len(chunks))
        ]
        ids = [f"{source}_chunk_{i}" for i in range(len(chunks))]
        
        self.vector_store.add_documents(docs, metas, ids)
        return len(chunks)
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        文本分块
        
        策略：
        1. 优先按段落分割
        2. 段落过长时按句子分割
        3. 保持 chunk_overlap 重叠
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        # 先按段落分割
        paragraphs = text.split("\n\n")
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # 如果当前段落本身就超过 chunk_size，需要进一步分割
            if len(para) > self.chunk_size:
                # 先保存当前累积的内容
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # 按句子分割长段落
                sentences = self._split_sentences(para)
                for sent in sentences:
                    if len(current_chunk) + len(sent) <= self.chunk_size:
                        current_chunk += sent + " "
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sent + " "
            else:
                if len(current_chunk) + len(para) <= self.chunk_size:
                    current_chunk += para + "\n\n"
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = para + "\n\n"
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # 添加重叠
        if self.chunk_overlap > 0 and len(chunks) > 1:
            chunks = self._add_overlap(chunks)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """按句子分割"""
        import re
        # 支持中英文句子分割
        sentences = re.split(r'(?<=[.!?。！？])\s+', text)
        return [s for s in sentences if s.strip()]
    
    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """添加块间重叠"""
        if len(chunks) <= 1:
            return chunks
        
        result = [chunks[0]]
        
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = chunks[i]
            
            # 从前一个块的末尾取一部分作为重叠
            overlap_text = prev[-self.chunk_overlap:] if len(prev) > self.chunk_overlap else prev
            result.append(overlap_text + " " + curr)
        
        return result
