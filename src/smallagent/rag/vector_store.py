"""向量存储：检索层的唯一入口。

对外只有四个方法：``add_documents`` / ``search`` / ``get_count`` / ``clear``。

后端有两个，行为一致：

- ``chroma``：装了 chromadb 就用它持久化到磁盘（默认）
- ``memory``：纯 Python 字典 + 余弦相似度，给测试和没装 chromadb 的机器兜底

注意：这里不调用 Chroma 自带的 embedding function。向量由上层
（``OllamaEmbedding`` 或 ``HashingEmbedding``）算好后传进来，
这样"换 embedding 模型"和"换存储"是两件独立的事，测试时也不会去下载模型。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..logging import get_logger
from .embedding import HashingEmbedding

logger = get_logger(__name__)


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class _MemoryBackend:
    """字典 + 余弦相似度。数据量小的时候够用，主要是为了可测试。"""

    name = "memory"

    def __init__(self) -> None:
        self._rows: Dict[str, Dict[str, Any]] = {}

    def add(self, ids, documents, embeddings, metadatas) -> None:
        for i, doc_id in enumerate(ids):
            self._rows[doc_id] = {
                "document": documents[i],
                "embedding": embeddings[i],
                "metadata": metadatas[i],
            }

    def query(self, embedding: List[float], k: int, where: Optional[Dict] = None):
        candidates = list(self._rows.values())
        if where:
            candidates = [
                row
                for row in candidates
                if all(row["metadata"].get(key) == value for key, value in where.items())
            ]
        scored = [
            (_cosine(embedding, row["embedding"]), row)
            for row in candidates
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._rows)

    def clear(self) -> None:
        self._rows.clear()


class _ChromaBackend:
    """ChromaDB 持久化后端。"""

    name = "chroma"

    def __init__(self, persist_directory: str, collection_name: str) -> None:
        import chromadb

        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids, documents, embeddings, metadatas) -> None:
        self._collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(self, embedding: List[float], k: int, where: Optional[Dict] = None):
        kwargs: Dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": max(1, k),
        }
        if where:
            kwargs["where"] = where
        result = self._collection.query(**kwargs)
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        rows = []
        for i, document in enumerate(documents):
            distance = distances[i] if i < len(distances) else 1.0
            rows.append(
                (
                    1.0 - float(distance),
                    {
                        "document": document,
                        "metadata": metadatas[i] if i < len(metadatas) else {},
                    },
                )
            )
        return rows

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )


class VectorStore:
    """向量库门面。"""

    def __init__(
        self,
        persist_directory: str = "./knowledge_base/index",
        collection_name: str = "knowledge_base",
        embedding=None,
        backend: str = "auto",
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding = embedding or HashingEmbedding()
        self._backend = self._make_backend(backend)

    def _make_backend(self, backend: str):
        if backend == "memory":
            return _MemoryBackend()
        if backend == "chroma":
            return _ChromaBackend(self.persist_directory, self.collection_name)
        # auto：能用 chroma 就用，不能就退回内存
        try:
            return _ChromaBackend(self.persist_directory, self.collection_name)
        except Exception as exc:  # noqa: BLE001 - 任何导入/初始化失败都退回内存
            logger.warning(f"ChromaDB 不可用，退回内存后端：{exc}")
            return _MemoryBackend()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        if not documents:
            return []
        n = len(documents)
        ids = ids or [f"doc_{i}" for i in range(n)]
        metadatas = metadatas or [{} for _ in range(n)]
        embeddings = self.embedding.embed(documents)
        self._backend.add(ids, documents, embeddings, metadatas)
        logger.debug(f"写入 {n} 条文档（后端={self.backend_name}）")
        return ids

    def search(
        self,
        query: str,
        k: int = 5,
        filter_dict: Optional[Dict] = None,
    ) -> List[Dict]:
        if not query or self.count() == 0:
            return []
        query_vector = self.embedding.embed([query])[0]
        rows = self._backend.query(query_vector, k, filter_dict)
        return [
            {
                "content": row["document"],
                "metadata": row.get("metadata") or {},
                "score": score,
                "distance": 1.0 - score,
            }
            for score, row in rows
        ]

    def count(self) -> int:
        return self._backend.count()

    def clear(self) -> None:
        self._backend.clear()