"""检索层：向量确定性、排序、元数据过滤、阈值。"""

from __future__ import annotations

from smallagent.rag.embedding import HashingEmbedding
from smallagent.rag.retriever import Retriever
from smallagent.rag.vector_store import VectorStore


def make_store() -> VectorStore:
    return VectorStore(backend="memory", embedding=HashingEmbedding(dim=64))


def test_hashing_embedding_is_deterministic():
    embedding = HashingEmbedding(dim=16)
    first = embedding.embed(["asyncio 事件循环"])[0]
    second = embedding.embed(["asyncio 事件循环"])[0]

    assert first == second
    assert len(first) == 16


def test_search_ranks_relevant_document_first():
    store = make_store()
    store.add_documents(
        ["python asyncio 异步编程", "今天天气不错", "chroma 向量数据库"],
        ids=["a", "b", "c"],
    )

    hits = store.search("asyncio 异步编程", k=2)

    assert hits, "应该至少有一条结果"
    assert hits[0]["content"] == "python asyncio 异步编程"
    assert hits[0]["score"] > 0


def test_metadata_filter():
    store = make_store()
    store.add_documents(
        ["甲文档", "乙文档"], metadatas=[{"lang": "zh"}, {"lang": "en"}], ids=["1", "2"]
    )

    hits = store.search("乙文档", k=5, filter_dict={"lang": "en"})

    assert [hit["content"] for hit in hits] == ["乙文档"]


def test_empty_store_returns_nothing():
    assert make_store().search("任何问题") == []


def test_clear_empties_store():
    store = make_store()
    store.add_documents(["一条"], ids=["1"])
    assert store.count() == 1
    store.clear()
    assert store.count() == 0


def test_chinese_text_is_retrievable():
    """中文没有空格，分词必须按字切 2-gram，否则整段会变成一个词。"""
    store = make_store()
    store.add_documents(
        ["文件工具的沙箱只允许访问指定目录", "今天天气不错"], ids=["a", "b"]
    )

    hits = store.search("沙箱 目录", k=1)

    assert hits
    assert "沙箱" in hits[0]["content"]


def test_retriever_filters_by_score_threshold():
    store = make_store()
    store.add_documents(["python asyncio 异步编程"], ids=["a"])

    strict = Retriever(vector_store=store, k=3, score_threshold=0.99)
    assert strict.retrieve("asyncio") == []

    loose = Retriever(vector_store=store, k=3, score_threshold=0.0)
    assert len(loose.retrieve("asyncio")) == 1
    assert "python asyncio" in loose.retrieve_as_context("asyncio")