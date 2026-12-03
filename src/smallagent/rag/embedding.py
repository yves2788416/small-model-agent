"""向量化：把文本变成向量。

- ``OllamaEmbedding``：调本机 Ollama 的 ``/api/embeddings``（默认 ``nomic-embed-text``）
- ``HashingEmbedding``：纯 Python 的确定性哈希向量，不联网、不下载模型，
  用来跑测试和离线兜底。它当然不如真正的 embedding，但足以验证检索链路是通的。
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List

import requests

_CJK_RANGE = "\u4e00-\u9fff"
_TOKEN_RE = re.compile(rf"[A-Za-z0-9_]+|[{_CJK_RANGE}]+")
_CJK_FULL = re.compile(rf"^[{_CJK_RANGE}]+$")


class EmbeddingError(RuntimeError):
    """向量化失败。"""


class OllamaEmbedding:
    """通过 Ollama 拿向量。"""

    name = "ollama"

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            try:
                resp = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=self.timeout,
                )
                resp.raise_for_status()
            except requests.RequestException as exc:
                raise EmbeddingError(
                    f"Ollama 向量化失败（{self.base_url}，model={self.model}）：{exc}"
                ) from exc
            data = resp.json()
            vector = data.get("embedding")
            if not vector:
                raise EmbeddingError(f"Ollama 未返回 embedding：{data}")
            vectors.append(list(vector))
        return vectors


def _tokens(text: str):
    """把文本切成可哈希的 token。

    中文没有空格，按空格切会把整段变成一个词，等于检索不到任何东西。
    所以这里对连续汉字取 2-gram（"沙箱路径" → 沙箱/箱路/路径），英文数字按词切。
    """
    for match in _TOKEN_RE.finditer(text or ""):
        chunk = match.group(0)
        if _CJK_FULL.match(chunk):
            if len(chunk) == 1:
                yield chunk
            else:
                for index in range(len(chunk) - 1):
                    yield chunk[index : index + 2]
        else:
            yield chunk.lower()


class HashingEmbedding:
    """确定性哈希向量：同样的文本永远得到同样的向量，不需要任何模型。"""

    name = "hashing"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vector(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in _tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self.dim
            vec[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            # 空文本也给一个合法的单位向量，避免下游除零
            return [1.0] + [0.0] * (self.dim - 1)
        return [v / norm for v in vec]

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._vector(t) for t in texts]