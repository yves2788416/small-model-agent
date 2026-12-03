"""模型调用层：把 messages 变成字符串，别的什么都不做。

两种后端，都只依赖 ``requests``，不引入 langchain 之类的框架：

- ``ollama``：本地模型，走 ``/api/chat``（默认，也是这个项目的初衷）
- ``openai``：任何 OpenAI 兼容接口（DeepSeek / vLLM / Moonshot …），走 ``/v1/chat/completions``

上层（规划器、执行器、反思引擎）只认 ``LLM.chat()`` 这一个方法，
所以换模型、或者在测试里换成脚本化的假模型，都不需要改业务代码。
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

import requests


class LLMError(RuntimeError):
    """模型调用失败（网络、鉴权、返回格式都算）。"""


class LLM:
    """所有后端的公共接口。"""

    name: str = "base"

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """返回模型回复的纯文本。"""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<{type(self).__name__} name={self.name}>"


class OllamaLLM(LLM):
    """本机 Ollama。"""

    name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.3),
                "num_predict": kwargs.get("max_tokens", 2048),
            },
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(
                f"Ollama 调用失败（{self.base_url}，model={self.model}）：{exc}"
            ) from exc

        data = resp.json()
        content = (data.get("message") or {}).get("content")
        if content is None:
            raise LLMError(
                "Ollama 返回格式异常：" + json.dumps(data, ensure_ascii=False)[:200]
            )
        return content


class OpenAICompatibleLLM(LLM):
    """OpenAI 兼容接口（DeepSeek、vLLM、Moonshot 等都走这套）。"""

    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.deepseek.com/v1",
        api_key: str = "",
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        if not self.api_key:
            raise LLMError(
                f"provider=openai 需要在配置里填 api_key（或设置环境变量），当前 base_url={self.base_url}"
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.3),
            "max_tokens": kwargs.get("max_tokens", 2048),
            "stream": False,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(
                f"OpenAI 兼容接口调用失败（{self.base_url}，model={self.model}）：{exc}"
            ) from exc

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                "接口返回格式异常：" + json.dumps(data, ensure_ascii=False)[:200]
            ) from exc


class ScriptedLLM(LLM):
    """测试用：按顺序吐出预设回复，并记录每一轮收到的 messages。

    也可以传函数：``ScriptedLLM([lambda messages: ...])``，
    这样就能根据 prompt 内容决定回什么。
    """

    name = "scripted"

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if not self._responses:
            raise LLMError("ScriptedLLM 的预设回复用完了")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Callable):
            return item(messages)
        return item

    @property
    def call_count(self) -> int:
        return len(self.calls)


def build_llm(spec: Optional[Dict[str, Any]]) -> LLM:
    """按配置里的 ``models.xxx`` 段构造客户端。"""
    spec = spec or {}
    provider = (spec.get("provider") or "ollama").lower()

    if provider == "ollama":
        return OllamaLLM(
            model=spec.get("model") or "qwen2.5:7b",
            base_url=spec.get("base_url") or "http://127.0.0.1:11434",
        )

    if provider in ("openai", "deepseek"):
        api_key = (
            spec.get("api_key")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        return OpenAICompatibleLLM(
            model=spec.get("model") or "deepseek-chat",
            base_url=spec.get("base_url")
            or ("https://api.deepseek.com/v1" if provider == "deepseek" else ""),
            api_key=api_key,
        )

    raise LLMError(f"不支持的 provider：{provider}（可选 ollama / openai / deepseek）")