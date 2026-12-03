"""任务执行器：把单个子任务落到"调哪个工具、传什么参数"。

两条路：
- 子任务里写明了 ``tool`` 且工具存在 → 直接调用，确定性最高
- 否则退回让模型来决定怎么做（这条路径的可靠性取决于模型本身）

``execute_with_retry`` 负责重试，并且把每次失败的原因记进 ``attempts``，
排障时能看出是"工具写错了"还是"模型胡说了"。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..logging import get_logger
from ..prompting import render

logger = get_logger(__name__)

DEFAULT_PROMPT: Dict[str, str] = {
    "system": "你是一个精确的任务执行者。根据任务描述调用工具并返回结果，不要额外解释。",
    "user": "任务：{description}\n工具：{tool}\n参数：{parameters}\n上下文：{context}",
}


class ActionExecutor:
    """执行子任务，返回统一结构的结果字典。"""

    def __init__(
        self,
        llm_client,
        tool_registry,
        prompt_path: Optional[str] = None,
        max_retries: int = 2,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_retries = max_retries
        self.prompt = self._load_prompt(prompt_path)

    def _load_prompt(self, prompt_path: Optional[str]) -> Dict[str, str]:
        if not prompt_path:
            return dict(DEFAULT_PROMPT)
        path = Path(prompt_path)
        if not path.is_file():
            return dict(DEFAULT_PROMPT)
        try:
            import yaml

            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"读取执行器 prompt 失败（{exc}），改用内置模板")
            return dict(DEFAULT_PROMPT)
        return {**DEFAULT_PROMPT, **{k: v for k, v in data.items() if isinstance(v, str)}}

    def execute(
        self,
        subtask: Dict[str, Any],
        context_str: str = "",
        previous_result: Any = None,
    ) -> Dict[str, Any]:
        task_id = subtask.get("id", "unknown")
        description = subtask.get("description", "")
        tool_name = subtask.get("tool", "default")
        parameters = self._fill_previous(subtask.get("parameters") or {}, previous_result)

        logger.info(f"执行子任务 [{task_id}] {description[:60]}")

        # 路径 1：工具名明确 → 直接调用
        if tool_name and tool_name in self.tool_registry:
            try:
                output = self.tool_registry.call(tool_name, **parameters)
                return {
                    "task_id": task_id,
                    "success": True,
                    "result": output,
                    "method": "direct",
                    "verified": True,
                }
            except Exception as exc:  # noqa: BLE001
                logger.error(f"子任务 [{task_id}] 工具调用失败：{exc}")
                return {
                    "task_id": task_id,
                    "success": False,
                    "error": str(exc),
                    "result": None,
                    "method": "direct",
                    "verified": False,
                }

        # 路径 2：让模型决定怎么做
        try:
            output = self._llm_execute(description, tool_name, parameters, context_str)
            return {
                "task_id": task_id,
                "success": True,
                "result": output,
                "method": "llm",
                "verified": False,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error(f"子任务 [{task_id}] 模型执行失败：{exc}")
            return {
                "task_id": task_id,
                "success": False,
                "error": str(exc),
                "result": None,
                "method": "llm",
                "verified": False,
            }

    @staticmethod
    def _fill_previous(parameters: Dict[str, Any], previous_result: Any) -> Dict[str, Any]:
        """把参数里的 ``{{previous}}`` 换成上一个子任务的结果。

        这是个**显式约定**：规划阶段不知道上一步会产出什么，所以让模型把这个
        占位符写进参数里，执行时再替换。比"让模型猜上一步结果"可靠得多。
        """
        if previous_result is None:
            return parameters
        text = str(previous_result)
        return {
            key: value.replace("{{previous}}", text)
            if isinstance(value, str) and "{{previous}}" in value
            else value
            for key, value in parameters.items()
        }

    def _llm_execute(
        self,
        description: str,
        tool_name: str,
        parameters: Dict[str, Any],
        context_str: str,
    ) -> str:
        user_prompt = render(
            self.prompt["user"],
            description=description,
            tool=tool_name,
            parameters=json.dumps(parameters, ensure_ascii=False),
            context=context_str,
        )
        return self.llm_client.chat(
            [
                {"role": "system", "content": self.prompt["system"]},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
        )

    def execute_with_retry(
        self,
        subtask: Dict[str, Any],
        context_str: str = "",
        max_retries: Optional[int] = None,
        previous_result: Any = None,
    ) -> Dict[str, Any]:
        """失败重试，返回结果里带 ``attempts``。"""
        limit = self.max_retries if max_retries is None else max_retries
        attempts: List[Dict[str, Any]] = []

        for attempt in range(limit + 1):
            result = self.execute(subtask, context_str, previous_result)
            if result.get("success"):
                result["attempts"] = attempt + 1
                result["attempt_log"] = attempts
                return result
            attempts.append(
                {"attempt": attempt + 1, "error": result.get("error", "")}
            )
            logger.warning(
                f"子任务 [{subtask.get('id')}] 第 {attempt + 1} 次失败：{result.get('error')}"
            )

        last_error = attempts[-1]["error"] if attempts else "未知错误"
        return {
            "task_id": subtask.get("id"),
            "success": False,
            "error": f"重试 {limit} 次后仍失败：{last_error}",
            "result": None,
            "method": "retry",
            "verified": False,
            "attempts": len(attempts),
            "attempt_log": attempts,
        }