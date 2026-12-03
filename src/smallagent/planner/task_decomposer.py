"""任务规划器：调用模型把一句话拆成可执行的子任务。

跟原版最大的区别是**失败是显式的**：模型返回的不是合法 JSON 时，
不再悄悄返回一个空计划（那样 Agent 会"成功"地什么都不做），
而是退回单任务计划，并在 ``plan["degraded"]`` 上打标记，
让上层和测试都能看出来这一步降级了。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.context import ContextManager
from ..logging import get_logger
from ..prompting import render

logger = get_logger(__name__)

DEFAULT_PROMPT: Dict[str, str] = {
    "system": "你是一个智能任务规划器。请把复杂任务分解为可独立执行的子任务，子任务不超过 {max_subtasks} 个。",
    "user": (
        "任务：{task}\n\n上下文：\n{context}\n\n"
        "只输出 JSON，字段：task_id / original_task / subtasks / execution_order。"
    ),
}

REQUIRED_FIELDS = ("task_id", "subtasks", "execution_order")


class TaskDecomposer:
    """把自然语言任务拆成子任务列表。"""

    def __init__(
        self,
        llm_client,
        prompt_path: Optional[str] = None,
        max_subtasks: int = 10,
    ) -> None:
        self.llm_client = llm_client
        self.max_subtasks = max_subtasks
        self.prompt = self._load_prompt(prompt_path)

    def _load_prompt(self, prompt_path: Optional[str]) -> Dict[str, str]:
        if not prompt_path:
            return dict(DEFAULT_PROMPT)
        path = Path(prompt_path)
        if not path.is_file():
            logger.warning(f"找不到 prompt 文件 {path}，改用内置模板")
            return dict(DEFAULT_PROMPT)
        try:
            import yaml

            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"读取 prompt 文件失败（{exc}），改用内置模板")
            return dict(DEFAULT_PROMPT)
        return {**DEFAULT_PROMPT, **{k: v for k, v in data.items() if isinstance(v, str)}}

    @staticmethod
    def format_tools(tools: Optional[List[Any]]) -> str:
        """把工具清单渲染成 prompt 里能读的签名，例如：

        - write_file(path, content)：把文本写入沙箱目录

        参数名后面带 ``?`` 表示可选。不给出参数名，模型就会照着示例
        填一个空的 ``parameters: {}``，工具调用必然失败。
        """
        if not tools:
            return "（无）"
        lines: List[str] = []
        for tool in tools:
            if isinstance(tool, str):
                lines.append(f"- {tool}")
                continue
            schema = tool.get("parameters_schema") or {}
            properties = list((schema.get("properties") or {}).keys())
            required = set(schema.get("required") or [])
            params = (
                ", ".join(f"{name}{'' if name in required else '?'}" for name in properties)
                or "无参数"
            )
            lines.append(f"- {tool.get('name', '?')}({params})：{tool.get('description', '')}")
        return "\n".join(lines)

    def build_messages(
        self,
        task: str,
        context: ContextManager,
        max_subtasks: Optional[int] = None,
        tools: Optional[List[Any]] = None,
    ) -> List[Dict[str, str]]:
        limit = max_subtasks or self.max_subtasks
        context_str = context.get_context_string() if context else ""
        system = render(
            self.prompt["system"],
            max_subtasks=limit,
            tools=self.format_tools(tools),
        )
        user = render(
            self.prompt["user"], task=task, context=context_str, max_subtasks=limit
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def decompose(
        self,
        task: str,
        context: Optional[ContextManager] = None,
        max_subtasks: Optional[int] = None,
        tools: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """返回任务计划。失败时返回 ``degraded=True`` 的单任务计划。"""
        messages = self.build_messages(task, context, max_subtasks, tools)
        try:
            response = self.llm_client.chat(
                messages, temperature=0.7, max_tokens=4096
            )
            plan = self._extract_json(response)
            plan = self._normalize(plan, task)
            problems = self._validate(plan)
            if problems:
                raise ValueError("计划不合法：" + "; ".join(problems))
            plan["degraded"] = False
            logger.info(f"任务分解完成，共 {len(plan['subtasks'])} 个子任务")
            return plan
        except Exception as exc:  # noqa: BLE001 - 规划失败不应该让整个 Agent 崩
            logger.warning(f"任务分解失败，降级为单任务计划：{exc}")
            return self.fallback_plan(task, str(exc))

    @staticmethod
    def _extract_json(response: str) -> Dict[str, Any]:
        """从模型输出里抠出 JSON（容忍 ```json 围栏和前后废话）。"""
        if not isinstance(response, str) or not response.strip():
            raise ValueError("模型返回为空")

        text = response.strip()
        if "```" in text:
            blocks = text.split("```")
            for block in blocks:
                candidate = block.strip()
                if candidate.lower().startswith("json"):
                    candidate = candidate[4:].strip()
                if candidate.startswith("{"):
                    text = candidate
                    break

        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"没有找到 JSON 对象：{response[:120]}")

        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 解析失败：{exc}") from exc

        if not isinstance(parsed, dict):
            raise ValueError("JSON 顶层必须是对象")
        return parsed

    def _normalize(self, plan: Dict[str, Any], task: str) -> Dict[str, Any]:
        """补齐缺省字段，并让 execution_order 与 subtasks 对齐。"""
        plan.setdefault("task_id", "task_001")
        plan.setdefault("original_task", task)

        subtasks: List[Dict[str, Any]] = []
        for index, item in enumerate(plan.get("subtasks") or []):
            if not isinstance(item, dict):
                continue
            item.setdefault("id", f"subtask_{index + 1:03d}")
            item.setdefault("description", "")
            item.setdefault("tool", "default")
            item.setdefault("parameters", {})
            subtasks.append(item)
        plan["subtasks"] = subtasks

        known = [item["id"] for item in subtasks]
        order = [sid for sid in (plan.get("execution_order") or []) if sid in known]
        order += [sid for sid in known if sid not in order]
        plan["execution_order"] = order
        return plan

    @staticmethod
    def _validate(plan: Dict[str, Any]) -> List[str]:
        problems = [f"缺少字段 {field}" for field in REQUIRED_FIELDS if field not in plan]
        if not plan.get("subtasks"):
            problems.append("subtasks 为空")
        for item in plan.get("subtasks") or []:
            if not item.get("description"):
                problems.append(f"子任务 {item.get('id')} 缺少 description")
        return problems

    def fallback_plan(self, task: str, reason: str = "") -> Dict[str, Any]:
        """把整个任务当成一个子任务去执行。"""
        return {
            "task_id": "task_fallback",
            "original_task": task,
            "subtasks": [
                {
                    "id": "subtask_001",
                    "description": task,
                    "tool": "default",
                    "parameters": {},
                    "depends_on": [],
                }
            ],
            "execution_order": ["subtask_001"],
            "degraded": True,
            "degraded_reason": reason,
        }