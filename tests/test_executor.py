"""执行器：直接调用工具、走模型、失败重试。"""

from __future__ import annotations

from smallagent.executor.action_executor import ActionExecutor
from smallagent.executor.tool_caller import ToolRegistry
from smallagent.llm.client import LLMError, ScriptedLLM


def make_executor(llm_responses, registry=None, max_retries=2):
    registry = registry or ToolRegistry()
    return ActionExecutor(
        ScriptedLLM(list(llm_responses)), registry, max_retries=max_retries
    )


def test_direct_tool_call_is_used_when_tool_known():
    registry = ToolRegistry()
    registry.register("echo", lambda text: f"回显:{text}", "回显输入")

    result = make_executor([], registry).execute(
        {"id": "s1", "description": "回显", "tool": "echo", "parameters": {"text": "hi"}}
    )

    assert result["success"] is True
    assert result["method"] == "direct"
    assert result["result"] == "回显:hi"


def test_unknown_tool_falls_back_to_llm():
    result = make_executor(["模型给的答案"]).execute(
        {"id": "s1", "description": "自由发挥", "tool": "default", "parameters": {}}
    )

    assert result["success"] is True
    assert result["method"] == "llm"
    assert result["result"] == "模型给的答案"


def test_tool_failure_is_reported_not_raised():
    registry = ToolRegistry()
    registry.register("boom", lambda: 1 / 0, "总是失败")

    result = make_executor([], registry).execute(
        {"id": "s1", "description": "炸", "tool": "boom", "parameters": {}}
    )

    assert result["success"] is False
    assert "division by zero" in result["error"]


def test_previous_placeholder_is_substituted():
    """参数里的 {{previous}} 会被上一个子任务的结果替换。"""
    registry = ToolRegistry()
    registry.register("echo", lambda text: f"回显:{text}", "回显输入")
    executor = make_executor([], registry)

    result = executor.execute(
        {
            "id": "s2",
            "description": "把上一步结果写进去",
            "tool": "echo",
            "parameters": {"text": "{{previous}}"},
        },
        previous_result="上一步的产出",
    )

    assert result["success"] is True
    assert result["result"] == "回显:上一步的产出"


def test_retry_until_success():
    executor = make_executor([LLMError("第一次失败"), LLMError("第二次失败"), "第三次成功"])

    result = executor.execute_with_retry(
        {"id": "s1", "description": "写点东西", "tool": "default", "parameters": {}}
    )

    assert result["success"] is True
    assert result["attempts"] == 3
    assert result["result"] == "第三次成功"
    assert len(result["attempt_log"]) == 2


def test_retry_exhausted_returns_last_error():
    executor = make_executor([LLMError("一直不行")] * 3, max_retries=2)

    result = executor.execute_with_retry(
        {"id": "s1", "description": "注定失败", "tool": "default", "parameters": {}}
    )

    assert result["success"] is False
    assert result["attempts"] == 3
    assert "一直不行" in result["error"]