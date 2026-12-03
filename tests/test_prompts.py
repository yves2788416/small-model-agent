"""提示词渲染：用**真实配置文件**跑一遍。

这组测试是补一个只有跑真模型才会暴露的 bug：prompt 里的 JSON 示例
（``{"task_id": …}``）被 ``str.format()`` 当成占位符，直接 KeyError。
之前测试用的是内置默认模板，绕过了 config/prompts 里的真实文件，所以没抓到。
"""

from __future__ import annotations

import contextlib
from pathlib import Path

from smallagent.core.context import ContextManager
from smallagent.executor.action_executor import ActionExecutor
from smallagent.executor.tool_caller import ToolRegistry
from smallagent.llm.client import ScriptedLLM
from smallagent.memory.long_term import LongTermMemory
from smallagent.memory.reflection import ReflectionEngine
from smallagent.memory.short_term import ShortTermMemory
from smallagent.planner.task_decomposer import TaskDecomposer
from smallagent.prompting import render

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "config" / "prompts"


def test_render_leaves_unknown_braces_alone():
    text = render('任务：{task}\n{"a": 1}', task="X")
    assert text == '任务：X\n{"a": 1}'


def test_planner_prompt_renders_real_config():
    decomposer = TaskDecomposer(
        ScriptedLLM([]), prompt_path=str(PROMPTS / "planner.yaml")
    )

    messages = decomposer.build_messages(
        "读文件",
        ContextManager(),
        max_subtasks=3,
        tools=[
            {
                "name": "write_file",
                "description": "把文本写入沙箱目录",
                "parameters_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            }
        ],
    )

    system, user = messages[0]["content"], messages[1]["content"]
    assert "读文件" in user
    assert "{task}" not in user
    assert '"task_id"' in user  # JSON 示例必须原样保留
    assert "3" in system
    # 工具签名必须进 prompt：既要有名字，也要有参数名，否则模型会填空的 parameters
    assert "write_file(path, content)" in system


def test_executor_prompt_renders_real_config():
    llm = ScriptedLLM(["ok"])
    executor = ActionExecutor(
        llm, ToolRegistry(), prompt_path=str(PROMPTS / "executor.yaml")
    )

    executor._llm_execute("描述X", "read_file", {"path": "a.txt"}, "上下文Y")

    sent = llm.calls[0]["messages"][1]["content"]
    assert "描述X" in sent
    assert "a.txt" in sent
    assert "{description}" not in sent


def test_reflection_prompt_renders_real_config(tmp_path):
    llm = ScriptedLLM(["{}"])
    engine = ReflectionEngine(
        llm,
        ShortTermMemory(),
        LongTermMemory(persist_directory=str(tmp_path)),
        config_path=str(PROMPTS / "reflection.yaml"),
    )

    # 解析"{}"可能不完整，这里只关心渲染阶段不崩、模型确实被调用
    with contextlib.suppress(Exception):
        engine._llm_reflect("任务上下文")

    assert llm.calls, "反思阶段应该真的调用过模型"
    assert '"lessons_learned"' in llm.calls[0]["messages"][1]["content"]


def test_reflection_survives_failed_subtask(tmp_path):
    """失败的子任务 result 是 None，反思上下文不能因此 TypeError。"""
    llm = ScriptedLLM(['{"success": false, "analysis": "失败"}'])
    engine = ReflectionEngine(
        llm, ShortTermMemory(), LongTermMemory(persist_directory=str(tmp_path))
    )

    reflection = engine.reflect_on_task(
        task="写文件",
        result="",
        success=False,
        subtask_results=[
            {"task_id": "s1", "success": False, "result": None, "error": "缺少参数"}
        ],
    )

    assert llm.calls
    assert reflection is not None