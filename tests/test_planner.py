"""规划器：JSON 解析、字段补全、以及"失败要显式降级"。"""

from __future__ import annotations

import json

from smallagent.core.context import ContextManager
from smallagent.llm.client import LLMError, ScriptedLLM
from smallagent.planner.task_decomposer import TaskDecomposer


def make_decomposer(responses):
    return TaskDecomposer(ScriptedLLM(list(responses)))


def test_parses_json_inside_code_fence():
    response = (
        "好的，计划如下：\n```json\n"
        '{"task_id": "t1", "subtasks": [{"id": "s1", "description": "读文件", '
        '"tool": "read_file", "parameters": {"path": "a.txt"}}], '
        '"execution_order": ["s1"]}\n```'
    )
    plan = make_decomposer([response]).decompose("读 a.txt", ContextManager())

    assert plan["degraded"] is False
    assert plan["execution_order"] == ["s1"]
    assert plan["subtasks"][0]["tool"] == "read_file"
    assert plan["subtasks"][0]["parameters"] == {"path": "a.txt"}


def test_fills_missing_execution_order():
    response = json.dumps(
        {
            "task_id": "t",
            "subtasks": [
                {"id": "a", "description": "第一步"},
                {"id": "b", "description": "第二步"},
            ],
        }
    )
    plan = make_decomposer([response]).decompose("两步任务", ContextManager())

    assert plan["execution_order"] == ["a", "b"]
    assert plan["subtasks"][1]["tool"] == "default"


def test_ignores_unknown_ids_in_execution_order():
    response = json.dumps(
        {
            "task_id": "t",
            "subtasks": [{"id": "a", "description": "存在"}],
            "execution_order": ["ghost", "a"],
        }
    )
    plan = make_decomposer([response]).decompose("任务", ContextManager())
    assert plan["execution_order"] == ["a"]


def test_degrades_on_unparseable_output():
    plan = make_decomposer(["抱歉，我无法完成这个任务。"]).decompose(
        "随便做点什么", ContextManager()
    )

    assert plan["degraded"] is True
    assert plan["subtasks"][0]["description"] == "随便做点什么"
    assert plan["degraded_reason"]


def test_degrades_on_empty_subtasks():
    response = json.dumps({"task_id": "t", "subtasks": [], "execution_order": []})
    plan = make_decomposer([response]).decompose("任务", ContextManager())
    assert plan["degraded"] is True


def test_degrades_when_llm_raises():
    plan = make_decomposer([LLMError("连接被拒绝")]).decompose("任务", ContextManager())
    assert plan["degraded"] is True
    assert "连接被拒绝" in plan["degraded_reason"]