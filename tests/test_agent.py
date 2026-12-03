"""端到端：一句话任务 → 拆解 → 调工具 → 落盘，全程不联网。"""

from __future__ import annotations

import json


def plan_with(tool: str, parameters: dict) -> str:
    return json.dumps(
        {
            "task_id": "t1",
            "original_task": "测试任务",
            "subtasks": [
                {
                    "id": "s1",
                    "description": "执行子任务",
                    "tool": tool,
                    "parameters": parameters,
                }
            ],
            "execution_order": ["s1"],
        },
        ensure_ascii=False,
    )


def test_run_writes_file_through_tool(agent_factory, tmp_path):
    agent = agent_factory([plan_with("write_file", {"path": "out.txt", "content": "hi"})])

    result = agent.run("把结果写进文件")

    assert result["success"] is True
    assert result["degraded"] is False
    assert (tmp_path / "workspace" / "out.txt").read_text(encoding="utf-8") == "hi"
    assert len(result["subtask_results"]) == 1


def test_run_degrades_but_still_does_something(agent_factory):
    agent = agent_factory(["我拒绝输出 JSON"])

    result = agent.run("随便做点什么")

    assert result["degraded"] is True
    assert result["plan"]["degraded_reason"]
    # 降级后剩下的单任务会走「让模型执行」这条路径，而不是直接放弃
    assert result["success"] is True
    assert result["subtask_results"][0]["method"] == "llm"


def test_run_reports_tool_failure(agent_factory):
    agent = agent_factory([plan_with("read_file", {"path": "根本不存在.txt"})])

    result = agent.run("读一个不存在的文件")

    assert result["success"] is False
    assert "✗" in result["final_result"]


def test_sandbox_blocks_escape_through_agent(agent_factory, tmp_path):
    agent = agent_factory([plan_with("write_file", {"path": "../../evil.txt", "content": "x"})])

    result = agent.run("往沙箱外面写")

    assert result["success"] is False
    assert not (tmp_path.parent / "evil.txt").exists()


def test_chat_uses_injected_executor_model(agent_factory):
    agent = agent_factory([], executor_responses=["你好，我是本地模型"])

    assert agent.chat("你好") == "你好，我是本地模型"


def test_describe_reports_backends(agent_factory):
    agent = agent_factory([])

    info = agent.describe()

    assert info["vector_backend"] == "memory"
    assert "read_file" in info["tools"]
    assert info["planner"] == "scripted"


def test_reflection_can_be_switched_off(agent_factory):
    agent = agent_factory([plan_with("list_dir", {"path": "."})])

    result = agent.run("列一下目录")

    assert agent.reflection_enabled is False
    assert result["reflection"] == {}