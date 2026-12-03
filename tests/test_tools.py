"""工具层：文件沙箱是这里最重要的测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from smallagent.executor.tool_caller import (
    ToolError,
    ToolRegistry,
    create_default_registry,
    resolve_in_sandbox,
)


@pytest.fixture
def registry(tmp_path: Path) -> ToolRegistry:
    return create_default_registry(allowed_paths=["./workspace"], root=tmp_path)


def test_blocks_parent_directory_escape(registry: ToolRegistry) -> None:
    with pytest.raises(ToolError, match="路径越界"):
        registry.call("read_file", path="../../etc/passwd")


def test_blocks_absolute_path_outside_sandbox(registry: ToolRegistry, tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("机密", encoding="utf-8")
    with pytest.raises(ToolError, match="路径越界"):
        registry.call("read_file", path=str(outside))


def test_write_then_read_inside_sandbox(registry: ToolRegistry) -> None:
    registry.call("write_file", path="workspace/notes/day1.txt", content="hello")
    assert registry.call("read_file", path="workspace/notes/day1.txt") == "hello"


def test_list_dir(registry: ToolRegistry) -> None:
    registry.call("write_file", path="workspace/a.txt", content="x")
    listing = registry.call("list_dir", path="workspace")
    assert "a.txt" in listing


def test_search_knowledge_requires_retriever(registry: ToolRegistry) -> None:
    with pytest.raises(ToolError, match="知识库未初始化"):
        registry.call("search_knowledge", query="任何问题")


def test_unknown_tool_raises(tmp_path: Path) -> None:
    registry = create_default_registry(allowed_paths=["./workspace"], root=tmp_path)
    with pytest.raises(ToolError, match="工具不存在"):
        registry.call("rm_rf", path="/")


def test_resolve_keeps_child_inside(tmp_path: Path) -> None:
    root = (tmp_path / "workspace").resolve()
    root.mkdir()
    resolved = resolve_in_sandbox("workspace/sub/file.txt", [root], tmp_path)
    assert root in resolved.parents


def test_registry_supports_contains_and_len() -> None:
    registry = ToolRegistry()
    registry.register("echo", lambda text: text, "回显")
    assert "echo" in registry
    assert len(registry) == 1
    assert registry.call("echo", text="hi") == "hi"