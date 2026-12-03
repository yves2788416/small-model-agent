"""记忆层：窗口溢出、落盘、重启后还能读回来。"""

from __future__ import annotations

from pathlib import Path

from smallagent.memory.long_term import LongTermMemory
from smallagent.memory.short_term import ShortTermMemory


def test_short_term_keeps_only_recent_turns():
    memory = ShortTermMemory(max_entries=2, max_turns=2)
    for index in range(5):
        memory.add_turn("user", f"消息 {index}")

    turns = memory.get_recent_turns(10)

    assert len(turns) == 2
    assert turns[-1]["content"] == "消息 4"


def test_short_term_export_is_readable():
    memory = ShortTermMemory()
    memory.add_turn("user", "我想学 asyncio")
    memory.set_working("topic", "asyncio")

    exported = memory.export_for_llm()

    assert "我想学 asyncio" in exported
    assert "topic" in exported


def test_long_term_persists_to_disk(tmp_path: Path):
    store = LongTermMemory(persist_directory=str(tmp_path))
    store.store("asyncio 事件循环的基础用法", category="knowledge", tags=["python"])
    store.store_experience("读取配置文件", "成功", success=True, lessons=["先检查文件是否存在"])

    assert (tmp_path / "memories.json").is_file()

    reloaded = LongTermMemory(persist_directory=str(tmp_path))
    assert len(reloaded.memories) == 2

    hits = reloaded.search("asyncio")
    assert hits and "asyncio" in hits[0]["content"]


def test_long_term_categories(tmp_path: Path):
    store = LongTermMemory(persist_directory=str(tmp_path))
    store.store_experience("任务A", "成功", success=True)
    store.store_experience("任务B", "失败", success=False)

    assert len(store.get_by_category("success")) == 1
    assert len(store.get_by_category("failure")) == 1