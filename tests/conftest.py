"""测试夹具。

关键点：所有测试都在**没有 Ollama、没有网络、没有 GPU** 的环境里跑通 ——
模型换成 ``ScriptedLLM``（按剧本回话），向量换成 ``HashingEmbedding``（纯 Python），
存储换成内存后端。这样 CI 才有意义。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.yaml"


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """基于仓库配置派生一份测试配置：关掉反思，其余保持不变。"""
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
    config.setdefault("memory", {}).setdefault("reflection", {})["enabled"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def agent_factory(tmp_path: Path, config_path: Path):
    """造一个"参数可控"的 Agent。"""
    from smallagent.core.agent import AGIAgent
    from smallagent.llm.client import ScriptedLLM
    from smallagent.rag.embedding import HashingEmbedding

    def _make(planner_responses, executor_responses=("ok",)):
        return AGIAgent(
            config_path=str(config_path),
            root=tmp_path,
            planner_llm=ScriptedLLM(list(planner_responses)),
            executor_llm=ScriptedLLM(list(executor_responses)),
            embedding=HashingEmbedding(),
            vector_backend="memory",
        )

    return _make


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path