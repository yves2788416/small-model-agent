"""Agent 主类：把规划 → 执行 → 汇总 → 反思 串成一条可观察的流水线。

设计上的两个取舍：

1. **依赖注入**。规划器/执行器用的模型、embedding、向量后端都可以从外面传进来。
   线上跑 Ollama，测试里换成 ``ScriptedLLM`` + ``HashingEmbedding``，
   于是"整条链路对不对"可以在没有 GPU、没有网络、没有模型的机器上验证。
2. **路径全部绝对化**。配置里的 ``./knowledge_base/index`` 这类相对路径，
   在构造时就按项目根目录解析掉，不再依赖"你从哪个目录启动"。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..executor.action_executor import ActionExecutor
from ..executor.tool_caller import create_default_registry
from ..llm.client import LLM, build_llm
from ..logging import get_logger
from ..memory.long_term import LongTermMemory
from ..memory.reflection import ReflectionEngine
from ..memory.short_term import ShortTermMemory
from ..planner.task_decomposer import TaskDecomposer
from ..rag.embedding import HashingEmbedding, OllamaEmbedding
from ..rag.indexer import DocumentIndexer
from ..rag.retriever import Retriever
from ..rag.vector_store import VectorStore
from .context import ContextManager

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """读配置。找不到文件就返回空字典，全部走代码里的默认值。"""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "config.yaml"
    if not path.is_file():
        logger.warning(f"配置文件不存在：{path}，使用默认配置")
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(root: Path, value: str) -> Path:
    """相对路径按项目根目录解析，绝对路径原样返回。"""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


class AGIAgent:
    """一个"用架构补能力"的本地 Agent。"""

    def __init__(
        self,
        config_path: Optional[str] = None,
        root: Optional[str | Path] = None,
        planner_llm: Optional[LLM] = None,
        executor_llm: Optional[LLM] = None,
        embedding: Any = None,
        vector_backend: str = "auto",
    ) -> None:
        self.root = Path(root).resolve() if root else PROJECT_ROOT
        self.config = load_config(config_path)

        models = self.config.get("models") or {}
        self.planner_llm = planner_llm or build_llm(models.get("planner"))
        self.executor_llm = executor_llm or build_llm(models.get("executor"))
        self.embedding = embedding or self._build_embedding(models.get("embedding") or {})

        rag_cfg = self.config.get("rag") or {}
        retrieval_cfg = rag_cfg.get("retrieval") or {}
        indexer_cfg = rag_cfg.get("indexer") or {}

        self.vector_store = VectorStore(
            persist_directory=str(
                resolve_path(
                    self.root,
                    (rag_cfg.get("vector_store") or {}).get(
                        "persist_directory", "./knowledge_base/index"
                    ),
                )
            ),
            collection_name=(rag_cfg.get("vector_store") or {}).get(
                "collection_name", "knowledge_base"
            ),
            embedding=self.embedding,
            backend=vector_backend,
        )
        threshold = float(retrieval_cfg.get("score_threshold", 0.5))
        if getattr(self.embedding, "name", "") == "hashing" and threshold > 0:
            logger.warning(
                "使用哈希向量兜底：它的余弦分数和真实 embedding 不可比，"
                "已把检索阈值降为 0（仅影响 --offline 模式）"
            )
            threshold = 0.0

        self.retriever = Retriever(
            vector_store=self.vector_store,
            k=int(retrieval_cfg.get("k", 5)),
            score_threshold=threshold,
        )
        self.indexer = DocumentIndexer(
            vector_store=self.vector_store,
            chunk_size=int(indexer_cfg.get("chunk_size", 500)),
            chunk_overlap=int(indexer_cfg.get("chunk_overlap", 50)),
        )

        tools_cfg = ((self.config.get("tools") or {}).get("file_system")) or {}
        self.tool_registry = create_default_registry(
            allowed_paths=tools_cfg.get("allowed_paths") or ["./workspace"],
            read_only_paths=tools_cfg.get("read_only_paths") or [],
            root=self.root,
            retriever=self.retriever,
        )

        memory_cfg = self.config.get("memory") or {}
        short_cfg = memory_cfg.get("short_term") or {}
        long_cfg = memory_cfg.get("long_term") or {}
        self.short_term_memory = ShortTermMemory(
            max_turns=int(short_cfg.get("max_turns", 10))
        )
        self.long_term_memory = LongTermMemory(
            persist_directory=str(
                resolve_path(
                    self.root,
                    long_cfg.get("persist_directory", "./data/memory/long_term"),
                )
            )
        )

        prompts = self.config.get("prompts") or {}
        self.context = ContextManager()
        self.planner = TaskDecomposer(
            llm_client=self.planner_llm,
            prompt_path=str(resolve_path(self.root, prompts["planner"]))
            if prompts.get("planner")
            else None,
            max_subtasks=int((self.config.get("planner") or {}).get("max_subtasks", 10)),
        )
        self.executor = ActionExecutor(
            llm_client=self.executor_llm,
            tool_registry=self.tool_registry,
            prompt_path=str(resolve_path(self.root, prompts["executor"]))
            if prompts.get("executor")
            else None,
            max_retries=int((self.config.get("executor") or {}).get("max_retries", 2)),
        )
        self.reflection = ReflectionEngine(
            llm_client=self.planner_llm,
            short_term_memory=self.short_term_memory,
            long_term_memory=self.long_term_memory,
            config_path=str(resolve_path(self.root, prompts["reflection"]))
            if prompts.get("reflection")
            else None,
        )
        self.reflection_enabled = bool(
            (memory_cfg.get("reflection") or {}).get("enabled", True)
        )

        logger.info(
            "Agent 就绪：planner=%s executor=%s embedding=%s vector=%s"
            % (
                getattr(self.planner_llm, "name", "?"),
                getattr(self.executor_llm, "name", "?"),
                getattr(self.embedding, "name", "?"),
                self.vector_store.backend_name,
            )
        )

    def _build_embedding(self, spec: Dict[str, Any]):
        provider = (spec.get("provider") or "ollama").lower()
        if provider in ("hashing", "offline"):
            return HashingEmbedding()
        return OllamaEmbedding(
            model=spec.get("model") or "nomic-embed-text",
            base_url=spec.get("base_url") or "http://127.0.0.1:11434",
        )

    # ------------------------------------------------------------------ #
    # 主流程
    # ------------------------------------------------------------------ #
    def run(self, task: str) -> Dict[str, Any]:
        """执行一个多步子任务。返回结构化结果，方便测试和上层调用。"""
        logger.info(f"开始任务：{task[:80]}")

        # 1) 检索
        rag_context = self.retriever.retrieve_as_context(task)
        if rag_context:
            self.context.add_turn("system", f"检索到的知识:\n{rag_context}")

        # 2) 历史经验
        experiences = self.reflection.get_relevant_experience(task)
        if experiences:
            joined = "\n".join(entry.get("content", "")[:100] for entry in experiences)
            self.context.add_turn("system", f"相关历史经验:\n{joined}")

        # 3) 规划（把工具签名告诉规划器，否则它会选对工具但填不出参数）
        plan = self.planner.decompose(
            task, self.context, tools=self.tool_registry.list_tools()
        )
        self.context.set_task(plan.get("task_id", "unknown"), task)

        # 4) 执行
        subtask_results: List[Dict[str, Any]] = []
        by_id = {item["id"]: item for item in plan.get("subtasks", [])}
        last_result: Any = None
        for subtask_id in plan.get("execution_order", []):
            subtask = by_id.get(subtask_id)
            if not subtask:
                continue
            result = self.executor.execute_with_retry(
                subtask,
                context_str=self.context.get_context_string(),
                previous_result=last_result,
            )
            if result.get("success"):
                last_result = result.get("result")
            subtask_results.append(result)
            self.context.add_turn(
                "assistant", f"执行 {subtask_id}: {result.get('result') or result.get('error')}"
            )
            self.short_term_memory.add_entry(
                content=f"子任务 {subtask_id}: {result.get('result') or result.get('error')}",
                entry_type="result",
                importance=0.6,
            )

        final_result = self._aggregate_results(subtask_results)
        success = bool(subtask_results) and all(
            item.get("success", False) for item in subtask_results
        )

        # 5) 反思
        reflection: Dict[str, Any] = {}
        if self.reflection_enabled:
            reflection = self.reflection.reflect_on_task(
                task=task,
                result=final_result,
                success=success,
                subtask_results=subtask_results,
            )

        unverified = [
            item
            for item in subtask_results
            if item.get("success") and not item.get("verified", False)
        ]

        return {
            "task": task,
            "plan": plan,
            "degraded": bool(plan.get("degraded")),
            "subtask_results": subtask_results,
            "final_result": final_result,
            "success": success,
            "unverified": len(unverified),
            "reflection": reflection,
        }

    @staticmethod
    def _aggregate_results(subtask_results: List[Dict[str, Any]]) -> str:
        parts = []
        for item in subtask_results:
            mark = "✓" if item.get("success") else "✗"
            detail = item.get("result") or item.get("error") or ""
            parts.append(f"{mark} {item.get('task_id')}: {detail}")
        return "\n".join(parts)

    def chat(self, message: str) -> str:
        """单轮对话：RAG 上下文 + 最近几轮记忆。"""
        self.short_term_memory.add_turn("user", message)

        context_parts = []
        rag_context = self.retriever.retrieve_as_context(message)
        if rag_context:
            context_parts.append(rag_context)
        recent = self.short_term_memory.export_for_llm()
        if recent:
            context_parts.append(recent)

        full_context = "\n\n".join(context_parts)
        response = self.executor_llm.chat(
            [
                {
                    "role": "system",
                    "content": "你是一个有帮助的 AI 助手。优先基于给定上下文回答，没有依据就直说。",
                },
                {
                    "role": "user",
                    "content": f"上下文:\n{full_context}\n\n问题: {message}",
                },
            ]
        )
        self.short_term_memory.add_turn("assistant", response)
        return response

    # ------------------------------------------------------------------ #
    # 状态
    # ------------------------------------------------------------------ #
    def save_state(self, directory: Optional[str] = None) -> Dict[str, str]:
        base = resolve_path(self.root, directory or "./data/state")
        base.mkdir(parents=True, exist_ok=True)
        context_path = base / "context.json"
        memory_path = base / "short_term_memory.json"
        self.context.save(str(context_path))
        self.short_term_memory.save(str(memory_path))
        return {"context": str(context_path), "memory": str(memory_path)}

    def load_state(self, directory: Optional[str] = None) -> bool:
        base = resolve_path(self.root, directory or "./data/state")
        context_path = base / "context.json"
        memory_path = base / "short_term_memory.json"
        loaded = False
        if context_path.is_file():
            self.context = ContextManager.load(str(context_path))
            loaded = True
        if memory_path.is_file():
            self.short_term_memory = ShortTermMemory.load(str(memory_path))
            loaded = True
        return loaded

    def describe(self) -> Dict[str, Any]:
        """给 CLI 用的自检信息。"""
        return {
            "root": str(self.root),
            "planner": getattr(self.planner_llm, "name", "?"),
            "executor": getattr(self.executor_llm, "name", "?"),
            "embedding": getattr(self.embedding, "name", "?"),
            "vector_backend": self.vector_store.backend_name,
            "documents": self.vector_store.count(),
            "tools": [tool["name"] for tool in self.tool_registry.list_tools()],
            "long_term_memories": len(self.long_term_memory.memories),
        }