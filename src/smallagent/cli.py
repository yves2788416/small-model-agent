"""命令行入口。

    python -m smallagent info                 # 看当前配置、模型、工具、索引状态
    python -m smallagent run "把 README 摘要写进 workspace/summary.md"
    python -m smallagent chat                 # 交互对话
    python -m smallagent index                # 把 knowledge_base/documents 索引进向量库
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core.agent import AGIAgent
from .logging import get_logger
from .rag.embedding import HashingEmbedding

logger = get_logger(__name__)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="配置文件路径，默认 config/config.yaml")
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "chroma", "memory"],
        default="auto",
        help="向量后端；memory 是纯内存实现，适合快速验证",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="用纯 Python 哈希向量代替 Ollama embedding，没有模型也能跑检索",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smallagent", description="用外部架构补 7B 小模型能力的本地 Agent"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="打印配置与组件状态")
    _add_common(p_info)

    p_run = sub.add_parser("run", help="执行一个任务")
    _add_common(p_run)
    p_run.add_argument("task", help="任务描述")

    p_chat = sub.add_parser("chat", help="进入交互对话")
    _add_common(p_chat)

    p_index = sub.add_parser("index", help="把目录索引进知识库")
    _add_common(p_index)
    p_index.add_argument(
        "directory", nargs="?", default="knowledge_base/documents", help="要索引的目录"
    )
    p_index.add_argument(
        "--extensions", nargs="*", default=None, help="只索引这些扩展名，如 .md .txt"
    )
    return parser


def _make_agent(args: argparse.Namespace) -> AGIAgent:
    embedding = HashingEmbedding() if getattr(args, "offline", False) else None
    return AGIAgent(
        config_path=args.config,
        vector_backend=args.vector_backend,
        embedding=embedding,
    )


def cmd_info(args: argparse.Namespace) -> int:
    agent = _make_agent(args)
    print(json.dumps(agent.describe(), ensure_ascii=False, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    agent = _make_agent(args)
    result = agent.run(args.task)

    if result["degraded"]:
        print("[警告] 规划阶段降级为单任务，原因见 plan.degraded_reason", file=sys.stderr)
    if result.get("unverified"):
        print(
            f"[注意] {result['unverified']} 个子任务没有落到具体工具上，"
            "只是模型说它做了 —— 结果未经验证，请自行确认产物。",
            file=sys.stderr,
        )
    print(result["final_result"] or "(没有产出)")
    print(
        f"\n成功: {result['success']} | 子任务: {len(result['subtask_results'])} "
        f"| 耗时来源: {result['plan'].get('task_id')}",
        file=sys.stderr,
    )
    return 0 if result["success"] else 1


def cmd_chat(args: argparse.Namespace) -> int:
    agent = _make_agent(args)
    print("输入 quit 或 exit 退出。")
    while True:
        try:
            message = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if message.lower() in {"quit", "exit", "q"}:
            return 0
        if not message:
            continue
        try:
            print(f"助理: {agent.chat(message)}")
        except Exception as exc:  # noqa: BLE001 - 交互模式不该因为一次失败就退出
            print(f"[错误] {exc}", file=sys.stderr)


def cmd_index(args: argparse.Namespace) -> int:
    agent = _make_agent(args)
    directory = Path(args.directory)
    if not directory.is_absolute():
        directory = (agent.root / directory).resolve()
    if not directory.is_dir():
        print(f"目录不存在：{directory}", file=sys.stderr)
        return 1

    count = agent.indexer.index_directory(str(directory), args.extensions)
    print(f"已索引 {count} 条文档，当前库内共 {agent.vector_store.count()} 条")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = {
        "info": cmd_info,
        "run": cmd_run,
        "chat": cmd_chat,
        "index": cmd_index,
    }[args.command]
    return handler(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())