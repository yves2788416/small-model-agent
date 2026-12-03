"""工具注册表 + 默认工具。

这里有两件在"玩具项目"里经常被忽略、但在真实场景里必须做的事：

1. **文件沙箱，且读写权限分开。**
   配置里 ``allowed_paths`` 是可读可写目录，``read_only_paths`` 只读。
   相对路径一律相对**项目根目录**解析（不是相对沙箱目录，否则 ``workspace/a.md``
   会被拼成 ``workspace/workspace/a.md``），解析成绝对路径后再判断是否越界，
   所以 ``../`` 和符号链接都跳不出去。
2. **工具不许是假的。**
   ``search_knowledge`` 直接接到真正的检索器上；检索器没配置时它抛错，
   而不是返回一句"检索结果: 关于 xxx 的知识"糊弄过去。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..logging import get_logger

logger = get_logger(__name__)


class ToolError(RuntimeError):
    """工具调用失败（参数不对、路径越界、知识库未就绪……）。"""


class ToolRegistry:
    """工具注册表：名字 -> 函数 + 描述 + 参数 schema。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        func: Callable,
        description: str,
        parameters_schema: Optional[Dict] = None,
    ) -> None:
        self._tools[name] = {
            "name": name,
            "func": func,
            "description": description,
            "parameters_schema": parameters_schema or {},
        }
        logger.debug(f"注册工具: {name}")

    def get(self, name: str) -> Optional[Callable]:
        tool = self._tools.get(name)
        return tool["func"] if tool else None

    def list_tools(self) -> List[Dict]:
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters_schema": tool["parameters_schema"],
            }
            for tool in self._tools.values()
        ]

    def call(self, name: str, **kwargs: Any) -> Any:
        tool = self._tools.get(name)
        if not tool:
            raise ToolError(f"工具不存在: {name}")
        try:
            return tool["func"](**kwargs)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - 统一包成 ToolError
            raise ToolError(f"工具 {name} 执行失败: {exc}") from exc

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> Callable:
        func = self.get(name)
        if func is None:
            raise ToolError(f"工具不存在: {name}")
        return func

    def __len__(self) -> int:
        return len(self._tools)


def resolve_in_sandbox(
    path: str,
    roots: List[Path],
    base: Optional[Path] = None,
) -> Path:
    """把用户给的路径解析成绝对路径，并确认它落在 ``roots`` 之内。

    相对路径相对 ``base``（项目根）解析，不是相对沙箱目录 —— 这条很容易写错，
    写错的症状是 ``workspace/a.md`` 变成 ``workspace/workspace/a.md``。
    """
    if not roots:
        raise ToolError("没有配置任何允许目录，拒绝文件访问")

    anchor = (base or Path.cwd()).resolve()
    raw = Path(path).expanduser()
    candidate = raw if raw.is_absolute() else anchor / raw
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ToolError(f"无法解析路径 {path}: {exc}") from exc

    for root in roots:
        if resolved == root or root in resolved.parents:
            return resolved
    allowed = ", ".join(str(root) for root in roots)
    raise ToolError(f"路径越界：{path} 不在允许目录（{allowed}）内")


def _schema(**properties: str) -> Dict[str, Any]:
    """拼一个最小的 JSON Schema。"""
    return {
        "type": "object",
        "properties": {
            key: {"type": "string", "description": desc}
            for key, desc in properties.items()
        },
        "required": list(properties),
    }


def _to_roots(base: Path, values: Optional[List[str]]) -> List[Path]:
    roots: List[Path] = []
    for item in values or []:
        path = Path(item).expanduser()
        roots.append((path if path.is_absolute() else base / path).resolve())
    return roots


def create_default_registry(
    allowed_paths: Optional[List[str]] = None,
    read_only_paths: Optional[List[str]] = None,
    root: Optional[Path] = None,
    retriever: Any = None,
) -> ToolRegistry:
    """创建默认工具集。"""
    base = Path(root or Path.cwd()).resolve()
    write_roots = _to_roots(base, allowed_paths or ["./workspace"])
    read_roots = write_roots + _to_roots(base, read_only_paths)

    registry = ToolRegistry()

    def read_file(path: str) -> str:
        target = resolve_in_sandbox(path, read_roots, base)
        if not target.is_file():
            raise ToolError(f"不是文件或不存在: {path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def write_file(path: str, content: str) -> str:
        target = resolve_in_sandbox(path, write_roots, base)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"已写入 {target}"

    def list_dir(path: str = ".") -> str:
        target = resolve_in_sandbox(path, read_roots, base)
        if not target.is_dir():
            raise ToolError(f"不是目录: {path}")
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(entries) if entries else "(空目录)"

    def search_knowledge(query: str) -> str:
        if retriever is None:
            raise ToolError("知识库未初始化：请先运行 python -m smallagent index")
        context = retriever.retrieve_as_context(query)
        if not context:
            return f"没有检索到与「{query}」相关的内容"
        return context

    registry.register(
        "read_file",
        read_file,
        "读取只读目录或可写目录内的文本文件",
        _schema(path="相对项目根目录的路径，例如 workspace/a.md"),
    )
    registry.register(
        "write_file",
        write_file,
        "把文本写入可写目录（自动建父目录）",
        _schema(path="相对项目根目录的路径", content="要写入的正文"),
    )
    registry.register(
        "list_dir",
        list_dir,
        "列出目录下的条目",
        _schema(path="相对项目根目录的路径"),
    )
    registry.register(
        "search_knowledge",
        search_knowledge,
        "在本地知识库中做语义检索",
        _schema(query="检索问题"),
    )
    return registry