"""提示词模板渲染。

为什么不直接用 ``str.format()``：我们的 prompt 里带着 JSON 示例
（``{"task_id": "…", "subtasks": [...]}``），``format`` 会把这些大括号当成占位符，
真实跑起来直接 ``KeyError: '\\n  "task_id"'``。这个 bug 只在跑真模型时才暴露。

所以这里只替换**我们明确知道**的占位符，其余内容原样保留。
"""

from __future__ import annotations

from typing import Any


def render(template: str, **values: Any) -> str:
    """把 ``{key}`` 换成对应值，其余大括号不动。"""
    if not template:
        return ""
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered