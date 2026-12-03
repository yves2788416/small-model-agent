"""统一日志入口。

只用标准库 ``logging``，不额外引 loguru —— 这个项目要被别人 clone 下来跑，
少一个依赖就少一次安装失败。级别可以用环境变量 ``SMALLAGENT_LOG_LEVEL`` 调。
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def configure(level: str | None = None) -> None:
    """配置一次全局格式（重复调用无副作用）。"""
    global _CONFIGURED
    if _CONFIGURED:
        return

    resolved = (level or os.environ.get("SMALLAGENT_LOG_LEVEL") or "INFO").upper()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    root = logging.getLogger("smallagent")
    root.setLevel(getattr(logging, resolved, logging.INFO))
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """取一个带统一格式的 logger。"""
    configure()
    if not name.startswith("smallagent"):
        name = f"smallagent.{name}"
    return logging.getLogger(name)