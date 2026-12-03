"""把配置里用到的模型拉到本机 Ollama。

    python scripts/setup_ollama.py

只做一件事：逐个调用 ``/api/pull``，已经存在的模型会立刻返回。
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.yaml"


def collect_models(config: dict) -> list[tuple[str, str]]:
    """返回 [(模型名, base_url), ...]，去重。"""
    models = config.get("models") or {}
    wanted: list[tuple[str, str]] = []
    for key in ("planner", "executor", "embedding"):
        spec = models.get(key) or {}
        if (spec.get("provider") or "ollama").lower() != "ollama":
            continue
        name = spec.get("model")
        if name and all(name != existing for existing, _ in wanted):
            wanted.append((name, spec.get("base_url") or "http://127.0.0.1:11434"))
    return wanted


def main() -> int:
    if not CONFIG.is_file():
        print(f"找不到配置：{CONFIG}")
        return 1

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    targets = collect_models(config)
    if not targets:
        print("配置里没有需要拉取的 Ollama 模型")
        return 0

    for name, base_url in targets:
        base_url = base_url.rstrip("/")
        print(f"拉取 {name} （{base_url}）… 第一次可能要几分钟")
        try:
            resp = requests.post(
                f"{base_url}/api/pull",
                json={"model": name, "stream": False},
                timeout=1800,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"  失败：{exc}")
            print("  确认 Ollama 已经启动（开始菜单里打开它，托盘出现图标即可）")
            return 1
        print(f"  完成：{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())