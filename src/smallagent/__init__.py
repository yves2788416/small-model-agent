"""small-model-agent：不靠训练模型，靠外部架构把 7B 小模型用出多步任务能力。"""

from .core.agent import AGIAgent, load_config

__version__ = "0.1.0"
__all__ = ["AGIAgent", "load_config", "__version__"]