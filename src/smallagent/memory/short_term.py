"""
短期记忆 - 管理当前会话上下文
"""

from typing import Any, Dict, List, Optional
from collections import deque
from datetime import datetime
import json
import os
from ..logging import get_logger

logger = get_logger(__name__)


class ShortTermMemory:
    """
    短期记忆系统
    
    特点：
    - 固定容量窗口（滑动窗口）
    - 存储当前会话的对话历史和中间结果
    - 支持按重要性标记
    - 会话结束后可选择持久化到长期记忆
    """
    
    def __init__(self, max_entries: int = 20, max_turns: int = 10):
        self.max_entries = max_entries
        self.max_turns = max_turns
        self.entries: deque = deque(maxlen=max_entries)
        self.turns: deque = deque(maxlen=max_turns)
        self.working_set: Dict[str, Any] = {}  # 当前工作变量
    
    def add_entry(self, content: str, entry_type: str = "observation", 
                  importance: float = 0.5, metadata: Dict = None):
        """
        添加记忆条目
        
        Args:
            content: 记忆内容
            entry_type: 类型 (observation, action, result, thought)
            importance: 重要性 0-1
            metadata: 额外元数据
        """
        entry = {
            "content": content,
            "type": entry_type,
            "importance": importance,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        self.entries.append(entry)
        logger.debug(f"短期记忆添加: [{entry_type}] {content[:50]}...")
    
    def add_turn(self, role: str, content: str):
        """添加对话轮次"""
        turn = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        self.turns.append(turn)
    
    def set_working(self, key: str, value: Any):
        """设置工作变量"""
        self.working_set[key] = value
    
    def get_working(self, key: str, default: Any = None) -> Any:
        """获取工作变量"""
        return self.working_set.get(key, default)
    
    def get_recent(self, n: int = 5) -> List[Dict]:
        """获取最近 N 条记忆"""
        return list(self.entries)[-n:]
    
    def get_recent_turns(self, n: int = 5) -> List[Dict]:
        """获取最近 N 轮对话"""
        return list(self.turns)[-n:]
    
    def search(self, query: str) -> List[Dict]:
        """简单关键词搜索"""
        results = []
        query_lower = query.lower()
        for entry in self.entries:
            if query_lower in entry["content"].lower():
                results.append(entry)
        return results
    
    def get_summary(self) -> str:
        """获取记忆摘要"""
        parts = []
        
        # 工作变量
        if self.working_set:
            parts.append("当前工作变量:")
            for k, v in list(self.working_set.items())[:5]:
                parts.append(f"  {k}: {str(v)[:80]}")
        
        # 最近操作
        recent = self.get_recent(3)
        if recent:
            parts.append("\n最近操作:")
            for entry in recent:
                parts.append(f"  [{entry['type']}] {entry['content'][:80]}")
        
        return "\n".join(parts)
    
    def export_for_llm(self) -> str:
        """导出为 LLM 可读格式"""
        context_parts = []
        
        # 对话历史
        if self.turns:
            context_parts.append("=== 对话历史 ===")
            for turn in self.get_recent_turns():
                context_parts.append(f"{turn['role']}: {turn['content']}")
        
        # 工作记忆
        if self.working_set:
            context_parts.append("\n=== 工作记忆 ===")
            for k, v in self.working_set.items():
                context_parts.append(f"{k}: {v}")
        
        # 最近事件
        if self.entries:
            context_parts.append("\n=== 最近事件 ===")
            for entry in self.get_recent(5):
                context_parts.append(f"[{entry['type']}] {entry['content']}")
        
        return "\n".join(context_parts)
    
    def clear(self):
        """清空短期记忆"""
        self.entries.clear()
        self.turns.clear()
        self.working_set.clear()
    
    def to_dict(self) -> Dict:
        """序列化"""
        return {
            "entries": list(self.entries),
            "turns": list(self.turns),
            "working_set": self.working_set
        }
    
    def save(self, filepath: str):
        """保存到文件"""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'ShortTermMemory':
        """从文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        mem = cls()
        for entry in data.get("entries", []):
            mem.entries.append(entry)
        for turn in data.get("turns", []):
            mem.turns.append(turn)
        mem.working_set = data.get("working_set", {})
        return mem
