"""
上下文管理器 - 管理对话和任务上下文
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime
import json
import os


@dataclass
class TaskContext:
    """任务上下文"""
    task_id: str
    description: str
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationTurn:
    """对话轮次"""
    role: str  # user, assistant, system, tool
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContextManager:
    """上下文管理器"""
    
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.turns: List[ConversationTurn] = []
        self.current_task: Optional[TaskContext] = None
        self.variables: Dict[str, Any] = {}
    
    def add_turn(self, role: str, content: str, **metadata):
        """添加对话轮次"""
        turn = ConversationTurn(
            role=role,
            content=content,
            metadata=metadata
        )
        self.turns.append(turn)
        
        # 保持最大轮次数
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
    
    def set_task(self, task_id: str, description: str, **metadata):
        """设置当前任务"""
        self.current_task = TaskContext(
            task_id=task_id,
            description=description,
            metadata=metadata
        )
    
    def set_variable(self, key: str, value: Any):
        """设置上下文变量"""
        self.variables[key] = value
    
    def get_variable(self, key: str, default: Any = None) -> Any:
        """获取上下文变量"""
        return self.variables.get(key, default)
    
    def get_context_string(self) -> str:
        """获取上下文摘要字符串"""
        parts = []
        
        # 添加当前任务信息
        if self.current_task:
            parts.append(f"当前任务: {self.current_task.description}")
        
        # 添加最近对话
        recent_turns = self.turns[-5:]  # 最近 5 轮
        if recent_turns:
            parts.append("最近对话:")
            for turn in recent_turns:
                parts.append(f"  {turn.role}: {turn.content[:100]}...")
        
        # 添加关键变量
        if self.variables:
            parts.append("关键变量:")
            for key, value in list(self.variables.items())[:5]:
                parts.append(f"  {key}: {str(value)[:50]}")
        
        return "\n".join(parts)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "turns": [
                {
                    "role": t.role,
                    "content": t.content,
                    "timestamp": t.timestamp.isoformat(),
                    "metadata": t.metadata
                }
                for t in self.turns
            ],
            "current_task": {
                "task_id": self.current_task.task_id,
                "description": self.current_task.description,
                "created_at": self.current_task.created_at.isoformat(),
                "metadata": self.current_task.metadata
            } if self.current_task else None,
            "variables": self.variables
        }
    
    def save(self, filepath: str):
        """保存上下文到文件"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'ContextManager':
        """从文件加载上下文"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        ctx = cls()
        
        # 加载对话轮次
        for turn_data in data.get("turns", []):
            ctx.add_turn(
                role=turn_data["role"],
                content=turn_data["content"],
                **turn_data.get("metadata", {})
            )
        
        # 加载当前任务
        task_data = data.get("current_task")
        if task_data:
            ctx.current_task = TaskContext(
                task_id=task_data["task_id"],
                description=task_data["description"],
                metadata=task_data.get("metadata", {})
            )
        
        # 加载变量
        ctx.variables = data.get("variables", {})
        
        return ctx
    
    def clear(self):
        """清空上下文"""
        self.turns.clear()
        self.current_task = None
        self.variables.clear()
