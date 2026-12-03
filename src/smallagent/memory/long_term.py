"""
长期记忆 - 持久化存储经验和知识
"""

import json
import os
from typing import Any, Dict, List, Optional
from datetime import datetime
from ..logging import get_logger

logger = get_logger(__name__)


class LongTermMemory:
    """
    长期记忆系统
    
    特点：
    - 持久化存储到文件系统
    - 支持分类和标签
    - 基于相似度检索
    - 存储成功经验、失败教训、工具使用模式
    """
    
    def __init__(self, persist_directory: str = "./data/memory/long_term"):
        self.persist_directory = persist_directory
        self.memories: List[Dict] = []
        self.categories = {
            "success": [],      # 成功经验
            "failure": [],      # 失败教训
            "tool_usage": [],   # 工具使用模式
            "knowledge": [],    # 领域知识
            "pattern": []       # 行为模式
        }
        
        os.makedirs(persist_directory, exist_ok=True)
        self._load()
    
    def _load(self):
        """加载持久化记忆"""
        filepath = os.path.join(self.persist_directory, "memories.json")
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    self.memories = json.load(f)
                self._rebuild_categories()
                logger.info(f"加载了 {len(self.memories)} 条长期记忆")
            except Exception as e:
                logger.error(f"加载长期记忆失败: {e}")
                self.memories = []
    
    def _rebuild_categories(self):
        """重建分类索引"""
        for cat in self.categories:
            self.categories[cat] = []
        
        for mem in self.memories:
            cat = mem.get("category", "knowledge")
            if cat in self.categories:
                self.categories[cat].append(mem)
    
    def _save(self):
        """持久化到文件"""
        filepath = os.path.join(self.persist_directory, "memories.json")
        os.makedirs(self.persist_directory, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.memories, f, ensure_ascii=False, indent=2)
    
    def store(
        self,
        content: str,
        category: str = "knowledge",
        tags: List[str] = None,
        importance: float = 0.5,
        metadata: Dict = None
    ) -> str:
        """
        存储新记忆
        
        Args:
            content: 记忆内容
            category: 分类
            tags: 标签列表
            importance: 重要性 0-1
            metadata: 额外元数据
        
        Returns:
            记忆 ID
        """
        memory_id = f"mem_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(self.memories)}"
        
        memory = {
            "id": memory_id,
            "content": content,
            "category": category,
            "tags": tags or [],
            "importance": importance,
            "timestamp": datetime.now().isoformat(),
            "access_count": 0,
            "last_accessed": None,
            "metadata": metadata or {}
        }
        
        self.memories.append(memory)
        
        if category in self.categories:
            self.categories[category].append(memory)
        
        self._save()
        logger.info(f"存储长期记忆 [{category}]: {content[:50]}...")
        
        return memory_id
    
    def store_experience(
        self,
        task: str,
        outcome: str,
        success: bool,
        lessons: List[str] = None
    ) -> str:
        """存储任务经验"""
        category = "success" if success else "failure"
        content = f"任务: {task}\n结果: {outcome}"
        if lessons:
            content += f"\n经验: {'; '.join(lessons)}"
        
        return self.store(
            content=content,
            category=category,
            importance=0.8 if not success else 0.6,
            metadata={"task": task, "success": success}
        )
    
    def store_tool_pattern(
        self,
        tool_name: str,
        usage_pattern: str,
        success_rate: float
    ) -> str:
        """存储工具使用模式"""
        content = f"工具: {tool_name}\n模式: {usage_pattern}\n成功率: {success_rate:.1%}"
        return self.store(
            content=content,
            category="tool_usage",
            importance=0.7,
            metadata={"tool": tool_name, "success_rate": success_rate}
        )
    
    def search(
        self,
        query: str,
        category: str = None,
        limit: int = 5
    ) -> List[Dict]:
        """
        搜索记忆（关键词匹配）
        
        Args:
            query: 搜索查询
            category: 限定分类
            limit: 返回数量
        
        Returns:
            匹配的记忆列表
        """
        search_pool = self.categories.get(category, self.memories) if category else self.memories
        
        results = []
        query_lower = query.lower()
        query_terms = set(query_lower.split())
        
        for mem in search_pool:
            content_lower = mem["content"].lower()
            tags_lower = " ".join(mem.get("tags", [])).lower()
            
            # 计算匹配分数
            score = 0
            for term in query_terms:
                if term in content_lower:
                    score += 1
                if term in tags_lower:
                    score += 0.5
            
            # 加上重要性权重
            score += mem.get("importance", 0.5) * 0.5
            
            if score > 0:
                results.append((score, mem))
        
        # 按分数排序
        results.sort(key=lambda x: x[0], reverse=True)
        
        # 更新访问计数
        for _, mem in results[:limit]:
            mem["access_count"] = mem.get("access_count", 0) + 1
            mem["last_accessed"] = datetime.now().isoformat()
        
        self._save()
        
        return [mem for _, mem in results[:limit]]
    
    def get_by_category(self, category: str, limit: int = 10) -> List[Dict]:
        """按分类获取"""
        items = self.categories.get(category, [])
        # 按重要性排序
        items.sort(key=lambda x: x.get("importance", 0), reverse=True)
        return items[:limit]
    
    def get_recent(self, limit: int = 10) -> List[Dict]:
        """获取最近的记忆"""
        sorted_memories = sorted(
            self.memories,
            key=lambda x: x.get("timestamp", ""),
            reverse=True
        )
        return sorted_memories[:limit]
    
    def get_summary(self) -> str:
        """获取记忆摘要"""
        parts = [f"长期记忆统计: 共 {len(self.memories)} 条"]
        for cat, items in self.categories.items():
            if items:
                parts.append(f"  {cat}: {len(items)} 条")
        
        # 最近的经验
        recent = self.get_recent(3)
        if recent:
            parts.append("\n最近记忆:")
            for mem in recent:
                parts.append(f"  [{mem['category']}] {mem['content'][:60]}...")
        
        return "\n".join(parts)
    
    def delete(self, memory_id: str) -> bool:
        """删除记忆"""
        for i, mem in enumerate(self.memories):
            if mem["id"] == memory_id:
                removed = self.memories.pop(i)
                cat = removed.get("category", "knowledge")
                if cat in self.categories:
                    self.categories[cat] = [
                        m for m in self.categories[cat] if m["id"] != memory_id
                    ]
                self._save()
                return True
        return False
    
    def clear(self):
        """清空所有记忆"""
        self.memories.clear()
        self._rebuild_categories()
        self._save()
