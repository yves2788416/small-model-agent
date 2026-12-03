"""
反思机制 - 从执行结果中学习和改进
"""

import json
from typing import Any, Dict, List, Optional
from ..logging import get_logger
from ..prompting import render
import yaml
import os

from .short_term import ShortTermMemory
from .long_term import LongTermMemory

logger = get_logger(__name__)


class ReflectionEngine:
    """
    反思引擎
    
    职责：
    1. 分析任务执行结果（成功/失败）
    2. 提取经验教训
    3. 将经验存入长期记忆
    4. 为后续任务提供改进建议
    """
    
    def __init__(
        self,
        llm_client,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        config_path: str = None
    ):
        self.llm_client = llm_client
        self.short_term = short_term_memory
        self.long_term = long_term_memory
        self.config = self._load_config(config_path)
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置"""
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "../../config/prompts/reflection.yaml"
            )
        
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        return {
            "system": "你是一个反思引擎。分析任务执行结果，提取经验教训。",
            "user": "请分析以下任务：\n任务：{task}\n结果：{result}\n是否成功：{success}"
        }
    
    def reflect_on_task(
        self,
        task: str,
        result: Any,
        success: bool,
        subtask_results: List[Dict] = None
    ) -> Dict[str, Any]:
        """
        对任务执行结果进行反思
        
        Args:
            task: 原始任务描述
            result: 执行结果
            success: 是否成功
            subtask_results: 子任务结果列表
        
        Returns:
            反思报告
        """
        logger.info(f"开始反思: 任务成功={success}")
        
        # 构建反思上下文
        context = self._build_reflection_context(task, result, success, subtask_results)
        
        # 使用 LLM 进行深度反思
        reflection = self._llm_reflect(context)
        
        # 存储经验到长期记忆
        self._store_reflection(task, reflection, success)
        
        # 更新短期记忆
        self.short_term.add_entry(
            content=f"反思完成: {reflection.get('analysis', '')[:100]}",
            entry_type="thought",
            importance=0.7
        )
        
        return reflection
    
    def _build_reflection_context(
        self,
        task: str,
        result: Any,
        success: bool,
        subtask_results: List[Dict] = None
    ) -> str:
        """构建反思上下文"""
        parts = [
            f"任务: {task}",
            f"结果: {json.dumps(result, ensure_ascii=False, default=str)[:500]}",
            f"成功: {success}"
        ]
        
        if subtask_results:
            parts.append("\n子任务执行情况:")
            for sr in subtask_results:
                status = "✓" if sr.get("success") else "✗"
                # 失败的子任务 result 是 None，直接切片会 TypeError
                detail = sr.get("result") or sr.get("error") or ""
                parts.append(f"  {status} {sr.get('task_id')}: {str(detail)[:100]}")
        
        # 添加相关历史经验
        similar = self.long_term.search(task, limit=3)
        if similar:
            parts.append("\n相关历史经验:")
            for mem in similar:
                parts.append(f"  - {mem['content'][:100]}")
        
        return "\n".join(parts)
    
    def _llm_reflect(self, context: str) -> Dict[str, Any]:
        """使用 LLM 进行反思"""
        system_prompt = self.config["system"]
        user_prompt = render(self.config["user"], task=context, result="", success="")
        
        try:
            response = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.5,
                max_tokens=2048
            )
            
            return self._parse_reflection(response)
            
        except Exception as e:
            logger.error(f"LLM 反思失败: {e}")
            return {
                "analysis": "反思过程出错",
                "lessons_learned": [],
                "improvements": [],
                "confidence_score": 0.0
            }
    
    def _parse_reflection(self, response: str) -> Dict[str, Any]:
        """解析反思结果"""
        try:
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                json_str = response[start:end].strip()
            elif "{" in response:
                start = response.find("{")
                end = response.rfind("}") + 1
                json_str = response[start:end]
            else:
                json_str = response
            
            return json.loads(json_str)
        except json.JSONDecodeError:
            return {
                "analysis": response[:200],
                "lessons_learned": [],
                "improvements": [],
                "confidence_score": 0.5
            }
    
    def _store_reflection(self, task: str, reflection: Dict, success: bool):
        """存储反思结果"""
        # 存储为经验
        lessons = reflection.get("lessons_learned", [])
        self.long_term.store_experience(
            task=task,
            outcome=reflection.get("analysis", ""),
            success=success,
            lessons=lessons
        )
        
        # 存储改进建议
        improvements = reflection.get("improvements", [])
        if improvements:
            self.long_term.store(
                content=f"改进建议: {'; '.join(improvements)}",
                category="pattern",
                importance=0.7,
                tags=["improvement"]
            )
    
    def get_relevant_experience(self, task: str, limit: int = 3) -> List[Dict]:
        """获取与当前任务相关的历史经验"""
        return self.long_term.search(task, limit=limit)
    
    def suggest_improvements(self, task: str) -> List[str]:
        """基于历史经验提出改进建议"""
        experiences = self.get_relevant_experience(task, limit=5)
        suggestions = []
        
        for exp in experiences:
            if exp.get("category") == "failure":
                suggestions.append(f"避免: {exp['content'][:80]}")
            elif exp.get("category") == "success":
                suggestions.append(f"参考: {exp['content'][:80]}")
        
        return suggestions[:3]
