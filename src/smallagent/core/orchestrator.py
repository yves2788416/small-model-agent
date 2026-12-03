"""
编排器 - 协调多个 Agent 和模块
"""

from typing import Any, Dict, List, Optional
from ..logging import get_logger

from .agent import AGIAgent
from .context import ContextManager

logger = get_logger(__name__)


class Orchestrator:
    """
    编排器
    
    职责：
    1. 管理多个 Agent 实例
    2. 协调任务分配
    3. 处理复杂的多步骤工作流
    4. 监控执行状态
    """
    
    def __init__(self, config_path: str = None):
        self.config_path = config_path
        self.agents: Dict[str, AGIAgent] = {}
        self.task_queue: List[Dict] = []
        self.completed_tasks: List[Dict] = []
    
    def create_agent(self, name: str, config_path: str = None) -> AGIAgent:
        """创建新的 Agent"""
        agent = AGIAgent(config_path or self.config_path)
        self.agents[name] = agent
        logger.info(f"创建 Agent: {name}")
        return agent
    
    def get_agent(self, name: str) -> Optional[AGIAgent]:
        """获取 Agent"""
        return self.agents.get(name)
    
    def submit_task(self, task: str, agent_name: str = "default") -> str:
        """
        提交任务到队列
        
        Args:
            task: 任务描述
            agent_name: 指定 Agent
        
        Returns:
            任务 ID
        """
        task_id = f"task_{len(self.task_queue)}"
        self.task_queue.append({
            "id": task_id,
            "task": task,
            "agent": agent_name,
            "status": "pending"
        })
        logger.info(f"任务已提交: {task_id}")
        return task_id
    
    def process_queue(self) -> List[Dict]:
        """处理任务队列"""
        results = []
        
        while self.task_queue:
            task_item = self.task_queue.pop(0)
            task_id = task_item["id"]
            task = task_item["task"]
            agent_name = task_item["agent"]
            
            agent = self.agents.get(agent_name)
            if not agent:
                logger.error(f"Agent 不存在: {agent_name}")
                continue
            
            logger.info(f"处理任务 {task_id}")
            task_item["status"] = "running"
            
            try:
                result = agent.run(task)
                task_item["status"] = "completed"
                task_item["result"] = result
                results.append(task_item)
                self.completed_tasks.append(task_item)
            except Exception as e:
                logger.error(f"任务 {task_id} 失败: {e}")
                task_item["status"] = "failed"
                task_item["error"] = str(e)
                results.append(task_item)
        
        return results
    
    def get_status(self) -> Dict:
        """获取编排器状态"""
        return {
            "agents": list(self.agents.keys()),
            "pending_tasks": len(self.task_queue),
            "completed_tasks": len(self.completed_tasks),
            "queue": [t["id"] for t in self.task_queue]
        }
