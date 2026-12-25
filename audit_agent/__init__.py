"""
制度驱动的合规审核多 Agent 平台
=====================================
在已有「企业制度智能问答系统」的检索底座之上，新增一层"审核"能力：
    单据/事项 → 结构化解析 → 制度条款检索 → 多维并行合规判定 → 风险评估 → 人工复核(HITL) → 报告

设计要点：
1. 不重复实现 RAG：检索层直接复用 rag_qa 的 VectorStore（混合检索 + Rerank），
   服务不可用时自动降级为本地条款检索，保证图在离线环境下也能跑通。
2. 规则可配置：制度条款被拆成规则集（rules.py），新增场景（考勤/IT权限）只加规则，不改编排。
3. LLM 只做"理解和解释"，最终裁决由确定性引擎 + 人工复核兜底，保证可追溯、可审计。
"""

__version__ = "0.1.0"

from audit_agent.rules import SCENES, get_scene_spec, assess_violations  # noqa: F401

__all__ = ["SCENES", "get_scene_spec", "assess_violations"]
