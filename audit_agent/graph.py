"""审核图编排。

拓扑：
    START → 调度 → 单据解析 → 制度检索 →  [Send 并行] N 个维度判定 → 裁决
                                                              ├─ 非 pass → 人工复核(HITL) → 报告
                                                              └─ pass ────────────────→ 报告 → END

并行度由场景规则集决定（费用报销 4 维、考勤 3 维、IT 2 维），新增场景只需在 rules.py 注册。
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from audit_agent.nodes import (
    assess_and_decide,
    generate_report,
    human_review,
    judge_dimension,
    parse_document,
    retrieve_clauses,
    supervisor_router,
)
from audit_agent.rules import get_scene_spec
from audit_agent.state import AuditState


def get_memory_saver() -> MemorySaver:
    """进程内检查点存储：支撑 HITL 中断/恢复，也支持按 thread_id 回放审核过程。"""
    return MemorySaver()


def dispatch_dimensions(state: AuditState) -> list[Send]:
    """按场景配置把判定任务分发给各维度子节点（LangGraph Send 并行）。"""
    spec = get_scene_spec(state.get("scene", "expense"))
    return [
        Send(
            "judge_dimension",
            {
                "scene": state.get("scene"),
                "active_dimension": dimension,
                "document_fields": state.get("document_fields", {}),
                "relevant_clauses": state.get("relevant_clauses", []),
            },
        )
        for dimension in spec.dimensions
    ]


def route_after_assess(state: AuditState) -> str:
    """非自动通过的单据一律进入人工复核，避免规则误杀或漏判。"""
    return "human_review" if state.get("decision") != "pass" else "generate_report"


def build_audit_graph(checkpointer=None):
    builder = StateGraph(AuditState)

    builder.add_node("supervisor_router", supervisor_router)
    builder.add_node("parse_document", parse_document)
    builder.add_node("retrieve_clauses", retrieve_clauses)
    builder.add_node("judge_dimension", judge_dimension)
    builder.add_node("assess_and_decide", assess_and_decide)
    builder.add_node("human_review", human_review)
    builder.add_node("generate_report", generate_report)

    builder.add_edge(START, "supervisor_router")
    builder.add_edge("supervisor_router", "parse_document")
    builder.add_edge("parse_document", "retrieve_clauses")
    builder.add_conditional_edges("retrieve_clauses", dispatch_dimensions, ["judge_dimension"])
    builder.add_edge("judge_dimension", "assess_and_decide")
    builder.add_conditional_edges(
        "assess_and_decide",
        route_after_assess,
        {"human_review": "human_review", "generate_report": "generate_report"},
    )
    builder.add_edge("human_review", "generate_report")
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=checkpointer or get_memory_saver())
