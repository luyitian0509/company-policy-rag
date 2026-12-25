"""审核图的状态定义。

状态通道说明：
- document_fields / relevant_clauses / review_request 等：单值通道，后写覆盖。
- violations / dimension_results / trace：并行维度节点会同时写入，必须用 reducer 累加。
"""

import operator
from typing import Annotated, Any, TypedDict


class AuditState(TypedDict, total=False):
    # ---- 输入 ----（scene 决定规则集与并行维度；document_text 是待审单据/事项原文）
    scene: str
    document_text: str

    # ---- 调度 Agent 产出 ----
    scene_label: str
    plan: list[str]

    # ---- 单据解析 Agent 产出 ----
    document_fields: dict[str, Any]
    parse_confidence: float
    missing_fields: list[str]

    # ---- 制度检索 Agent 产出 ----
    relevant_clauses: list[dict[str, Any]]

    # ---- 合规判定 Agent（并行维度子节点）产出 ----
    active_dimension: str
    dimension_results: Annotated[list[dict[str, Any]], operator.add]
    violations: Annotated[list[dict[str, Any]], operator.add]

    # ---- 裁决节点（确定性，非 LLM Agent）产出 ----
    risk_score: int
    risk_level: str
    decision: str

    # ---- HITL 节点 ----
    review_request: dict[str, Any]
    human_feedback: dict[str, Any]

    # ---- 报告 Agent 产出 ----
    report: str

    # ---- 全链路追踪 ----
    trace: Annotated[list[dict[str, Any]], operator.add]
