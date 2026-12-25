"""端到端演示：不依赖 Milvus / 向量模型 / 大模型 API 即可跑通整条审核链路。

运行：
    python -m audit_agent.demo              # 规则引擎 + 本地条款检索 + 模板报告
    set AUDIT_LLM=1 && python -m audit_agent.demo   # 额外启用 LLM 字段抽取与语义判定
    set AUDIT_VECTOR=1 && python -m audit_agent.demo  # 复用已上线 RAG 的混合检索（需 Milvus 可用）
"""

from langgraph.types import Command

from audit_agent.graph import build_audit_graph
from audit_agent.nodes import llm_enabled
from audit_agent.rules import DECISION_LABELS, SCENES, SEVERITY_LABELS

SAMPLE_EXPENSE = """报销单编号: BX-20261028-0031
报销人: 张三
所属部门: 销售部
费用类型: 差旅费-住宿费
费用发生日期: 2026-09-12
提交日期: 2026-10-28
费用明细: 杭州出差住宿3晚, 620元/晚
报销金额: 1860.00
出差城市: 杭州
发票抬头: 杭州云启科技有限公司
发票税号: 913301XXXXXXXXXX
发票类型: 增值税电子普通发票
PDF原件: 是
审批记录: 直属上级 李四 已审批; 部门负责人 未审批; 财务部 未审核
出差申请: 未提交
超标审批: 无
"""

SAMPLE_ATTENDANCE = """员工: 李四
所属部门: 研发部
月份: 2026-10
迟到累计分钟: 20
单次最长迟到: 15
忘打卡次数: 1
请假类型: 事假
请假天数: 1
请假审批人: 直属上级 王五
月加班小时: 20
"""


def _print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _print_violations(state: dict) -> None:
    violations = state.get("violations", [])
    if not violations:
        print("  未发现违规项")
        return
    for index, item in enumerate(violations, 1):
        print(
            f"  {index}. [{item['severity_label']}][{item['dimension_label']}] "
            f"{item['title']} | {item['rule_id']} | {item['basis']}"
        )
        print(f"      {item['detail']}")


def _extract_interrupt(result: dict) -> dict | None:
    """兼容不同 LangGraph 版本的 __interrupt__ 返回结构。"""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def run_case(scene: str, document: str, thread_id: str, resume_payload: dict | None = None, verbose: bool = True) -> dict:
    global_graph = build_audit_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = global_graph.invoke({"scene": scene, "document_text": document}, config)

    payload = _extract_interrupt(result)
    if verbose:
        print(f"  [执行计划] {' → '.join(result.get('plan', []))}")
        print(f"  [单据字段] {result.get('document_fields')}")
        print(f"  [解析置信度] {result.get('parse_confidence')}")
        print(f"  [命中条款] {', '.join(c['clause_id'] + ' ' + c['heading'] for c in result.get('relevant_clauses', [])[:4]) or '无'}")
        print(f"  [维度判定] " + "；".join(
            f"{r['dimension_label']}={r['violation_count']}" for r in result.get("dimension_results", [])
        ))
        print("  [违规明细]")
        _print_violations(result)
        print(
            f"  [系统裁决] 风险分={result.get('risk_score')} 等级={SEVERITY_LABELS[result.get('risk_level')]} "
            f"决定={DECISION_LABELS[result.get('decision')]}"
        )

    if payload:
        if verbose:
            print(f"  [HITL] 图中断，等待人工复核：{payload.get('summary')}")
        if resume_payload:
            result = global_graph.invoke(Command(resume=resume_payload), config)
            if verbose:
                feedback = result.get("human_feedback", {})
                print(
                    f"  [人工复核] 复核人={feedback.get('reviewer')} "
                    f"最终决定={DECISION_LABELS.get(result.get('decision'))} "
                    f"意见={feedback.get('comment')}"
                )
        else:
            return result

    if verbose:
        print("\n  ---- 审核报告 ----")
        print("\n".join("  " + line for line in result.get("report", "").splitlines()))
    return result


def main() -> None:
    print(f"LLM 启用: {llm_enabled()}（AUDIT_LLM=1 开启，默认走离线规则/模板路径）")
    print("已注册场景：" + "；".join(
        f"{spec.scene}（{spec.label}，{len(spec.dimensions)} 维并行）" for spec in SCENES.values()
    ))

    _print_header("场景一：费用报销 —— 高风险单据（多维度违规 → 人工复核）")
    run_case(
        scene="expense",
        document=SAMPLE_EXPENSE,
        thread_id="demo-expense-001",
        resume_payload={
            "reviewer": "财务部 王五",
            "final_decision": "manual_review",
            "comment": "认可逾期与发票抬头问题；住宿超标 660 元由个人承担，其余准予报销，退回补充出差申请。",
        },
    )

    _print_header("场景二：考勤异常 —— 低风险事项（自动通过，不进入 HITL）")
    run_case(
        scene="attendance",
        document=SAMPLE_ATTENDANCE,
        thread_id="demo-attendance-001",
    )

    print("\n演示结束：场景一走了中断/恢复，场景二走了自动通过分支。")


if __name__ == "__main__":
    main()
