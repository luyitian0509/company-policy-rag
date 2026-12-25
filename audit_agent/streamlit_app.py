"""合规审核多 Agent 平台 · Streamlit 演示切片。

设计目标：把审核链路里最值得看的部分（多 Agent 编排、规则引擎裁决、HITL 挂起恢复）
压缩成一个可直接部署的交互页面，且**不依赖 Milvus、向量模型与大模型 API**。

运行：
    streamlit run audit_agent/streamlit_app.py

可选环境变量：
    AUDIT_LLM=1     启用大模型做字段抽取与语义判定（需要 DEEPSEEK_API_KEY）
    AUDIT_VECTOR=1  启用 Milvus 混合检索（需要 Milvus 可用）

与完整系统的差异：这里只保留审核链路本身，FAQ 分流、WebSocket 问答、
BERT 意图分类等问答底座能力不在本页演示范围内。
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from langgraph.types import Command

from audit_agent.graph import build_audit_graph
from audit_agent.rules import DECISION_LABELS, SCENES, SEVERITY_LABELS

# ============================ 示例单据 ============================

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

SAMPLE_IT = """员工: 王五
所属部门: 运维部
月份: 2026-10
操作类型: 生产环境变更
生产变更: 未审批
密码: abc123
密码使用天数: 120
安装软件: 迅雷下载
外接存储: 个人U盘
数据传输: 微信
开源组件协议: GPL-3.0
"""

SAMPLES = {
    "expense": SAMPLE_EXPENSE,
    "attendance": SAMPLE_ATTENDANCE,
    "it_spec": SAMPLE_IT,
}

NODE_LABELS = {
    "supervisor_router": "调度 Agent · 场景路由",
    "parse_document": "单据解析 Agent · 字段抽取",
    "retrieve_clauses": "制度检索 Agent · 条款召回",
    "judge_dimension": "合规判定 Agent · 维度并行",
    "assess_and_decide": "裁决节点 · 确定性汇总",
    "human_review": "人工复核 · HITL 挂起",
    "generate_report": "报告 Agent · 结论输出",
}


# ============================ 图实例（进程内复用 Checkpointer） ============================


@st.cache_resource(show_spinner=False)
def get_graph():
    return build_audit_graph()


def _sync_env(use_llm: bool, use_vector: bool) -> None:
    os.environ["AUDIT_LLM"] = "1" if use_llm else "0"
    os.environ["AUDIT_VECTOR"] = "1" if use_vector else "0"


def _stream(graph, payload, config, container) -> None:
    """逐节点消费 updates 流，把执行过程实时写进页面。"""
    for chunk in graph.stream(payload, config, stream_mode="updates"):
        for node in chunk:
            if node == "__interrupt__":
                continue
            container.write(f"· {NODE_LABELS.get(node, node)}")


def _pending_review(graph, config):
    """返回 (复核载荷, 是否处于挂起态)。兼容不同 LangGraph 版本的取法。"""
    snapshot = graph.get_state(config)
    interrupts = getattr(snapshot, "interrupts", ()) or ()
    if interrupts:
        first = interrupts[0]
        return getattr(first, "value", first), True
    return snapshot.values.get("review_request"), False


# ============================ 页面 ============================

st.set_page_config(page_title="合规审核多 Agent 平台 · 演示", page_icon="🧾", layout="wide")

st.title("合规审核多 Agent 平台")
st.caption(
    "把「查制度」升级成「按制度判单据」：LangGraph 编排 7 节点审核图，"
    "确定性规则引擎负责裁决，大模型只做语义补充，高风险单据由 HITL 节点拦截。"
)

has_key = bool(os.getenv("DEEPSEEK_API_KEY"))

with st.sidebar:
    st.subheader("① 选择场景")
    scene = st.selectbox(
        "审核场景",
        options=list(SCENES.keys()),
        format_func=lambda key: f"{SCENES[key].label}（{len(SCENES[key].dimensions)} 维 / {len(SCENES[key].rules)} 条规则）",
        label_visibility="collapsed",
    )

    st.subheader("② 单据内容")
    if st.button("载入示例单据", width="stretch"):
        st.session_state["doc"] = SAMPLES[scene]
        st.session_state["doc_scene"] = scene
    if st.session_state.get("doc_scene") != scene:
        st.session_state["doc"] = SAMPLES[scene]
        st.session_state["doc_scene"] = scene
    document = st.text_area("单据文本", key="doc", height=280, label_visibility="collapsed")

    st.subheader("③ 运行模式")
    use_llm = st.toggle("启用大模型（字段抽取 / 语义判定）", value=False, disabled=not has_key)
    use_vector = st.toggle("启用 Milvus 混合检索", value=False)
    if not has_key:
        st.caption("未检测到 `DEEPSEEK_API_KEY`，大模型开关已锁定为离线模式。")
    if use_vector:
        st.caption("Milvus 不可用时会自动降级为本地条款检索，不影响链路。")

    st.divider()
    start = st.button("开始审核", type="primary", width="stretch")
    if st.button("重置本次会话", width="stretch"):
        for key in ("thread_id", "state", "review", "interrupted", "trace_nodes"):
            st.session_state.pop(key, None)
        st.rerun()

graph = get_graph()

# ---- 启动一次新的审核 ----
if start and document.strip():
    _sync_env(use_llm, use_vector)
    thread_id = f"demo-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    st.session_state["thread_id"] = thread_id
    st.session_state["doc_scene"] = scene

    with st.status("正在执行审核链路…", expanded=True) as status:
        try:
            _stream(graph, {"scene": scene, "document_text": document}, config, status)
            status.update(label="审核链路执行完成", state="complete", expanded=False)
        except Exception as exc:  # 演示页需要把异常暴露出来，而不是白屏
            status.update(label="执行失败", state="error")
            st.exception(exc)
            st.stop()

    review, interrupted = _pending_review(graph, config)
    st.session_state["interrupted"] = interrupted
    st.session_state["review"] = review
elif start:
    st.warning("单据内容为空，请先载入示例或粘贴单据文本。")

# ---- 展示当前结果 ----
thread_id = st.session_state.get("thread_id")
if not thread_id:
    st.info("在左侧选择场景、载入示例单据，然后点击「开始审核」。整条链路不依赖任何外部服务。")
    with st.expander("这条链路做了什么", expanded=True):
        st.markdown(
            """
| 节点 | 职责 | 是否用大模型 |
|---|---|---|
| supervisor_router | 判定场景，加载该场景的维度与规则集 | 否 |
| parse_document | 单据字段抽取，输出置信度与缺失项 | 可选 |
| retrieve_clauses | 按 `source_filter` 召回制度条款 | 否 |
| judge_dimension | 按维度并行判定，维度数由场景配置决定 | 可选 |
| assess_and_decide | 风险分累加与处理决定（确定性） | 否 |
| human_review | 高风险单据 `interrupt` 挂起，等待人工 | 否 |
| generate_report | 输出结论、违规明细、条款依据、整改建议 | 可选 |
"""
        )
    st.stop()

config = {"configurable": {"thread_id": thread_id}}
values = graph.get_state(config).values

decision = values.get("decision")
risk_score = values.get("risk_score")
risk_level = values.get("risk_level")

row1_left, row1_right = st.columns(2)
row1_left.metric("场景", values.get("scene_label", "-"))
row1_right.metric("风险分", f"{risk_score} / 100" if risk_score is not None else "-")
row2_left, row2_right = st.columns(2)
row2_left.metric("风险等级", SEVERITY_LABELS.get(risk_level, "-"))
row2_right.metric(
    "处理决定",
    DECISION_LABELS.get(decision, "待人工复核" if st.session_state.get("interrupted") else "-"),
)

tab_result, tab_trace, tab_clause, tab_report = st.tabs(["判定结果", "执行时间线", "引用条款", "审核报告"])

with tab_result:
    fields = values.get("document_fields") or {}
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**解析字段**")
        st.dataframe(
            [{"字段": key, "值": str(value)} for key, value in fields.items()],
            width="stretch",
            hide_index=True,
            height=340,
        )
    with right:
        st.markdown("**维度判定**")
        rows = [
            {
                "维度": item.get("dimension_label"),
                "命中": item.get("violation_count"),
                "引擎": item.get("engine"),
            }
            for item in values.get("dimension_results", [])
        ]
        st.dataframe(rows, width="stretch", hide_index=True, height=180)
        st.markdown(
            f"**解析置信度** {values.get('parse_confidence')}　"
            f"**缺失字段** {'、'.join(values.get('missing_fields') or []) or '无'}"
        )
        st.caption("维度由场景配置决定：费用报销 4 维、考勤 3 维、IT 2 维，由 LangGraph Send 扇出并行判定。")

    st.divider()
    violations = values.get("violations") or []
    if violations:
        st.markdown(f"**违规明细（{len(violations)} 项）**　每条都能回溯到规则编号与制度条款原文")
        st.dataframe(
            [
                {
                    "规则编号": item.get("rule_id"),
                    "维度": item.get("dimension_label"),
                    "级别": item.get("severity_label"),
                    "问题": item.get("title"),
                    "判定说明": item.get("detail"),
                    "制度依据": item.get("basis"),
                }
                for item in violations
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("未发现违规项，系统按自动化流程放行")

with tab_trace:
    trace = values.get("trace") or []
    st.dataframe(
        [
            {
                "节点": item.get("agent") or item.get("node"),
                "执行内容": item.get("detail"),
                "备注": item.get("note"),
                "耗时(ms)": item.get("elapsed_ms"),
            }
            for item in trace
        ],
        width="stretch",
        hide_index=True,
        height=380,
    )

with tab_clause:
    clauses = values.get("relevant_clauses") or []
    if not clauses:
        st.caption("本次未召回条款")
    for clause in clauses:
        with st.expander(f"{clause.get('clause_id')}　{clause.get('heading')}"):
            st.write(clause.get("text", ""))
            st.caption(f"来源：{clause.get('source', '-')}　检索分数：{clause.get('score', '-')}")

with tab_report:
    report = values.get("report")
    st.markdown(report) if report else st.caption("报告尚未生成")

# ---- HITL 复核 ----
if st.session_state.get("interrupted"):
    review = st.session_state.get("review") or {}
    st.divider()
    st.subheader("人工复核（HITL）")
    st.warning(review.get("summary", "高风险单据已挂起，等待人工复核。"))

    with st.form("review_form"):
        reviewer = st.text_input("复核人", value="财务部 王五")
        final_decision = st.radio(
            "最终决定",
            options=["manual_review", "pass", "reject"],
            format_func=lambda key: DECISION_LABELS.get(key, key),
            horizontal=True,
        )
        comment = st.text_area("复核意见", value="认可逾期与发票抬头问题；住宿超标部分由个人承担，其余准予报销，退回补充出差申请。")
        submitted = st.form_submit_button("提交复核并继续", type="primary")

    if submitted:
        with st.status("恢复挂起的审核图…", expanded=True) as status:
            _stream(
                graph,
                Command(resume={"reviewer": reviewer, "final_decision": final_decision, "comment": comment}),
                config,
                status,
            )
            status.update(label="复核完成，报告已生成", state="complete", expanded=False)
        st.session_state["interrupted"] = False
        st.session_state["review"] = None
        st.rerun()

st.divider()
st.caption(
    "演示说明：页面默认走离线路径（规则引擎 + 本地条款检索 + 模板报告），"
    "因此无需 Milvus 与模型服务即可完整跑通；开启大模型后，字段抽取、语义判定与报告措辞会切换到 LLM 版本。"
)
