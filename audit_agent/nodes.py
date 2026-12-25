"""审核图的节点实现（5 个 Agent 节点 + 1 个 HITL 节点 + 1 个确定性裁决节点）。"""

import json
import os
import re
import time
from datetime import datetime

from base import logger

from audit_agent.prompts import DIMENSION_JUDGE_PROMPT, DOC_PARSE_PROMPT, REPORT_PROMPT
from audit_agent.retrieval import build_query, search_clauses
from audit_agent.rules import (
    DECISION_LABELS,
    DIMENSION_KEYWORDS,
    DIMENSION_LABELS,
    SEVERITY_LABELS,
    assess_violations,
    get_scene_spec,
    run_dimension,
)
from audit_agent.state import AuditState

# ============================ 小工具 ============================

_NUM = r"(\d+(?:\.\d+)?)"
_LINE_RE = re.compile(r"^[\s\-*•·]*[【\[]?([^:：【\]】]{2,24})[\]】]?\s*[:：]\s*(.+?)\s*$")
_SEVERITY_ORDER = {"high": 3, "medium": 2, "low": 1}
_SEVERITY_VALID = set(_SEVERITY_ORDER)


def llm_enabled() -> bool:
    """默认走离线规则/模板路径，显式设置 AUDIT_LLM=1 才调用大模型。"""
    return os.getenv("AUDIT_LLM", "0") == "1"


def _call_llm(prompt: str) -> str | None:
    if not llm_enabled():
        return None
    try:
        from rag_qa.core.llm_provider import get_llm

        return get_llm().invoke(prompt).content.strip()
    except Exception:
        logger.exception("大模型调用失败，本节点降级为规则/模板路径")
        return None


def _extract_json(text: str | None) -> dict:
    if not text:
        return {}
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        logger.warning("大模型返回内容不是合法 JSON，忽略本次结构化结果")
        return {}


def _to_number(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        return None
    cleaned = str(value).replace(",", "").replace("元", "").replace(" ", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("是", "true", "1", "y", "yes", "有", "已", "已审批", "已上传", "已提交")


def _parse_approved_roles(text: str) -> list[str]:
    roles: list[str] = []
    for part in re.split(r"[;；,，、\n]", text or ""):
        part = part.strip()
        if not part or any(word in part for word in ("未审批", "未审核", "待审批", "未提交")):
            continue
        if not any(word in part for word in ("已审批", "已审核", "已通过", "同意", "已批准")):
            continue
        for role in ("直属上级", "部门经理", "部门负责人", "财务总监", "财务部", "人力资源部", "总经理"):
            if role in part:
                roles.append(role)
                break
    return roles


# ============================ 1. 调度 Agent ============================


def supervisor_router(state: AuditState) -> dict:
    """识别场景、加载对应规则集与并行维度，生成执行计划。"""
    started = time.time()
    requested = state.get("scene") or "expense"
    scene = requested if requested in ("expense", "attendance", "it_spec") else "expense"
    spec = get_scene_spec(scene)

    plan = [
        f"单据解析（{spec.label}）",
        f"制度检索（{spec.doc_file}）",
        f"合规判定（{len(spec.dimensions)} 个维度并行：{'、'.join(DIMENSION_LABELS[d] for d in spec.dimensions)}）",
        "风险评估与裁决（确定性规则汇总）",
        "人工复核（高风险单据拦截）",
        "报告生成",
    ]
    note = "" if requested == scene else f"入参场景 {requested} 未注册，回落默认场景"
    return {
        "scene": scene,
        "scene_label": spec.label,
        "plan": plan,
        "trace": [{
            "node": "supervisor_router",
            "agent": "调度 Agent",
            "detail": f"场景={scene}，维度={list(spec.dimensions)}，规则数={len(spec.rules)}",
            "note": note,
            "elapsed_ms": round((time.time() - started) * 1000, 1),
        }],
    }


# ============================ 2. 单据解析 Agent ============================

_KEY_ALIASES = {
    "报销单编号": "doc_no", "单号": "doc_no", "报销人": "employee", "员工": "employee",
    "所属部门": "department", "部门": "department", "费用类型": "category", "报销类型": "category",
    "费用发生日期": "occur_date", "发生日期": "occur_date", "提交日期": "submit_date",
    "报销金额": "amount", "金额": "amount", "出差城市": "city", "城市": "city",
    "住宿晚数": "nights", "住宿单价": "nightly_rate", "费用明细": "description", "事由": "description",
    "发票抬头": "invoice_title", "发票税号": "invoice_tax_no", "发票类型": "invoice_type",
    "发票张数": "invoice_count", "审批记录": "approvals_text", "出差申请": "pre_trip_approval",
    "超标审批": "over_standard_approval", "预先申请": "pre_approved", "PDF原件": "pdf_original",
    "月份": "month", "迟到累计分钟": "late_minutes", "单次最长迟到": "late_single_minutes",
    "忘打卡次数": "forget_punch_count", "请假类型": "leave_type", "请假天数": "leave_days",
    "请假审批人": "leave_approver", "月加班小时": "ot_hours_month", "单日加班小时": "ot_hours_day",
    "密码": "password", "密码已使用天数": "password_age_days", "安装软件": "software",
    "外接存储": "usb", "文件传输渠道": "data_channel", "生产环境操作": "prod_operation",
    "生产变更审批": "prod_change_approved", "开源协议": "license_type", "设备": "device",
}

_CATEGORY_KEYWORDS = (
    ("住宿", "差旅费"), ("差旅", "差旅费"), ("招待", "业务招待费"), ("办公", "办公费"),
    ("培训", "培训费"), ("通讯", "通讯费"), ("打车", "交通费"), ("交通", "交通费"),
    ("伙食", "伙食补贴"), ("餐补", "伙食补贴"),
)

_REQUIRED_FIELDS = {
    "expense": ("amount", "occur_date", "submit_date", "category", "invoice_title"),
    "attendance": ("month", "late_minutes", "leave_days", "ot_hours_month"),
    "it_spec": ("password", "password_age_days", "software"),
}


def _parse_key_values(text: str) -> dict:
    fields: dict = {}
    for line in text.splitlines():
        match = _LINE_RE.match(line)
        if not match:
            continue
        key, value = match.group(1).strip(), match.group(2).strip()
        fields[_KEY_ALIASES.get(key, key)] = value
    return fields


def _normalize_expense(fields: dict) -> dict:
    normalized = dict(fields)
    text = " ".join(str(value) for value in fields.values())

    if not normalized.get("amount"):
        match = re.search(_NUM + r"\s*元", text)
        if match:
            normalized["amount"] = match.group(1)
    normalized["amount"] = _to_number(normalized.get("amount"))

    category = str(normalized.get("category") or "")
    if not any(word in category for word in ("差旅", "招待", "办公", "培训", "通讯", "交通", "伙食")):
        category = next((label for word, label in _CATEGORY_KEYWORDS if word in text), category)
    normalized["category"] = category

    if not normalized.get("nights"):
        match = re.search(r"(\d+)\s*[晚夜]", text)
        if match:
            normalized["nights"] = int(match.group(1))
    normalized["nights"] = _to_number(normalized.get("nights"))

    if not normalized.get("nightly_rate"):
        match = re.search(r"(\d+(?:\.\d+)?)\s*元\s*/\s*[晚夜]", text)
        if match:
            normalized["nightly_rate"] = match.group(1)
    rate = _to_number(normalized.get("nightly_rate"))
    amount, nights = normalized.get("amount"), normalized.get("nights")
    normalized["nightly_rate"] = rate or (amount / nights if amount and nights else None)

    if not normalized.get("city"):
        cities = re.findall(r"(北京|上海|广州|深圳|杭州|南京|成都|武汉|西安|苏州|天津|重庆|长沙|郑州|青岛|宁波|厦门|合肥|济南|福州|大连|沈阳|无锡|南昌|贵阳|南宁|石家庄|太原|长春|哈尔滨)", text)
        normalized["city"] = cities[0] if cities else ""

    if not normalized.get("headcount"):
        match = re.search(r"(\d+)\s*人", text)
        normalized["headcount"] = match.group(1) if match else None
    normalized["headcount"] = _to_number(normalized.get("headcount"))

    normalized["approved_roles"] = _parse_approved_roles(str(normalized.get("approvals_text") or ""))

    if not isinstance(normalized.get("has_invoice"), bool):
        if "无发票" in text or "未提供发票" in text:
            normalized["has_invoice"] = False
        else:
            normalized["has_invoice"] = bool(
                normalized.get("invoice_title") or normalized.get("invoice_type") or "发票" in text
            )

    normalized["pdf_original"] = _truthy(normalized.get("pdf_original"))
    normalized["pre_trip_approved"] = _truthy(normalized.get("pre_trip_approval"))
    normalized["over_standard_approved"] = _truthy(normalized.get("over_standard_approval"))
    normalized["pre_approved"] = _truthy(normalized.get("pre_approved"))
    normalized["description"] = str(normalized.get("description") or "")
    return normalized


def _normalize_generic(fields: dict) -> dict:
    normalized = dict(fields)
    for key in ("late_minutes", "late_single_minutes", "forget_punch_count", "leave_days",
                "ot_hours_month", "ot_hours_day", "password_age_days", "headcount"):
        if key in normalized:
            normalized[key] = _to_number(normalized[key])
    normalized["description"] = str(normalized.get("description") or "")
    normalized["prod_change_approved"] = str(normalized.get("prod_change_approved") or "").startswith("已")
    normalized["prod_operation"] = str(normalized.get("prod_operation") or "").startswith("是")
    normalized["usb_certified"] = str(normalized.get("usb_certified") or "").startswith("已")
    return normalized


def parse_document(state: AuditState) -> dict:
    """单据解析 Agent：LLM 结构化抽取优先，正则解析兜底，并给出解析置信度。"""
    started = time.time()
    scene = state.get("scene", "expense")
    spec = get_scene_spec(scene)
    raw = state.get("document_text", "")

    base_fields = _parse_key_values(raw)
    source = "rule_regex"

    llm_fields: dict = {}
    if llm_enabled():
        prompt = DOC_PARSE_PROMPT.format(scene_label=spec.label, document=raw)
        llm_fields = _extract_json(_call_llm(prompt))
        if llm_fields:
            source = "llm+rule"

    merged = {**base_fields, **{k: v for k, v in llm_fields.items() if v not in (None, "")}}
    if scene == "expense":
        fields = _normalize_expense(merged)
    else:
        fields = _normalize_generic(merged)

    required = _REQUIRED_FIELDS.get(scene, ())
    missing = [key for key in required if fields.get(key) in (None, "", [])]
    confidence = round((len(required) - len(missing)) / len(required), 2) if required else 1.0

    return {
        "document_fields": fields,
        "parse_confidence": confidence,
        "missing_fields": missing,
        "trace": [{
            "node": "parse_document",
            "agent": "单据解析 Agent",
            "detail": f"解析方式={source}，字段 {len(fields)} 个，置信度 {confidence}",
            "note": f"缺失字段: {'、'.join(missing)}" if missing else "必填字段齐全",
            "elapsed_ms": round((time.time() - started) * 1000, 1),
        }],
    }


# ============================ 3. 制度检索 Agent ============================


def retrieve_clauses(state: AuditState) -> dict:
    """按场景 + 维度做查询扩展，召回相关制度条款；向量库不可用时自动降级。"""
    started = time.time()
    scene = state.get("scene", "expense")
    fields = state.get("document_fields", {})
    spec = get_scene_spec(scene)

    keywords = " ".join(DIMENSION_KEYWORDS.get(dim, "") for dim in spec.dimensions)
    query = build_query(scene, fields, keywords)
    clauses, engine = search_clauses(scene, query, top_k=6)

    return {
        "relevant_clauses": clauses,
        "trace": [{
            "node": "retrieve_clauses",
            "agent": "制度检索 Agent",
            "detail": f"引擎={engine}，命中 {len(clauses)} 条条款",
            "note": "、".join(f"{c['clause_id']} {c['heading']}" for c in clauses[:4]),
            "elapsed_ms": round((time.time() - started) * 1000, 1),
        }],
    }


# ============================ 4. 合规判定 Agent（并行维度子节点） ============================


def judge_dimension(state: AuditState) -> dict:
    """单个维度的判定：规则引擎定性 + LLM 语义补充（可选）。"""
    started = time.time()
    scene = state.get("scene", "expense")
    dimension = state.get("active_dimension", "")
    fields = state.get("document_fields", {})

    findings = run_dimension(scene, dimension, fields)

    if llm_enabled():
        clauses_text = "\n".join(
            f"[{c['clause_id']}] {c['heading']}：{c['text'][:160]}"
            for c in state.get("relevant_clauses", [])[:4]
        )
        rule_text = json.dumps(
            [{"title": f["title"], "detail": f["detail"], "severity": f["severity"]} for f in findings],
            ensure_ascii=False,
        )
        prompt = DIMENSION_JUDGE_PROMPT.format(
            dimension_label=DIMENSION_LABELS.get(dimension, dimension),
            fields=json.dumps(fields, ensure_ascii=False, default=str),
            clauses=clauses_text or "（未检索到条款）",
            rule_findings=rule_text,
        )
        extra = _extract_json(_call_llm(prompt)).get("extra_findings", [])
        for index, item in enumerate(extra if isinstance(extra, list) else []):
            severity = item.get("severity") if item.get("severity") in _SEVERITY_VALID else "medium"
            findings.append({
                "title": str(item.get("title") or "语义补充风险"),
                "detail": str(item.get("detail") or ""),
                "suggest": str(item.get("suggest") or "请人工核实。"),
                "evidence": "",
                "rule_id": f"LLM-{dimension.upper()}-{index + 1:02d}",
                "dimension": dimension,
                "dimension_label": DIMENSION_LABELS.get(dimension, dimension),
                "severity": severity,
                "severity_label": SEVERITY_LABELS[severity],
                "basis": str(item.get("basis") or "大模型语义补充判定"),
                "source": "llm",
            })

    record = {
        "dimension": dimension,
        "dimension_label": DIMENSION_LABELS.get(dimension, dimension),
        "violation_count": len(findings),
        "engine": "rule_engine+llm" if llm_enabled() else "rule_engine",
    }
    return {
        "dimension_results": [record],
        "violations": findings,
        "trace": [{
            "node": f"judge_{dimension}",
            "agent": "合规判定 Agent",
            "detail": f"{record['dimension_label']}维度命中 {len(findings)} 项，引擎={record['engine']}",
            "note": "；".join(f["title"] for f in findings) if findings else "未发现违规",
            "elapsed_ms": round((time.time() - started) * 1000, 1),
        }],
    }


# ============================ 5. 裁决节点（确定性，非 LLM Agent） ============================


def assess_and_decide(state: AuditState) -> dict:
    """汇总所有并行维度的判定结果，计算风险分并给出系统处理决定。"""
    started = time.time()
    violations = sorted(
        state.get("violations", []),
        key=lambda item: _SEVERITY_ORDER.get(item.get("severity", "low"), 0),
        reverse=True,
    )
    score, level, decision = assess_violations(violations)

    review_request = {
        "type": "audit_review",
        "scene": state.get("scene"),
        "scene_label": state.get("scene_label"),
        "doc_no": state.get("document_fields", {}).get("doc_no") or "-",
        "risk_score": score,
        "risk_level": level,
        "risk_level_label": SEVERITY_LABELS[level],
        "system_decision": decision,
        "system_decision_label": DECISION_LABELS[decision],
        "violations": [
            {key: item.get(key) for key in ("rule_id", "title", "severity", "detail", "basis", "suggest")}
            for item in violations
        ],
        "summary": f"命中 {len(violations)} 项违规，风险等级 {SEVERITY_LABELS[level]}，系统建议：{DECISION_LABELS[decision]}。",
    }

    return {
        "risk_score": score,
        "risk_level": level,
        "decision": decision,
        "review_request": review_request,
        "trace": [{
            "node": "assess_and_decide",
            "agent": "裁决节点（确定性）",
            "detail": f"风险分 {score}，等级 {SEVERITY_LABELS[level]}，决定 {decision}",
            "note": f"违规项 {len(violations)} 条",
            "elapsed_ms": round((time.time() - started) * 1000, 1),
        }],
    }


# ============================ 6. HITL 节点 ============================


def human_review(state: AuditState) -> dict:
    """高风险单据在此挂起，等待人工给出最终决定（Command(resume=...) 恢复）。"""
    from langgraph.types import interrupt

    payload = state.get("review_request") or {
        "type": "audit_review",
        "summary": "需要人工复核",
        "risk_level": state.get("risk_level"),
        "violations": state.get("violations", []),
    }
    feedback = interrupt(payload)
    if not isinstance(feedback, dict):
        feedback = {"final_decision": str(feedback), "comment": ""}

    allowed = {"pass", "manual_review", "reject"}
    final_decision = feedback.get("final_decision")
    if final_decision not in allowed:
        final_decision = state.get("decision", "manual_review")

    return {
        "human_feedback": feedback,
        "decision": final_decision,
        "trace": [{
            "node": "human_review",
            "agent": "人工复核（HITL）",
            "detail": f"复核人={feedback.get('reviewer') or '未署名'}，最终决定={final_decision}",
            "note": str(feedback.get("comment") or "")[:120],
        }],
    }


# ============================ 7. 报告生成 Agent ============================


def generate_report(state: AuditState) -> dict:
    """生成 Markdown 审核报告；LLM 只负责结论措辞，失败时用模板。"""
    started = time.time()
    fields = state.get("document_fields", {})
    violations = sorted(
        state.get("violations", []),
        key=lambda item: _SEVERITY_ORDER.get(item.get("severity", "low"), 0),
        reverse=True,
    )
    level = state.get("risk_level", "low")
    decision = state.get("decision", "pass")
    feedback = state.get("human_feedback") or {}

    conclusion = _call_llm(REPORT_PROMPT.format(
        fields=json.dumps(fields, ensure_ascii=False, default=str),
        risk_level=SEVERITY_LABELS.get(level, level),
        risk_score=state.get("risk_score", 0),
        decision=DECISION_LABELS.get(decision, decision),
        violations=json.dumps(violations, ensure_ascii=False, default=str),
        human_feedback=json.dumps(feedback, ensure_ascii=False, default=str),
    ))
    if not conclusion:
        system_decision = (state.get("review_request") or {}).get("system_decision", decision)
        if not violations:
            conclusion = "未发现违规项，风险等级为「低」，系统按自动化流程通过，未进入人工复核。"
        elif feedback:
            conclusion = (
                f"本次审核共命中 {len(violations)} 项违规，风险等级为「{SEVERITY_LABELS.get(level, level)}」，"
                f"系统建议「{DECISION_LABELS.get(system_decision, system_decision)}」；"
                f"经 {feedback.get('reviewer') or '人工'} 复核，最终处理为"
                f"「{DECISION_LABELS.get(decision, decision)}」。"
                " 建议按明细逐条整改，补齐审批材料后重新提交。"
            )
        else:
            conclusion = (
                f"本次审核共命中 {len(violations)} 项违规，风险等级为「{SEVERITY_LABELS.get(level, level)}」，"
                f"处理决定为「{DECISION_LABELS.get(decision, decision)}」。"
                " 建议按明细逐条整改，整改完成并补齐审批材料后重新提交。"
            )

    lines = [
        "# 合规审核报告",
        "",
        f"- 审核场景：{state.get('scene_label')}",
        f"- 单据编号/周期：{fields.get('doc_no') or fields.get('month') or '-'}",
        f"- 报销人/员工：{fields.get('employee') or '-'}",
        f"- 审核时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 一、审核结论",
        f"- 风险分：{state.get('risk_score', 0)} / 100（{SEVERITY_LABELS.get(level, level)}风险）",
        f"- 处理决定：**{DECISION_LABELS.get(decision, decision)}**",
        f"- 解析置信度：{state.get('parse_confidence', 0)}",
        "",
        conclusion,
        "",
        "## 二、违规明细",
        "",
    ]

    if violations:
        lines.append("| 序号 | 维度 | 规则编号 | 违规项 | 严重度 | 制度依据 | 整改建议 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for index, item in enumerate(violations, 1):
            detail = str(item.get("detail", "")).replace("|", "／")
            suggest = str(item.get("suggest", "")).replace("|", "／")
            lines.append(
                f"| {index} | {item.get('dimension_label', '')} | {item.get('rule_id', '')} | "
                f"{item.get('title', '')}（{detail}） | {item.get('severity_label', '')} | "
                f"{item.get('basis', '')} | {suggest} |"
            )
    else:
        lines.append("未发现违规项，符合制度要求。")

    lines += ["", "## 三、人工复核意见", ""]
    if feedback:
        lines.append(
            f"- 复核人：{feedback.get('reviewer') or '未署名'}\n"
            f"- 最终决定：{DECISION_LABELS.get(decision, decision)}\n"
            f"- 复核意见：{feedback.get('comment') or '无'}"
        )
    else:
        lines.append("低风险单据，按自动化流程通过，未进入人工复核。")

    lines += ["", "## 四、引用制度条款", ""]
    clauses = state.get("relevant_clauses", [])
    if clauses:
        for clause in clauses[:5]:
            snippet = str(clause.get("text", "")).replace("\n", " ")[:90]
            lines.append(f"- [{clause.get('clause_id')}] {clause.get('heading')}：{snippet}…")
    else:
        lines.append("- 未检索到条款（向量库与本地制度库均不可用）。")

    dims = state.get("dimension_results", [])
    if dims:
        lines += ["", "## 五、判定过程", ""]
        for record in dims:
            lines.append(
                f"- {record['dimension_label']}：命中 {record['violation_count']} 项，引擎 {record['engine']}"
            )

    report = "\n".join(lines)
    return {
        "report": report,
        "trace": [{
            "node": "generate_report",
            "agent": "报告生成 Agent",
            "detail": f"报告 {len(report)} 字，结论来源={'llm' if llm_enabled() else '模板'}",
            "elapsed_ms": round((time.time() - started) * 1000, 1),
        }],
    }
