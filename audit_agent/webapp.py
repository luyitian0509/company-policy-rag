"""本地 Web 试用页：FastAPI + 单页 HTML，实时跑通审核图（含 HITL 中断/恢复）。

运行：
    uvicorn audit_agent.webapp:app --host 127.0.0.1 --port 8017
    # 或 python -m audit_agent.webapp

说明：
    默认走离线路径（规则引擎 + 本地条款检索 + 模板报告），无需 Milvus / 大模型 API；
    设置 AUDIT_LLM=1 / AUDIT_VECTOR=1 可额外启用模型与向量检索。
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Iterator

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from audit_agent.graph import build_audit_graph
from audit_agent.nodes import llm_enabled
from audit_agent.rules import DECISION_LABELS, SCENES, SEVERITY_LABELS

# 全进程共用一个图实例，检查点（MemorySaver）才能跨请求保存 HITL 中断状态
GRAPH = build_audit_graph()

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
超标审批: 无"""

SAMPLE_ATTENDANCE = """员工: 李四
所属部门: 研发部
月份: 2026-10
迟到累计分钟: 20
单次最长迟到: 15
忘打卡次数: 1
请假类型: 事假
请假天数: 1
请假审批人: 直属上级 王五
月加班小时: 20"""

SAMPLE_IT = """申请单号: IT-20261107-0042
申请人: 赵六
所属部门: 数据平台
申请系统: 生产数据库
密码: 123456
密码已使用天数: 420
安装软件: TeamViewer
外接存储: 是
文件传输渠道: 个人微信
生产环境操作: 是
生产变更审批: 未审批
开源协议: GPL-3.0"""

SAMPLES = {
    "expense": SAMPLE_EXPENSE,
    "attendance": SAMPLE_ATTENDANCE,
    "it_spec": SAMPLE_IT,
}


class AuditRequest(BaseModel):
    scene: str = "expense"
    document_text: str


class ResumeRequest(BaseModel):
    thread_id: str
    final_decision: str
    reviewer: str = ""
    comment: str = ""


def _interrupt_payload(result: dict) -> dict | None:
    """兼容不同 LangGraph 版本的 __interrupt__ 返回结构。"""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _view(state: dict, thread_id: str) -> dict:
    """把图状态投影成前端需要的 JSON（只取可序列化字段）。"""
    clauses = state.get("relevant_clauses") or []
    violations = state.get("violations") or []
    return {
        "thread_id": thread_id,
        "scene": state.get("scene"),
        "scene_label": state.get("scene_label") or "",
        "plan": state.get("plan") or [],
        "document_fields": state.get("document_fields") or {},
        "parse_confidence": state.get("parse_confidence"),
        "missing_fields": state.get("missing_fields") or [],
        "engine": clauses[0].get("engine") if clauses else "-",
        "clauses": clauses,
        "dimension_results": state.get("dimension_results") or [],
        "violations": violations,
        "risk_score": state.get("risk_score"),
        "risk_level": state.get("risk_level"),
        "risk_level_label": SEVERITY_LABELS.get(state.get("risk_level"), ""),
        "decision": state.get("decision"),
        "decision_label": DECISION_LABELS.get(state.get("decision"), ""),
        "human_feedback": state.get("human_feedback") or {},
        "report": state.get("report") or "",
        "trace": state.get("trace") or [],
        "llm_enabled": llm_enabled(),
    }


app = FastAPI(title="合规审核多 Agent 平台 · 本地试用")

API_KEY = os.getenv("AUDIT_API_KEY", "").strip()


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """只有设置了 AUDIT_API_KEY 才校验；默认不校验，保持本地试用零配置。"""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="无效的 API Key")


def _sse(event: str, data: dict) -> str:
    return "event: {}\ndata: {}\n\n".format(event, json.dumps(data, ensure_ascii=False))


def _node_events(chunk: dict) -> Iterator[str]:
    """把 stream_mode=updates 的增量翻译成节点事件。"""
    for node, update in (chunk or {}).items():
        if node == "__interrupt__":
            continue
        items = update.get("trace") if isinstance(update, dict) else None
        emitted = False
        for item in items or []:
            if isinstance(item, dict):
                emitted = True
                yield _sse("node", item)
        if not emitted:
            yield _sse("node", {"node": node, "agent": "", "detail": "", "note": "", "elapsed_ms": 0})


def _final_view(config: dict, thread_id: str) -> dict:
    snapshot = GRAPH.get_state(config)
    state = dict(snapshot.values)
    view = _view(state, thread_id)
    pending = bool(snapshot.next)
    view["status"] = "interrupted" if pending else "completed"
    view["review_request"] = (state.get("review_request") or None) if pending else None
    return view


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "llm": llm_enabled(), "scenes": list(SCENES.keys()), "auth": bool(API_KEY)}


@app.get("/api/samples")
def samples() -> dict:
    return {
        "samples": SAMPLES,
        "scenes": [{"key": key, "label": spec.label, "dimensions": len(spec.dimensions)} for key, spec in SCENES.items()],
    }


@app.post("/api/audit", dependencies=[Depends(require_key)])
def run_audit(req: AuditRequest) -> dict:
    scene = req.scene if req.scene in SCENES else "expense"
    thread_id = f"web-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": thread_id}}
    result = GRAPH.invoke({"scene": scene, "document_text": req.document_text}, config)

    review_request = _interrupt_payload(result)
    view = _view(result, thread_id)
    view["status"] = "interrupted" if review_request else "completed"
    view["review_request"] = review_request
    return view


@app.post("/api/audit/stream", dependencies=[Depends(require_key)])
def run_audit_stream(req: AuditRequest) -> StreamingResponse:
    """SSE：逐个节点推送执行进度，结束后推送完整结果。"""
    scene = req.scene if req.scene in SCENES else "expense"
    thread_id = f"web-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": thread_id}}

    def gen() -> Iterator[str]:
        yield _sse("start", {"thread_id": thread_id, "scene": scene})
        try:
            for chunk in GRAPH.stream(
                {"scene": scene, "document_text": req.document_text},
                config,
                stream_mode="updates",
            ):
                for event in _node_events(chunk):
                    yield event
        except Exception as exc:  # noqa: BLE001
            yield _sse("error", {"message": str(exc)})
            return
        yield _sse("done", _final_view(config, thread_id))

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/resume", dependencies=[Depends(require_key)])
def resume(req: ResumeRequest) -> dict:
    config = {"configurable": {"thread_id": req.thread_id}}
    payload = {
        "reviewer": req.reviewer or "人工复核员",
        "final_decision": req.final_decision,
        "comment": req.comment,
    }
    result = GRAPH.invoke(Command(resume=payload), config)
    view = _view(result, req.thread_id)
    view["status"] = "completed"
    view["review_request"] = None
    return view


@app.post("/api/resume/stream", dependencies=[Depends(require_key)])
def resume_stream(req: ResumeRequest) -> StreamingResponse:
    """SSE：推送复核后续跑的节点进度。"""
    config = {"configurable": {"thread_id": req.thread_id}}
    payload = {
        "reviewer": req.reviewer or "人工复核员",
        "final_decision": req.final_decision,
        "comment": req.comment,
    }

    def gen() -> Iterator[str]:
        yield _sse("start", {"thread_id": req.thread_id, "scene": ""})
        try:
            for chunk in GRAPH.stream(Command(resume=payload), config, stream_mode="updates"):
                for event in _node_events(chunk):
                    yield event
        except Exception as exc:  # noqa: BLE001
            yield _sse("error", {"message": str(exc)})
            return
        yield _sse("done", _final_view(config, req.thread_id))

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>合规审核 · 多 Agent 平台</title>
<style>
  :root { --ink:#1F2937; --cap:#6B7280; --tiny:#9AA5B1; --border:#D9DFE7; --fill:#F5F7FA;
          --green:#3E7B5C; --green-fill:#F1F8F4; --red:#B4453C; --amber:#B07A2E; }
  * { box-sizing: border-box; }
  body { margin:0; background:#FBFCFD; color:var(--ink);
         font:14px/1.7 "Microsoft YaHei","PingFang SC",Arial,sans-serif; }
  .wrap { max-width:1180px; margin:0 auto; padding:28px 22px 60px; }
  h1 { font-size:22px; margin:0 0 6px; letter-spacing:.5px; }
  .sub { color:var(--cap); font-size:13px; margin-bottom:22px; }
  .grid { display:grid; grid-template-columns: 420px 1fr; gap:20px; align-items:start; }
  .card { background:#fff; border:1px solid var(--border); border-radius:10px; padding:16px 18px; }
  .card + .card { margin-top:16px; }
  .card h2 { font-size:14px; margin:0 0 12px; padding-bottom:8px; border-bottom:1px solid var(--border);
             color:var(--ink); font-weight:600; }
  select, textarea, input { width:100%; border:1px solid var(--border); border-radius:8px;
             padding:9px 10px; font:inherit; color:var(--ink); background:#fff; }
  textarea { height:330px; resize:vertical; line-height:1.75; font-size:13px; }
  .row { display:flex; gap:8px; margin-top:12px; }
  button { border:1px solid var(--border); background:#fff; color:var(--ink); border-radius:8px;
           padding:9px 14px; font:inherit; cursor:pointer; }
  button.primary { background:var(--green); border-color:var(--green); color:#fff; font-weight:600; }
  button.primary:hover { filter:brightness(1.06); }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; }
  .chip { border:1px solid var(--border); background:var(--fill); color:var(--cap);
          border-radius:999px; padding:2px 10px; font-size:12px; }
  .kv { display:grid; grid-template-columns: 132px 1fr; gap:4px 12px; font-size:12.5px; }
  .kv dt { color:var(--cap); } .kv dd { margin:0; color:var(--ink); word-break:break-all; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th { text-align:left; color:var(--cap); font-weight:500; border-bottom:1px solid var(--border); padding:6px 8px; }
  td { border-bottom:1px solid #EEF1F5; padding:8px; vertical-align:top; }
  .sev-high { color:var(--red); font-weight:600; } .sev-medium { color:var(--amber); font-weight:600; }
  .sev-low { color:var(--cap); }
  .verdict { border-radius:10px; padding:14px 16px; border:1px solid var(--border); background:var(--fill); }
  .verdict.high { background:#FBF1F0; border-color:#E7C7C4; }
  .verdict.medium { background:#FCF6EC; border-color:#E9D6B7; }
  .verdict.low { background:var(--green-fill); border-color:#CDE3D7; }
  .score { font-size:30px; font-weight:700; letter-spacing:.5px; }
  .meta { color:var(--cap); font-size:12px; }
  pre.report { white-space:pre-wrap; background:#fff; border:1px solid var(--border); border-radius:8px;
               padding:14px 16px; font:12.5px/1.75 Consolas,"Microsoft YaHei",monospace; max-height:560px; overflow:auto; }
  .hitl { border:1px solid #CDE3D7; background:var(--green-fill); border-radius:10px; padding:14px 16px; margin-top:16px; }
  .hitl h3 { margin:0 0 6px; font-size:14px; color:#1F3A2C; }
  .hitl .summary { font-size:13px; color:#3E5C4C; margin-bottom:10px; }
  .hitl .opts { display:grid; grid-template-columns: 1fr 1fr; gap:8px; margin-top:10px; }
  .hitl .opts button { text-align:left; }
  .empty { color:var(--tiny); font-size:12.5px; }
  .step { display:flex; gap:8px; font-size:12.5px; padding:6px 0; border-bottom:1px dashed #EDF0F4; }
  .step .n { color:var(--tiny); width:20px; } .step .d { color:var(--cap); }
  .tag-llm { color:var(--green); border-color:#CDE3D7; background:var(--green-fill); }
</style>
</head>
<body>
<div class="wrap">
  <h1>制度驱动的合规审核 · 多 Agent 平台</h1>
  <div class="sub">规则引擎做确定性判定，LLM 只做抽取与措辞，高风险单据中断转人工 —— 下方可直接试用。</div>

  <div class="grid">
    <div>
      <div class="card">
        <h2>① 提交单据</h2>
        <select id="scene"></select>
        <div class="row" style="margin:10px 0 12px">
          <button id="load">载入示例</button>
          <button id="clear">清空</button>
        </div>
        <textarea id="doc" placeholder="粘贴单据文本，格式为 “字段: 值” 每行一条"></textarea>
        <div class="row">
          <button class="primary" id="run" style="flex:1">开始审核</button>
        </div>
        <div class="meta" id="mode" style="margin-top:10px"></div>
      </div>
    </div>

    <div>
      <div class="card" id="resultCard">
        <h2>② 审核结果</h2>
        <div class="empty" id="placeholder">左侧选择场景、载入示例后点“开始审核”。</div>
        <div id="result" style="display:none">
          <div class="verdict" id="verdict"></div>
          <div class="card" style="border:0;padding:14px 0 0">
            <h2>执行计划与轨迹</h2>
            <div class="chips" id="plan"></div>
            <div id="trace" style="margin-top:10px"></div>
          </div>
          <div class="card" style="border:0;padding:14px 0 0">
            <h2>解析字段</h2>
            <div class="meta" id="conf"></div>
            <dl class="kv" id="fields" style="margin-top:8px"></dl>
          </div>
          <div class="card" style="border:0;padding:14px 0 0">
            <h2>命中条款 <span class="meta" id="engine"></span></h2>
            <div id="clauses"></div>
          </div>
          <div class="card" style="border:0;padding:14px 0 0">
            <h2>各维度判定</h2>
            <div class="chips" id="dims"></div>
          </div>
          <div class="card" style="border:0;padding:14px 0 0">
            <h2>违规明细</h2>
            <div id="violations"></div>
          </div>
          <div class="card" style="border:0;padding:14px 0 0">
            <h2>审核报告</h2>
            <pre class="report" id="report"></pre>
          </div>
        </div>
      </div>

      <div class="hitl" id="hitl" style="display:none">
        <h3>③ 人工复核（HITL 已挂起）</h3>
        <div class="summary" id="hitlSummary"></div>
        <div id="hitlList"></div>
        <input id="reviewer" placeholder="复核人，如：财务部 王五" style="margin-top:10px">
        <input id="comment" placeholder="复核意见（可选）" style="margin-top:8px">
        <div class="opts">
          <button data-decision="pass">通过</button>
          <button data-decision="manual_review">转人工处理</button>
          <button data-decision="reject">驳回</button>
          <button id="cancel" style="color:var(--cap)">保持挂起</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const SEV = {high:"高", medium:"中", low:"低"};
let SCENES = [];
let currentThread = null;

const $ = id => document.getElementById(id);
const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

async function boot() {
  const data = await (await fetch("/api/samples")).json();
  SCENES = data.scenes;
  $("scene").innerHTML = SCENES.map(s =>
    `<option value="${s.key}">${esc(s.label)}（${s.dimensions} 维并行）</option>`).join("");
  $("mode").textContent = "当前为离线路径：规则引擎 + 本地条款检索 + 模板报告；设置 AUDIT_LLM=1 / AUDIT_VECTOR=1 可启用模型与向量检索。";
  fillSample();
}
function fillSample() {
  fetch("/api/samples").then(r => r.json()).then(d => { $("doc").value = d.samples[$("scene").value] || ""; });
}

$("scene").onchange = fillSample;
$("load").onclick = fillSample;
$("clear").onclick = () => { $("doc").value = ""; };

$("run").onclick = async () => {
  const text = $("doc").value.trim();
  if (!text) { alert("请先粘贴单据文本"); return; }
  $("run").disabled = true; $("run").textContent = "审核中…";
  $("placeholder").textContent = "正在跑图：解析 → 检索 → 并行判定 → 裁决…";
  $("placeholder").style.display = "block"; $("result").style.display = "none";
  try {
    const res = await (await fetch("/api/audit", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({scene: $("scene").value, document_text: text})
    })).json();
    currentThread = res.thread_id;
    render(res);
  } catch (e) {
    $("placeholder").textContent = "请求失败：" + e;
  } finally {
    $("run").disabled = false; $("run").textContent = "开始审核";
  }
};

function render(d) {
  $("placeholder").style.display = "none";
  $("result").style.display = "block";
  const lvl = d.risk_level || "low";
  const v = $("verdict");
  v.className = "verdict " + lvl;
  v.innerHTML = `<div style="display:flex;align-items:center;gap:16px">
      <div><div class="score">${d.risk_score ?? "-"}</div><div class="meta">风险分（0-100）</div></div>
      <div style="flex:1">
        <div style="font-size:15px;font-weight:600">${esc(d.scene_label || "")} · 风险等级 ${esc(d.risk_level_label || "")}</div>
        <div class="meta">系统决定：<b>${esc(d.decision_label || "")}</b>　|　状态：${d.status === "interrupted" ? "已中断，等待人工复核" : "已完成"}</div>
      </div></div>`;

  $("plan").innerHTML = (d.plan || []).map(p => `<span class="chip">${esc(p)}</span>`).join("");
  $("trace").innerHTML = (d.trace || []).map((t, i) =>
    `<div class="step"><div class="n">${i+1}</div><div><b>${esc(t.agent || t.node)}</b>
     <div class="d">${esc(t.detail || "")}${t.note ? " · " + esc(t.note) : ""}　<span class="meta">${t.elapsed_ms ?? 0}ms</span></div></div></div>`).join("");

  const f = d.document_fields || {};
  $("conf").textContent = `解析置信度 ${d.parse_confidence ?? "-"}${(d.missing_fields && d.missing_fields.length) ? " · 缺失字段：" + d.missing_fields.join("、") : ""}`;
  $("fields").innerHTML = Object.entries(f).map(([k, val]) =>
    `<dt>${esc(k)}</dt><dd>${esc(typeof val === "object" ? JSON.stringify(val) : val)}</dd>`).join("") ||
    `<dd class="empty">未解析到字段</dd>`;

  $("engine").textContent = d.engine && d.engine !== "-" ? "（检索通路：" + d.engine + "）" : "";
  $("clauses").innerHTML = (d.clauses || []).length
    ? (d.clauses || []).map(c => `<div class="step"><div class="n">§</div><div>
        <b>${esc(c.clause_id)} ${esc(c.heading)}</b> <span class="meta">得分 ${c.score ?? "-"}</span>
        <div class="d">${esc((c.text || "").slice(0, 150))}${(c.text || "").length > 150 ? "…" : ""}</div></div></div>`).join("")
    : `<div class="empty">未命中条款</div>`;

  $("dims").innerHTML = (d.dimension_results || []).map(r =>
    `<span class="chip${r.engine === "rule_engine+llm" ? " tag-llm" : ""}">${esc(r.dimension_label)} · 命中 ${r.violation_count} 项</span>`).join("");

  const vs = d.violations || [];
  $("violations").innerHTML = vs.length ? `<table><thead><tr>
      <th style="width:34px">#</th><th style="width:92px">维度</th><th style="width:88px">规则</th>
      <th>违规项 / 依据</th><th style="width:52px">严重度</th></tr></thead><tbody>
      ${vs.map((x, i) => `<tr><td>${i+1}</td><td>${esc(x.dimension_label || "")}</td>
        <td>${esc(x.rule_id || "")}</td>
        <td><b>${esc(x.title || "")}</b><div class="meta">${esc(x.detail || "")}</div>
        <div class="meta">依据：${esc(x.basis || "")}</div>
        <div class="meta">建议：${esc(x.suggest || "")}</div></td>
        <td class="sev-${esc(x.severity || "low")}">${esc(x.severity_label || SEV[x.severity] || "")}</td></tr>`).join("")}
      </tbody></table>` : `<div class="empty">未发现违规项</div>`;

  $("report").textContent = d.report || "（报告生成中）";

  const rr = d.review_request;
  if (d.status === "interrupted" && rr) {
    $("hitl").style.display = "block";
    $("hitlSummary").innerHTML = `${esc(rr.summary || "")}<br>
      <span class="meta">单号 ${esc(rr.doc_no || "-")} · 风险分 ${rr.risk_score} · 系统建议：${esc(rr.system_decision_label || "")}</span>`;
    $("hitlList").innerHTML = (rr.violations || []).map((x, i) =>
      `<div class="step"><div class="n">${i+1}</div><div><b>${esc(x.title || "")}</b>
       <div class="d">${esc(x.detail || "")}</div></div></div>`).join("");
    $("hitl").scrollIntoView({behavior:"smooth", block:"nearest"});
  } else {
    $("hitl").style.display = "none";
  }
}

document.querySelectorAll("[data-decision]").forEach(btn => {
  btn.onclick = async () => {
    if (!currentThread) return;
    btn.disabled = true;
    try {
      const res = await (await fetch("/api/resume", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({
          thread_id: currentThread,
          final_decision: btn.dataset.decision,
          reviewer: $("reviewer").value || "人工复核员",
          comment: $("comment").value
        })
      })).json();
      render(res);
    } catch (e) { alert("恢复失败：" + e); }
    finally { btn.disabled = false; }
  };
});
$("cancel").onclick = () => { $("hitl").style.display = "none"; $("hitl").style.display = "none"; };

boot();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run("audit_agent.webapp:app", host="127.0.0.1", port=8017, reload=False)
