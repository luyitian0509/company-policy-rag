"""Agent 循环：LLM function calling 路径 + 离线规则 planner，共用同一套工具执行与审批挂起。

核心设计：
- 工具调用统一走 `tools.call_tool`，异常被转成结构化错误回填给模型（降级而不是崩掉）；
- 写操作（submit_request / cancel_request）不直接执行，先发 approval_required 事件挂起，
  等 HTTP POST /api/approve 唤醒，再执行并继续对话；
- 没有 DEEPSEEK_API_KEY 时自动降级到离线规则 planner，保证无网络也能完整演示。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx

from . import config, mcp_client, store, tools

SYSTEM_PROMPT = (
    "你是「公司制度与人事事务助手」，可以调用工具查询公司制度与人事数据，并代为办理请假、报销等申请。\n"
    "工作规则：\n"
    "1. 先调用工具拿事实，再回答。绝不编造条款号、余额、单号、金额、审批状态。\n"
    "2. 制度类问题必须引用工具返回的条款号与出处（如《费用报销管理制度》4.3 住宿标准）。\n"
    "3. 写操作（submit_request / cancel_request）会挂起等待人工确认；确认结果会在工具返回里，"
    "不要因为一次没返回就重复调用，也不要替用户假设已同意。\n"
    "4. 工具返回 ok=false 时，阅读 message 与 hint：能换工具解决就换（例如 search_policy 无结果改用 search_faq），"
    "否则如实告知用户失败原因，不要假装成功。\n"
    "5. 缺少关键参数时先向用户追问，不要瞎猜；但用户说的是「我」或未指明谁时，默认按当前登录员工"
    "（工号 E1001 张三）处理，并在回答里说明这一假设。\n"
    "6. 用户说「下周三」「明天」等相对日期时，先换算成具体 YYYY-MM-DD 再调用工具。\n"
    "7. 用中文回答，简洁、给数字、给依据，最多 5 句话。"
)

Emit = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class PendingCall:
    call_id: str
    name: str
    args: dict[str, Any]
    preview: str
    approved: bool | None = None
    note: str = ""
    event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class Session:
    session_id: str
    history: list[dict[str, str]] = field(default_factory=list)   # 最近 10 轮对话
    pending: dict[str, PendingCall] = field(default_factory=dict)
    counter: int = 0
    default_employee: str = "E1001"

    def next_call_id(self) -> str:
        self.counter += 1
        return f"c{self.counter}"

    def remember(self, message: str, answer: str) -> None:
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": answer})
        keep = config.HISTORY_TURNS * 2
        if len(self.history) > keep:
            self.history = self.history[-keep:]


class SessionStore:
    """内存会话存储：最近 10 轮记忆 + 待确认的写操作。"""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session:
        sid = (session_id or "default").strip() or "default"
        if sid not in self._sessions:
            self._sessions[sid] = Session(session_id=sid)
        return self._sessions[sid]

    def approve(self, session_id: str, call_id: str, approved: bool, note: str = "") -> bool:
        session = self._sessions.get((session_id or "default").strip() or "default")
        if not session:
            return False
        pending = session.pending.get(call_id)
        if not pending or pending.event.is_set():
            return False
        pending.approved = approved
        pending.note = note or ""
        pending.event.set()
        return True

    def reset(self, session_id: str) -> None:
        sid = (session_id or "default").strip() or "default"
        session = self._sessions.get(sid)
        if session:
            for pending in session.pending.values():
                pending.approved = False
                pending.note = "会话已重置"
                pending.event.set()
        self._sessions.pop(sid, None)


# --------------------------------------------------------------------------- #
# 工具执行 + 审批挂起（两条路径共用）
# --------------------------------------------------------------------------- #
class ToolRunner:
    def __init__(self, sessions: SessionStore) -> None:
        self.sessions = sessions

    async def call(
        self,
        session: Session,
        emit: Emit,
        name: str,
        args: dict[str, Any],
        call_id: str | None = None,
    ) -> dict[str, Any]:
        args = args if isinstance(args, dict) else {}
        cid = call_id or session.next_call_id()
        await emit({"type": "tool_call", "id": cid, "name": name, "args": args})

        if name in config.WRITE_TOOLS:
            rejected = await self._wait_approval(session, emit, cid, name, args)
            if rejected is not None:
                return rejected

        started = time.perf_counter()
        executor = await mcp_client.get_executor()
        result = await executor.call(name, args)
        elapsed = int((time.perf_counter() - started) * 1000)
        notice = executor.consume_notice()
        if notice:
            await emit({"type": "status", "text": notice})
        event = {
            "type": "tool_result",
            "id": cid,
            "ok": bool(result.get("ok")),
            "summary": result.get("summary", ""),
            "data": result.get("data", {}),
            "elapsed_ms": elapsed,
        }
        await emit(event)
        return event

    async def _wait_approval(
        self, session: Session, emit: Emit, cid: str, name: str, args: dict[str, Any]
    ) -> dict[str, Any] | None:
        """写操作：发 approval_required + 挂起等 /api/approve。返回 None 表示已获批可执行。"""
        preview = tools.preview_write(name, args)
        pending = PendingCall(call_id=cid, name=name, args=args, preview=preview)
        session.pending[cid] = pending
        await emit(
            {
                "type": "approval_required",
                "id": cid,
                "name": name,
                "args": args,
                "preview": preview,
            }
        )
        try:
            await asyncio.wait_for(pending.event.wait(), timeout=config.APPROVAL_TIMEOUT_S)
        except asyncio.TimeoutError:
            return {
                "type": "tool_result",
                "id": cid,
                "ok": False,
                "summary": f"等待人工确认超时（{config.APPROVAL_TIMEOUT_S} 秒），写操作未执行",
                "data": {"ok": False, "error": "approval_timeout", "message": "人工确认超时", "hint": "需要用户重新发起并确认"},
                "elapsed_ms": 0,
            }
        finally:
            session.pending.pop(cid, None)

        if not pending.approved:
            note = pending.note or "用户未同意"
            return {
                "type": "tool_result",
                "id": cid,
                "ok": False,
                "summary": f"用户拒绝了该写操作（{note}），未落库",
                "data": {"ok": False, "error": "user_rejected", "message": f"用户拒绝：{note}", "hint": "不要重试，改为询问用户是否需要修改后重新提交"},
                "elapsed_ms": 0,
            }
        return None


# --------------------------------------------------------------------------- #
# 离线规则 planner
# --------------------------------------------------------------------------- #
_CN_NUM = {"零": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
           "九": 9, "十": 10, "十一": 11, "十二": 12, "十三": 13, "十四": 14, "十五": 15}
_WEEKDAY = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_LEAVE_WORDS = {"年假": "annual", "病假": "sick", "调休": "comp", "事假": "personal", "婚假": "marriage"}


def _detect_employee_id(message: str, session: Session) -> str:
    m = re.search(r"\bE\d{4}\b", message, re.IGNORECASE)
    if m:
        return m.group(0).upper()
    for emp in store.all_employees():
        if emp["name"] in message:
            return emp["employee_id"]
    return session.default_employee


def _parse_date(message: str) -> date:
    today = date.today()
    m = re.search(r"(20\d{2})-(\d{1,2})-(\d{1,2})", message)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = re.search(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", message)
    if m:
        try:
            target = date(today.year, int(m.group(1)), int(m.group(2)))
            return target
        except ValueError:
            pass
    if "后天" in message:
        return today + timedelta(days=2)
    if "明天" in message or "明日" in message:
        return today + timedelta(days=1)
    if "今天" in message or "今日" in message:
        return today
    m = re.search(r"(下|本|这)(?:个)?(?:周|星期|礼拜)([一二三四五六日天])", message)
    if m:
        prefix, day_cn = m.group(1), m.group(2)
        target_wd = _WEEKDAY[day_cn]
        if prefix == "下":
            monday = today + timedelta(days=7 - today.weekday())
        else:
            monday = today - timedelta(days=today.weekday())
        return monday + timedelta(days=target_wd)
    return today + timedelta(days=1)


def _parse_days(message: str, default: float = 1.0) -> float:
    m = re.search(r"(\d+(?:\.5)?)\s*天", message)
    if m:
        return float(m.group(1))
    m = re.search(r"([一二两三四五六七八九十]{1,2})\s*天", message)
    if m:
        return float(_CN_NUM.get(m.group(1), default))
    return default


def _leave_type(message: str) -> str:
    for word, code in _LEAVE_WORDS.items():
        if word in message:
            return code
    return "annual"


def _detect_city(message: str) -> str:
    for city in store.CITY_TIER:
        if city in message:
            return city
    m = re.search(r"([ABCabc])\s*[线档]", message)
    if m:
        return m.group(1).upper()
    return ""


def _detect_category(message: str) -> str:
    if re.search(r"住|酒店|房费", message):
        return "住宿"
    if re.search(r"餐|吃饭|伙食", message):
        return "餐补"
    if re.search(r"打车|交通|地铁", message):
        return "市内交通"
    if re.search(r"招待|宴请", message):
        return "业务招待"
    return "住宿"


class OfflinePlanner:
    """规则式 planner：关键词 → 工具序列，返回体面的自然语言结论。"""

    mode = "offline"

    def __init__(self, sessions: SessionStore) -> None:
        self.sessions = sessions
        self.runner = ToolRunner(sessions)

    async def stream(self, session_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        session = self.sessions.get(session_id)
        async for event in _drive(lambda emit: self._run(session, message, emit)):
            yield event

    async def _run(self, session: Session, message: str, emit: Emit) -> None:
        msg = message.strip()
        await emit({"type": "status", "text": "正在思考…"})

        intent = _detect_intent(msg)
        await emit({"type": "plan", "text": _PLAN_TEXT[intent](msg, session)})

        results: list[tuple[str, dict[str, Any]]] = []
        async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            if results:
                await emit({"type": "status", "text": "继续执行下一步…"})
            event = await self.runner.call(session, emit, name, args)
            results.append((name, event))
            return event

        final_text = await _INTENT_HANDLERS[intent](self, msg, session, call, results)

        if not final_text:
            final_text = _fallback_final(results)
        session.remember(message, final_text)
        await emit({"type": "final", "text": final_text})


_PLAN_TEXT: dict[str, Callable[[str, Session], str]] = {
    "leave": lambda m, s: "先查员工档案，再看年假余额，最后提交请假申请（写操作需你确认）",
    "cancel": lambda m, s: "先定位员工，列出他的申请单，再撤销指定单号（写操作需你确认）",
    "audit": lambda m, s: "先按制度逐条核对这张单据的金额、城市、日期与票据要素",
    "limit": lambda m, s: "先查城市分档的费用上限，再回制度原文确认条款依据",
    "balance": lambda m, s: "先查员工档案，再看年假/病假/调休余额",
    "requests": lambda m, s: "先定位员工，再列出他的申请单与处理状态",
    "policy": lambda m, s: "先检索制度条款，必要时再看 FAQ 标准答案",
    "faq": lambda m, s: "先检索 FAQ 知识库里的标准答案",
    "employee": lambda m, s: "按姓名/工号查询员工档案",
    "travel": lambda m, s: "先查员工档案与目的地标准，再提交出差申请（写操作需你确认）",
    "fallback": lambda m, s: "先检索制度与 FAQ，判断问题属于哪类业务",
}


def _detect_intent(msg: str) -> str:
    if re.search(r"撤销|取消|撤回", msg) and re.search(r"申请|单子|单据|请假|报销单|REQ", msg, re.IGNORECASE):
        return "cancel"
    if re.search(r"报销单|单据|这张单|这单|发票|超标|能报吗|有问题吗|看看这|帮我看看|审一下|审核", msg):
        return "audit"
    if re.search(r"(请|休|用|申请).{0,6}(年假|病假|调休|事假|婚假)|请假", msg):
        return "leave"
    if re.search(r"出差申请|申请出差|要去.{0,6}(出差)|安排出差", msg):
        return "travel"
    if re.search(r"余额|还剩|剩几天|还有几天|剩多少", msg):
        return "balance"
    if re.search(r"我的申请|申请状态|申请进度|到哪一步|提交的申请|查申请", msg):
        return "requests"
    if re.search(r"住宿|餐补|补贴|标准|上限|能报多少", msg):
        return "limit"
    if re.search(r"五险一金|年终奖|公积金|电脑|密码|VPN|打卡机|新同事|股权|培训费", msg):
        return "faq"
    if re.search(r"制度|规定|多久|多少天|怎么算|如何|比例|流程|时限|可以吗|能不能", msg):
        return "policy"
    if re.search(r"工号|档案|部门|职级|入职|我是谁|查一下|查查", msg):
        return "employee"
    return "fallback"


async def _h_leave(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    emp_id = _detect_employee_id(msg, session)
    start = _parse_date(msg)
    days = _parse_days(msg)
    end = start + timedelta(days=int(days) - 1) if days >= 1 else start
    leave_type = _leave_type(msg)

    emp_ev = await call("get_employee", {"keyword": emp_id})
    if not emp_ev["ok"]:
        return f"没找到你说的员工（{emp_ev['summary']}）。请提供准确姓名或工号，我再帮你走请假流程。"
    real_id = emp_ev["data"]["employee_id"]

    bal_ev = await call("get_leave_balance", {"employee_id": real_id})
    remaining = bal_ev["data"].get("annual_remaining") if bal_ev["ok"] else None

    payload = {
        "leave_type": leave_type,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days": days,
        "reason": _reason(msg),
    }
    submit_ev = await call("submit_request", {"employee_id": real_id, "request_type": "leave", "payload": payload})

    name = emp_ev["data"]["name"]
    dept = emp_ev["data"]["department"]
    type_cn = {"annual": "年假", "sick": "病假", "comp": "调休", "personal": "事假", "marriage": "婚假"}[leave_type]
    span = start.isoformat() if days <= 1 else f"{start.isoformat()} 至 {end.isoformat()}"

    if submit_ev["ok"]:
        rid = submit_ev["data"]["request_id"]
        left = f"年假余额还剩 {remaining:g} 天" if remaining is not None else "假期余额正常"
        return (
            f"已为{name}（{real_id}，{dept}）提交{type_cn}申请：{span}，共 {days:g} 天，"
            f"单号 {rid}，当前状态待审批。申请前{left}，审批通过后会从额度中扣减；如需修改可说「撤销申请 {rid}」。"
        )
    if submit_ev["data"].get("error") == "user_rejected":
        return (
            f"好的，这次{type_cn}申请没有提交（你取消了人工确认）。{name}当前年假余额 "
            f"{remaining:g} 天，需要重新提交随时告诉我。" if remaining is not None
            else f"好的，这次{type_cn}申请没有提交（你取消了人工确认），需要重新提交随时告诉我。"
        )
    return f"请假申请没提交成功：{submit_ev['summary']}。需要调整日期或类型后我再试一次。"


async def _h_cancel(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    emp_id = _detect_employee_id(msg, session)
    emp_ev = await call("get_employee", {"keyword": emp_id})
    if not emp_ev["ok"]:
        return f"没找到要撤销申请的员工：{emp_ev['summary']}。"
    real_id = emp_ev["data"]["employee_id"]

    listed = await call("list_requests", {"employee_id": real_id, "status": "all"})
    rows = listed["data"].get("requests", []) if listed["ok"] else []
    target = re.search(r"REQ-\d{8}-\d{4}", msg, re.IGNORECASE)
    request_id = target.group(0).upper() if target else ""
    if not request_id:
        candidates = [r for r in rows if r["status"] in ("pending", "approved")]
        if not candidates:
            return f"{emp_ev['data']['name']}名下没有可撤销的申请单（已全部驳回或撤销）。"
        request_id = candidates[0]["request_id"]

    cancel_ev = await call("cancel_request", {"request_id": request_id})
    if cancel_ev["ok"]:
        return f"已撤销申请单 {request_id}，状态改为已撤销，无需再走审批。需要重新提交请直接说。"
    if cancel_ev["data"].get("error") == "user_rejected":
        return f"好的，{request_id} 保持原状，没有撤销。"
    return f"撤销失败：{cancel_ev['summary']}。"


async def _h_audit(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    quote = msg
    m = re.search(r"[：:]\s*(.+)$", msg)
    if m and len(m.group(1)) > 6:
        quote = m.group(1)
    scene = "leave" if re.search(r"请假|病假|年假", msg) else "expense"
    ev = await call("audit_document", {"text": quote, "scene": scene})
    if not ev["ok"]:
        return f"这张单据我暂时审不了：{ev['summary']}。请补充金额、城市、日期等要素。"
    data = ev["data"]
    issues = data.get("issues", [])
    lines = [f"审核结论：{data['conclusion']}。"]
    if issues:
        for issue in issues[:3]:
            lines.append(f"· {issue['rule']}（{issue['level']}风险）：{issue['detail']}")
    elif data.get("passed"):
        lines.append("· " + "；".join(data["passed"][:3]))
    if data.get("extracted", {}).get("max_amount"):
        lines.append(f"抽取要素：金额 {data['extracted']['max_amount']:g} 元，城市 {data['extracted'].get('city') or '未识别'}。")
    lines.append("依据：《费用报销管理制度》2.1/2.2/4.3 条与差旅标准表。")
    return "\n".join(lines)


async def _h_limit(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    city = _detect_city(msg) or "杭州"
    category = _detect_category(msg)
    limit_ev = await call("query_expense_limit", {"city_tier": city, "category": category})
    policy_ev = await call("search_policy", {"query": f"{category}标准 差旅 报销", "top_k": 2})
    if not limit_ev["ok"]:
        return f"没查到 {city} 的{category}标准：{limit_ev['summary']}。"
    d = limit_ev["data"]
    others = "、".join(f"{i['category']} {i['limit_amount']:g} {i['unit']}" for i in d.get("same_tier", []))
    text = (
        f"{d['city'] or str(d['city_tier']) + ' 档'}属于 {d['tier_name']}，{d['category']}标准上限是 "
        f"{d['limit_amount']:g} {d['unit']}；同档其他标准：{others}。"
    )
    if policy_ev["ok"] and policy_ev["data"]["results"]:
        top = policy_ev["data"]["results"][0]
        text += f"\n制度依据：《{top['source'].split('（')[0]}》{top['clause']} {top['title']}——{top['snippet'][:90]}"
    text += "\n超出部分按制度由个人承担；特殊情况需超标要提前申请审批。"
    return text


async def _h_balance(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    emp_id = _detect_employee_id(msg, session)
    emp_ev = await call("get_employee", {"keyword": emp_id})
    if not emp_ev["ok"]:
        return f"没找到这个员工：{emp_ev['summary']}。"
    bal_ev = await call("get_leave_balance", {"employee_id": emp_ev["data"]["employee_id"]})
    if not bal_ev["ok"]:
        return f"查不到假期余额：{bal_ev['summary']}。"
    d = bal_ev["data"]
    return (
        f"{d['name']}（{d['employee_id']}，{d['department']}）当前年假剩余 {d['annual_remaining']:g} 天"
        f"（额度 {d['annual_total']:g}，已用 {d['annual_used']:g}），病假剩余 {d['sick_remaining']:g} 天，"
        f"调休 {d['comp_remaining']:g} 天。年假按自然年计算，最小单位半天；需要请假可以直接说日期。"
    )


async def _h_requests(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    emp_id = _detect_employee_id(msg, session)
    emp_ev = await call("get_employee", {"keyword": emp_id})
    if not emp_ev["ok"]:
        return f"没找到这个员工：{emp_ev['summary']}。"
    status = "pending" if re.search(r"待审批|处理中|进度", msg) else "all"
    listed = await call("list_requests", {"employee_id": emp_ev["data"]["employee_id"], "status": status})
    rows = listed["data"].get("requests", []) if listed["ok"] else []
    if not rows:
        return f"{emp_ev['data']['name']}名下没有{'待审批' if status == 'pending' else ''}申请记录。"
    status_cn = {"pending": "待审批", "approved": "已通过", "rejected": "已驳回", "cancelled": "已撤销"}
    lines = [f"{emp_ev['data']['name']}（{emp_ev['data']['employee_id']}）共 {len(rows)} 条申请："]
    for r in rows[:5]:
        p = r.get("payload", {})
        detail = (
            f"{p.get('start')}~{p.get('end')} {p.get('days')}天" if r["request_type"] == "leave"
            else f"{p.get('category', '费用')} {p.get('amount', '')} 元"
        )
        lines.append(f"· {r['request_id']}｜{r['request_type']}｜{detail}｜{status_cn.get(r['status'], r['status'])}")
    return "\n".join(lines)


async def _h_policy(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    ev = await call("search_policy", {"query": msg, "top_k": 2})
    if not ev["ok"]:
        faq_ev = await call("search_faq", {"query": msg, "top_k": 3})
        if faq_ev["ok"] and faq_ev["data"]["results"]:
            top = faq_ev["data"]["results"][0]
            return f"制度原文没检索到直接条款，FAQ 里有相近答案：「{top['question']}」→ {top['answer']}"
        return "这个制度问题我在现有 4 份制度里没有检索到对应条款，建议向 HR（分机 8001）确认，我不瞎编。"
    hits = ev["data"]["results"]
    lines = []
    for hit in hits[:2]:
        lines.append(f"《{hit['source'].split('（')[0]}》{hit['clause']} {hit['title']}：{hit['snippet'][:110]}")
    return "\n".join(lines)


async def _h_faq(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    ev = await call("search_faq", {"query": msg, "top_k": 3})
    if ev["ok"] and ev["data"]["results"]:
        top = ev["data"]["results"][0]
        return f"「{top['question']}」\n{top['answer']}"
    return "FAQ 里没有匹配到，换个关键词我再查一次。"


async def _h_employee(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    emp_id = _detect_employee_id(msg, session)
    ev = await call("get_employee", {"keyword": emp_id})
    if not ev["ok"]:
        return f"没查到：{ev['summary']}。可以说姓名或工号（如 E1001）。"
    d = ev["data"]
    return (
        f"{d['name']}，工号 {d['employee_id']}，{d['department']} {d['level']} {d['title']}，"
        f"{d['hire_date']} 入职，直属上级 {d['manager']}，邮箱 {d['email']}。"
    )


async def _h_travel(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    emp_id = _detect_employee_id(msg, session)
    emp_ev = await call("get_employee", {"keyword": emp_id})
    if not emp_ev["ok"]:
        return f"没找到这个员工：{emp_ev['summary']}。"
    city = _detect_city(msg)
    if city:
        await call("query_expense_limit", {"city_tier": city, "category": "住宿"})
    start = _parse_date(msg)
    days = _parse_days(msg)
    payload = {
        "destination": city or "待定",
        "start": start.isoformat(),
        "days": days,
        "purpose": _reason(msg),
    }
    ev = await call("submit_request", {"employee_id": emp_ev["data"]["employee_id"], "request_type": "travel", "payload": payload})
    if ev["ok"]:
        return f"已提交出差申请：{city or '目的地待定'}，{start.isoformat()} 起 {days:g} 天，单号 {ev['data']['request_id']}，待审批。"
    if ev["data"].get("error") == "user_rejected":
        return "出差申请没有提交（你取消了确认），需要时再告诉我。"
    return f"出差申请提交失败：{ev['summary']}。"


async def _h_fallback(planner: OfflinePlanner, msg: str, session: Session, call, results) -> str:
    ev = await call("search_policy", {"query": msg, "top_k": 2})
    faq_ev = await call("search_faq", {"query": msg, "top_k": 2})
    parts = []
    if ev["ok"] and ev["data"]["results"]:
        top = ev["data"]["results"][0]
        parts.append(f"制度里最相关的是《{top['source'].split('（')[0]}》{top['clause']} {top['title']}：{top['snippet'][:100]}")
    if faq_ev["ok"] and faq_ev["data"]["results"]:
        faq = faq_ev["data"]["results"][0]
        parts.append(f"FAQ 相近问题「{faq['question']}」的答案是：{faq['answer'][:100]}")
    if parts:
        return "\n".join(parts) + "\n需要我帮你走请假、报销或查询余额，直接说具体需求即可。"
    return (
        "我负责公司制度问答、员工档案/假期/申请查询、差旅标准、单据审核，以及代提交请假/报销申请。"
        "可以说「我还有几天年假」「杭州住宿标准多少」「这张报销单帮我看看」或「我想请下周三的年假」。"
    )


_INTENT_HANDLERS: dict[str, Callable[..., Any]] = {
    "leave": _h_leave,
    "cancel": _h_cancel,
    "audit": _h_audit,
    "limit": _h_limit,
    "balance": _h_balance,
    "requests": _h_requests,
    "policy": _h_policy,
    "faq": _h_faq,
    "employee": _h_employee,
    "travel": _h_travel,
    "fallback": _h_fallback,
}


def _reason(msg: str) -> str:
    m = re.search(r"(?:因为|由于|事由[:：]?|原因是)\s*([^，。；;]+)", msg)
    return m.group(1).strip() if m else "个人事务"


def _fallback_final(results: list[tuple[str, dict[str, Any]]]) -> str:
    if not results:
        return "抱歉，这次没能得出结果，请换个说法再试一次。"
    lines = []
    for name, ev in results:
        mark = "✓" if ev["ok"] else "✗"
        lines.append(f"{mark} {name}：{ev['summary']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# LLM planner（DeepSeek function calling）
# --------------------------------------------------------------------------- #
class LLMPlanner:
    mode = "llm"

    def __init__(self, sessions: SessionStore) -> None:
        self.sessions = sessions
        self.runner = ToolRunner(sessions)
        self.api_key = config.deepseek_api_key()

    async def stream(self, session_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        session = self.sessions.get(session_id)
        fallback = OfflinePlanner(self.sessions)
        async for event in _drive(lambda emit: self._run(session, message, fallback, emit)):
            yield event

    async def _run(self, session: Session, message: str, fallback: OfflinePlanner, emit: Emit) -> None:
        await emit({"type": "status", "text": "正在思考…"})
        today = date.today()
        weekday_cn = "一二三四五六日"[today.weekday()]
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}\n今天是 {today.isoformat()}（星期{weekday_cn}）。"
                "用户说「下周三」「明天」等相对日期时，以此日期为基准换算成具体 YYYY-MM-DD。",
            }
        ]
        messages.extend(session.history[-config.HISTORY_TURNS * 2:])
        messages.append({"role": "user", "content": message})

        try:
            for round_no in range(config.MAX_TOOL_ROUNDS):
                payload = await self._chat(messages, with_tools=True)
                choice = payload["choices"][0]["message"]
                tool_calls = choice.get("tool_calls") or []

                if not tool_calls:
                    text = (choice.get("content") or "").strip() or "抱歉，这次没想好怎么回答，请换个说法。"
                    session.remember(message, text)
                    await emit({"type": "final", "text": text})
                    return

                names = "、".join(tc["function"]["name"] for tc in tool_calls)
                plan_text = (choice.get("content") or "").strip()
                await emit(
                    {
                        "type": "plan",
                        "text": (plan_text + "；" if plan_text else "")
                        + f"第 {round_no + 1} 轮调用 {len(tool_calls)} 个工具：{names}",
                    }
                )

                messages.append(
                    {
                        "role": "assistant",
                        "content": choice.get("content") or "",
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["function"]["name"],
                                    "arguments": tc["function"]["arguments"],
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                results = await asyncio.gather(
                    *[
                        self.runner.call(
                            session,
                            emit,
                            tc["function"]["name"],
                            _parse_args(tc["function"].get("arguments")),
                            call_id=tc["id"],
                        )
                        for tc in tool_calls
                    ]
                )
                for event, tc in zip(results, tool_calls):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(
                                {
                                    "ok": event["ok"],
                                    "summary": event["summary"],
                                    "data": event["data"],
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )

            # 超出轮次上限：强制收尾（不再给工具）
            await emit({"type": "status", "text": "已达到 6 轮工具调用上限，正在强制收尾…"})
            messages.append(
                {"role": "user", "content": "请不要再调用工具，基于以上结果用中文直接给出最终结论。"}
            )
            payload = await self._chat(messages, with_tools=False)
            text = (payload["choices"][0]["message"].get("content") or "").strip() or _fallback_final([])
            session.remember(message, text)
            await emit({"type": "final", "text": text + "\n（已触及工具调用轮次上限，结论可能不完整）"})
            return

        except Exception as exc:  # 网络/鉴权失败 → 降级到离线 planner，别让前端一片空白
            await emit(
                {
                    "type": "error",
                    "message": f"DeepSeek 调用失败：{type(exc).__name__}: {exc}；已自动切换到离线规划继续执行",
                }
            )
            await fallback._run(session, message, emit)

    async def _chat(self, messages: list[dict[str, Any]], with_tools: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": config.DEEPSEEK_MODEL,
            "messages": messages,
            "temperature": 0.2,
            "stream": False,
        }
        if with_tools:
            body["tools"] = tools.openai_tool_schemas()
            body["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=config.LLM_TIMEOUT_S) as client:
            resp = await client.post(config.DEEPSEEK_BASE_URL, json=body, headers=headers)
            resp.raise_for_status()
            return resp.json()


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


# --------------------------------------------------------------------------- #
# 事件驱动：把 planner 的内部 emit 转成 async 事件流
# --------------------------------------------------------------------------- #
async def _drive(run: Callable[[Emit], Awaitable[None]]) -> AsyncIterator[dict[str, Any]]:
    """跑一个负责 emit 的协程，把事件按顺序推给 SSE。异常统一转成 error 事件。"""
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def emit(event: dict[str, Any]) -> None:
        await queue.put(event)

    async def runner() -> None:
        try:
            await run(emit)
        except Exception as exc:  # 任何未捕获异常都不能让 SSE 静默断流
            await queue.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            await queue.put(None)

    task = asyncio.create_task(runner())
    while True:
        event = await queue.get()
        if event is None:
            break
        yield event
    await task


_sessions = SessionStore()


def get_sessions() -> SessionStore:
    return _sessions


def get_planner() -> OfflinePlanner | LLMPlanner:
    store.ensure_db()
    if config.planner_mode() == "llm":
        return LLMPlanner(_sessions)
    return OfflinePlanner(_sessions)
