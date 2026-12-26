"""9 个 MCP 工具的业务实现（纯函数，返回 dict）。

约定：
- 成功返回 {"summary": 给模型看的一句话结论, "data": 结构化明细}
- 失败抛 ToolError(code, message, hint)，由 planner 转成结构化错误回填给模型
- 所有工具都是同步函数，不依赖 audit_agent / Milvus / MySQL
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from typing import Any, Callable

from . import store


class ToolError(Exception):
    """带错误码与修复提示的工具异常，用于让模型自我纠正。"""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def as_data(self) -> dict[str, Any]:
        return {"ok": False, "error": self.code, "message": self.message, "hint": self.hint}


# --------------------------------------------------------------------------- #
# 工具描述（MCP 工具描述 = 模型选工具的唯一依据，写详细一点）
# --------------------------------------------------------------------------- #
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "search_policy",
        "kind": "read",
        "title": "检索公司制度条款",
        "description": (
            "在公司的 4 份正式制度（员工手册、费用报销管理制度、考勤管理制度、IT与信息安全规范）中做语义检索，"
            "返回最相关条款的条款号、标题、原文片段与出处。\n"
            "适用场景：用户询问制度「怎么规定」类问题，例如年假天数、加班费倍数、病假流程、报销时限、"
            "密码策略、竞业限制等；也用于为另一次工具调用提供制度依据。\n"
            "不适用：查具体某个人的假期余额请用 get_leave_balance；查住宿/餐补的具体金额上限请优先用 "
            "query_expense_limit；查高频问答的标准化答案可用 search_faq。\n"
            "返回的 snippet 是原文片段，回答时请引用条款号与出处，不要编造未检索到的条款。"
        ),
        "params": [
            {
                "name": "query",
                "type": "string",
                "required": True,
                "description": "检索词或问题，中文自然语言即可，例如「年假怎么算」「住宿标准」「密码多久换一次」。建议只放关键词，不要带人名。",
            },
            {
                "name": "top_k",
                "type": "integer",
                "required": False,
                "default": 3,
                "description": "返回条款条数，默认 3，范围 1-10。制度类问题 3 条足够，比对多个标准时可放宽到 5。",
            },
        ],
    },
    {
        "name": "search_faq",
        "kind": "read",
        "title": "检索制度 FAQ",
        "description": (
            "在公司 FAQ 知识库（约 65 条已审核的标准问答）中模糊匹配，返回最相近的问题与标准答案。\n"
            "适用场景：用户问的是高频问题，想要一句可以直接回复的标准答案，例如「五险一金比例」「年终奖什么时候发」"
            "「新同事电脑怎么领」。\n"
            "与 search_policy 的区别：FAQ 给的是审核过的标准答案（更简洁，可直接转述），search_policy 给的是制度原文"
            "（更权威，可引用条款号）。需要引用条款时用 search_policy；只想快速答一句话用 search_faq。\n"
            "不适用：查询员工个人信息、假期余额、申请单状态等业务数据。"
        ),
        "params": [
            {
                "name": "query",
                "type": "string",
                "required": True,
                "description": "用户问题原文或关键词，例如「婚假多少天」「密码多久换一次」。",
            },
            {
                "name": "top_k",
                "type": "integer",
                "required": False,
                "default": 5,
                "description": "返回条数，默认 5。答案不理想时可加大到 8 再看。",
            },
        ],
    },
    {
        "name": "get_employee",
        "kind": "read",
        "title": "查询员工档案",
        "description": (
            "按工号、姓名（支持模糊）、部门或邮箱查询员工档案，返回工号、姓名、部门、职级、岗位、入职日期、"
            "邮箱与直属上级。\n"
            "适用场景：任何需要「先把人找准」的操作之前调用，例如请假、查余额、查申请单、发通知。"
            "用户只说了姓名（如「张三」）时，先用本工具确认唯一工号，再做后续调用。\n"
            "不适用：查假期余额（用 get_leave_balance）、查申请单（用 list_requests）。\n"
            "注意：同名员工返回结果可能不唯一；查不到时不要臆造工号，应如实告知并请用户提供工号。"
        ),
        "params": [
            {
                "name": "keyword",
                "type": "string",
                "required": True,
                "description": "工号（E1001）、姓名（张三）或部门（技术部）/邮箱片段。",
            }
        ],
    },
    {
        "name": "get_leave_balance",
        "kind": "read",
        "title": "查询假期余额",
        "description": (
            "查询某位员工的年假、病假、调休余额，返回额度、已用与剩余天数（单位：天，支持半天）。\n"
            "适用场景：员工问「我还有几天年假」；或在提交请假申请之前做余额校验，避免超请。\n"
            "参数必须是工号（如 E1001）或姓名；不确定工号时先用 get_employee 查询。\n"
            "不适用：查询请假制度规则（用 search_policy）；查询历史请假单（用 list_requests）。"
        ),
        "params": [
            {
                "name": "employee_id",
                "type": "string",
                "required": True,
                "description": "员工工号（推荐，如 E1001），也兼容姓名（如 张三）。",
            }
        ],
    },
    {
        "name": "query_expense_limit",
        "kind": "read",
        "title": "查询差旅报销标准",
        "description": (
            "查询不同城市分档下各类费用的上限标准：住宿（元/晚）、餐补（元/天）、市内交通（元/天）、"
            "业务招待（元/人）。\n"
            "适用场景：用户问「杭州住宿标准多少」「北京出差一天餐补多少」「超标了吗」等需要具体数字的问题；"
            "或在 audit_document 判超标时作为依据。\n"
            "参数 city_tier 既接受档位 A/B/C，也直接接受城市名（杭州、上海、成都…），工具会自动映射城市分档。\n"
            "不适用：查询制度里关于报销流程、时限、发票要求的文字规定，那类问题用 search_policy。"
        ),
        "params": [
            {
                "name": "city_tier",
                "type": "string",
                "required": True,
                "description": "城市名（杭州）或档位（A/B/C）。A=一线（北上广深），B=二线（杭州/南京/成都等），C=其他。",
            },
            {
                "name": "category",
                "type": "string",
                "required": True,
                "description": "费用类别：住宿 / 餐补 / 市内交通 / 业务招待。只填类别名，不要带金额。",
            },
        ],
    },
    {
        "name": "list_requests",
        "kind": "read",
        "title": "查询申请单",
        "description": (
            "列出某位员工已提交的申请单（请假、报销等），返回单号、类型、明细、状态（pending 待审批 / approved 已通过 / "
            "rejected 已驳回 / cancelled 已撤销）与提交时间。\n"
            "适用场景：用户问「我的申请到哪一步了」「这个月请了几次假」；撤销申请前先用本工具拿到 request_id。\n"
            "status 参数默认 all；只想看处理中的申请用 pending。\n"
            "不适用：查询假期余额（用 get_leave_balance）；提交新申请（用 submit_request）。"
        ),
        "params": [
            {
                "name": "employee_id",
                "type": "string",
                "required": True,
                "description": "员工工号（如 E1001），也兼容姓名。不确定时先用 get_employee。",
            },
            {
                "name": "status",
                "type": "string",
                "required": False,
                "default": "all",
                "description": "筛选状态：all（默认）、pending、approved、rejected。",
            },
        ],
    },
    {
        "name": "audit_document",
        "kind": "read",
        "title": "审核单据 / 文本合规风险",
        "description": (
            "对一段报销、考勤或 IT 操作描述做合规审核，与合规审核平台共用同一套 19 条规则引擎："
            "抽取要素后逐条比对制度，输出风险分（0-100）、风险等级、处理决定与命中规则清单。\n"
            "适用场景：用户贴一段报销说明问「这单有问题吗」「能报吗」「帮我看看超标没」；或在提交申请前做提交前自检。\n"
            "scene 取值：expense（费用报销，默认，查住宿与餐补标准、30 天报销时限、发票、事由、审批权限、"
            "不予报销情形，共 9 条规则）、attendance（考勤，查迟到、忘打卡、请假与加班合规，共 6 条规则）、"
            "it_spec（IT 与信息安全，查密码有效期、软件安装、外接存储与生产操作，共 4 条规则）。"
            "旧写法 leave 等同 attendance，general 等同 it_spec。\n"
            "文本可以是标准单据格式，也可以是一句话描述，工具会自动抽取金额、城市、日期、发票等要素。\n"
            "本工具只审核文本、不读库不写库，属于只读诊断；审核通过也不代表已提交，需要提交时另调 submit_request。"
        ),
        "params": [
            {
                "name": "text",
                "type": "string",
                "required": True,
                "description": "待审核的单据原文或用户描述，尽量包含金额、城市、日期、事由、发票信息等要素。",
            },
            {
                "name": "scene",
                "type": "string",
                "required": False,
                "default": "expense",
                "description": "审核场景：expense（报销）/ leave（请假）/ general（通用）。默认 expense。",
            },
        ],
    },
    {
        "name": "submit_request",
        "kind": "write",
        "title": "提交申请（写操作，需人工确认）",
        "description": (
            "提交一条新的申请单并写入数据库，返回单号与初始状态 pending。这是写操作，执行前系统会弹出人工确认，"
            "用户同意后才会真正落库；因此调用本工具时不要反复重试，等待确认结果即可。\n"
            "适用场景：用户明确表达「帮我请假/提交申请/报销这笔」等意图，且已确认员工身份与关键要素"
            "（请假需日期与天数；报销需金额与类别）。\n"
            "调用前建议：先用 get_employee 定位员工，请假前用 get_leave_balance 确认余额，报销前可用 audit_document 自检。\n"
            "不适用：仅咨询制度或查询余额时绝对不要调用本工具；撤销已有申请请用 cancel_request。"
        ),
        "params": [
            {
                "name": "employee_id",
                "type": "string",
                "required": True,
                "description": "员工工号（推荐，如 E1001），也兼容姓名。",
            },
            {
                "name": "request_type",
                "type": "string",
                "required": True,
                "description": "申请类型：leave（请假）/ expense（费用报销）/ travel（出差）/ purchase（采购）/ other。",
            },
            {
                "name": "payload",
                "type": "object",
                "required": True,
                "description": (
                    "申请明细对象。请假：{leave_type: annual|sick|comp|personal, start: YYYY-MM-DD, "
                    "end: YYYY-MM-DD, days: 数字, reason: 事由}；报销：{amount: 数字, category: 差旅费|住宿|餐补…, "
                    "city: 城市, note: 说明}。"
                ),
            },
        ],
    },
    {
        "name": "cancel_request",
        "kind": "write",
        "title": "撤销申请（写操作，需人工确认）",
        "description": (
            "按申请单号撤销一条已提交的申请，把状态改为 cancelled。这是写操作，执行前会要求人工确认。\n"
            "适用场景：用户说「把刚才那条申请撤了」「取消我的请假单」，且已经从上下文或 list_requests 拿到准确单号。\n"
            "约束：已驳回（rejected）的单据无需撤销，会返回错误；单号不确定时先用 list_requests 查询，不要猜单号。\n"
            "不适用：修改申请内容（当前不支持，需撤销后重提）。"
        ),
        "params": [
            {
                "name": "request_id",
                "type": "string",
                "required": True,
                "description": "申请单号，形如 REQ-20261226-0001。必须来自 list_requests 或此前 submit_request 的返回。",
            }
        ],
    },
]

TOOL_BY_NAME: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in TOOL_SPECS}


def openai_tool_schemas() -> list[dict[str, Any]]:
    """转成 OpenAI / DeepSeek function calling 的 tools 定义。"""
    properties: dict[str, Any] = {}
    tools = []
    for spec in TOOL_SPECS:
        props: dict[str, Any] = {}
        required: list[str] = []
        for param in spec["params"]:
            schema: dict[str, Any] = {"type": param["type"], "description": param["description"]}
            if param["type"] == "object":
                schema["additionalProperties"] = True
            props[param["name"]] = schema
            if param.get("required"):
                required.append(param["name"])
        properties[spec["name"]] = props
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": {"type": "object", "properties": props, "required": required},
                },
            }
        )
    return tools


# --------------------------------------------------------------------------- #
# 工具 1-2：检索
# --------------------------------------------------------------------------- #
def search_policy(query: str, top_k: int = 3) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        raise ToolError("invalid_argument", "query 不能为空", "请传入要检索的制度关键词，例如「年假」")
    top_k = _clamp_int(top_k, 1, 10, 3)
    hits = store.search_chunks(query, top_k)
    if not hits:
        raise ToolError(
            "no_match",
            f"制度库中没有检索到与「{query}」相关的条款",
            "换个更短的关键词重试（例如把「出差住宿能报多少钱」改成「住宿」），或改用 search_faq",
        )
    top = hits[0]
    summary = (
        f"检索「{query}」命中 {len(hits)} 条条款，最相关的是《{top['source'].split('（')[0]}》"
        f"{top['clause']} {top['title']}：{top['snippet'][:80]}"
    )
    return {"summary": summary, "data": {"query": query, "count": len(hits), "results": hits}}


def search_faq(query: str, top_k: int = 5) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        raise ToolError("invalid_argument", "query 不能为空", "请传入要检索的问题关键词")
    top_k = _clamp_int(top_k, 1, 10, 5)
    hits = store.search_faq(query, top_k)
    if not hits:
        raise ToolError(
            "no_match",
            f"FAQ 中没有与「{query}」相近的问题",
            "改用 search_policy 检索制度原文",
        )
    top = hits[0]
    summary = f"FAQ 命中 {len(hits)} 条，最相近的问题是「{top['question']}」：{top['answer'][:70]}"
    return {"summary": summary, "data": {"query": query, "count": len(hits), "results": hits}}


# --------------------------------------------------------------------------- #
# 工具 3-6：业务查询
# --------------------------------------------------------------------------- #
def get_employee(keyword: str) -> dict[str, Any]:
    keyword = (keyword or "").strip()
    if not keyword:
        raise ToolError("invalid_argument", "keyword 不能为空", "请提供工号或姓名，例如 E1001 / 张三")
    emp = store.find_employee(keyword)
    if emp is None:
        raise ToolError(
            "not_found",
            f"没有找到匹配「{keyword}」的员工",
            "请确认姓名或工号是否正确；也可以只给姓（如「张」）再试，或向用户索要工号",
        )
    summary = (
        f"{emp['name']}是{emp['department']}员工，工号 {emp['employee_id']}，"
        f"{emp['level']} {emp['title']}，{emp['hire_date']} 入职，直属上级 {emp['manager']}"
    )
    return {"summary": summary, "data": emp}


def get_leave_balance(employee_id: str) -> dict[str, Any]:
    employee_id = (employee_id or "").strip()
    if not employee_id:
        raise ToolError("invalid_argument", "employee_id 不能为空", "请传入工号，例如 E1001")
    emp = store.find_employee(employee_id)
    if emp is None:
        raise ToolError(
            "not_found",
            f"没有找到工号为「{employee_id}」的员工",
            "先用 get_employee 按姓名查到准确工号，再调用本工具",
        )
    bal = store.get_balance(emp["employee_id"])
    if bal is None:
        raise ToolError("no_balance", f"{emp['name']}（{emp['employee_id']}）没有假期账户记录", "联系 HR 补录假期账户")
    data = {
        "employee_id": emp["employee_id"],
        "name": emp["name"],
        "department": emp["department"],
        "annual_total": bal["annual_total"],
        "annual_used": bal["annual_used"],
        "annual_remaining": bal["annual_remaining"],
        "sick_remaining": bal["sick_remaining"],
        "comp_remaining": bal["comp_remaining"],
    }
    summary = (
        f"{emp['name']}（{emp['employee_id']}）年假剩余 {bal['annual_remaining']:g} 天"
        f"（额度 {bal['annual_total']:g}，已用 {bal['annual_used']:g}），"
        f"病假剩余 {bal['sick_remaining']:g} 天，调休 {bal['comp_remaining']:g} 天"
    )
    return {"summary": summary, "data": data}


def query_expense_limit(city_tier: str, category: str) -> dict[str, Any]:
    city_tier = (city_tier or "").strip()
    category = (category or "").strip()
    if not city_tier or not category:
        raise ToolError(
            "invalid_argument",
            "city_tier 与 category 都不能为空",
            "例如 city_tier=杭州、category=住宿",
        )
    row = store.get_expense_limits(city_tier, category)
    if row is None:
        raise ToolError(
            "not_found",
            f"没有查到「{city_tier} / {category}」的报销标准",
            "category 只支持：住宿、餐补、市内交通、业务招待",
        )
    tier = row["city_tier"]
    city = _city_in(city_tier)
    place = f"{city}属于 {row['tier_name']}" if city else f"档位 {row['tier_name']}"
    others = "、".join(f"{i['category']} {i['limit_amount']:g} {i['unit']}" for i in row.get("all_categories", []))
    summary = (
        f"{place}，{row['category']}标准上限 {row['limit_amount']:g} {row['unit']}"
        + (f"；同档其他标准：{others}" if others else "")
    )
    data = {
        "city_tier": tier,
        "tier_name": row["tier_name"],
        "city": city,
        "category": row["category"],
        "limit_amount": row["limit_amount"],
        "unit": row["unit"],
        "note": row["note"],
        "same_tier": row.get("all_categories", []),
    }
    return {"summary": summary, "data": data}


def list_requests(employee_id: str, status: str = "all") -> dict[str, Any]:
    employee_id = (employee_id or "").strip()
    status = (status or "all").strip()
    if not employee_id:
        raise ToolError("invalid_argument", "employee_id 不能为空", "请传入工号，例如 E1001")
    emp = store.find_employee(employee_id)
    if emp is None:
        raise ToolError("not_found", f"没有找到员工「{employee_id}」", "先用 get_employee 查到准确工号")
    rows = store.list_requests(emp["employee_id"], status)
    status_cn = {"pending": "待审批", "approved": "已通过", "rejected": "已驳回", "cancelled": "已撤销"}
    if not rows:
        summary = f"{emp['name']}（{emp['employee_id']}）没有{'符合条件的' if status != 'all' else ''}申请记录"
    else:
        head = "；".join(
            f"{r['request_id']} {r['request_type']} {status_cn.get(r['status'], r['status'])}"
            f"（{r['created_at'][:10]}）"
            for r in rows[:3]
        )
        summary = f"{emp['name']}（{emp['employee_id']}）共 {len(rows)} 条申请：{head}"
        if len(rows) > 3:
            summary += f" 等 {len(rows)} 条"
    data = {
        "employee_id": emp["employee_id"],
        "name": emp["name"],
        "status_filter": status,
        "count": len(rows),
        "requests": rows,
    }
    return {"summary": summary, "data": data}


# --------------------------------------------------------------------------- #
# 工具 7：单据审核
#
# 规则只有一份实现：这里直接调度 audit_agent 的规则引擎。parse_document、judge_dimension、
# assess_and_decide 就是审核图的节点函数，本身不依赖 langgraph，也不依赖 Milvus 与模型。
# 导入失败时静默降级到下面的 _audit_lightweight，保证本子系统在轻依赖环境里仍能跑。
# --------------------------------------------------------------------------- #
_AMOUNT_RE = re.compile(r"(?:[¥￥]\s*)?(\d+(?:\.\d{1,2})?)\s*(?:元|块|rmb)", re.IGNORECASE)
_PER_NIGHT_RE = re.compile(r"(\d+(?:\.\d{1,2})?)\s*元?\s*(?:/|每|一)\s*(?:晚|夜|间夜)")
_DATE_CN_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_DATE_ISO_RE = re.compile(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})")
_FORBIDDEN_WORDS = ["个人消费", "娱乐", "健身", "旅游", "购物", "罚款", "赔偿", "KTV", "按摩"]


def _amounts(text: str) -> list[float]:
    vals = [float(m) for m in _AMOUNT_RE.findall(text)]
    return vals


def _dates(text: str) -> list[date]:
    out: list[date] = []
    for y, m, d in _DATE_ISO_RE.findall(text):
        try:
            out.append(date(int(y), int(m), int(d)))
        except ValueError:
            pass
    if not out:
        for m, d in _DATE_CN_RE.findall(text):
            try:
                out.append(date(datetime.now().year, int(m), int(d)))
            except ValueError:
                pass
    return out


def _city_in(text: str) -> str:
    for city in store.CITY_TIER:
        if city in (text or ""):
            return city
    return ""


# 场景别名：对外保留 leave / general 的老写法，内部统一成 audit_agent 的场景键
_SCENE_ALIAS = {
    "expense": "expense",
    "leave": "attendance",
    "attendance": "attendance",
    "general": "it_spec",
    "it": "it_spec",
    "it_spec": "it_spec",
}
_LEGACY_SCENE = {"expense": "expense", "attendance": "leave", "it_spec": "general"}

_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

_FALLBACK_LABELS = {
    "severity": {"high": "高", "medium": "中", "low": "低"},
    "decision": {"reject": "建议驳回", "manual_review": "转人工复核", "pass": "自动通过"},
}


def _to_standard_document(text: str, scene_key: str) -> str:
    """自由文本 → audit_agent 期望的「字段: 值」结构。

    只做要素抽取，不做任何判定；已经带字段名的单据原样透传。
    """
    if len(re.findall(r"^[^\n:：]{1,8}[:：].+$", text, re.MULTILINE)) >= 2:
        return text

    lines: list[str] = []
    dates = _dates(text)
    city = _city_in(text)

    if scene_key == "expense":
        rate_match = re.search(r"(\d+(?:\.\d+)?)\s*元\s*(?:/|每|一)?\s*[晚夜]", text)
        nights_match = re.search(r"(\d+)\s*[晚夜]", text)
        nights_cn = re.search(r"([一二两三四五六七八九十])\s*[晚夜]", text)
        nights = (
            int(nights_match.group(1)) if nights_match
            else _CN_DIGITS.get(nights_cn.group(1)) if nights_cn
            else None
        )
        rate = float(rate_match.group(1)) if rate_match else None
        amounts = _amounts(text)
        amount = max(amounts) if amounts else None
        if amount is None and rate and nights:
            amount = rate * nights
        if amount is not None:
            lines.append(f"金额: {amount:g}")
        if rate is not None:
            lines.append(f"住宿单价: {rate:g}")
            lines.append("费用类型: 差旅费")
        elif "住宿" in text or "差旅" in text or "出差" in text:
            lines.append("费用类型: 差旅费")
        elif "招待" in text:
            lines.append("费用类型: 业务招待费")
        if nights:
            lines.append(f"住宿晚数: {nights}")
        if city:
            lines.append(f"出差城市: {city}")
        if dates:
            if "提交" in text and len(dates) == 1:
                lines.append(f"提交日期: {dates[0].isoformat()}")
            else:
                lines.append(f"费用发生日期: {min(dates).isoformat()}")
                if len(dates) >= 2:
                    lines.append(f"提交日期: {max(dates).isoformat()}")
        if "无发票" in text or "未提供发票" in text:
            lines.append("发票类型: 无发票")
        elif "发票" in text:
            lines.append("发票类型: 已提供发票")
        subject = re.search(r"(客户拜访|客户|会议|培训|出差|项目|采购|招待)", text)
        if subject:
            lines.append(f"费用明细: {subject.group(1)}相关费用")
    else:
        number_rules = (
            ("迟到", "迟到累计分钟"), ("忘打卡", "忘打卡次数"),
            ("请假", "请假天数"), ("加班", "月加班小时"),
            ("密码", "密码已使用天数"),
        )
        for keyword, field in number_rules:
            if keyword not in text:
                continue
            num = re.search(rf"{keyword}[^\d]{{0,6}}(\d+(?:\.\d+)?)", text)
            if num:
                lines.append(f"{field}: {num.group(1)}")
        bad_flag = any(word in text for word in ("未认证", "非授权", "破解", "未审批", "私自", "未报备"))
        if "软件" in text:
            lines.append(f"安装软件: {'未认证软件' if bad_flag else '已认证软件'}")
        if "外接" in text or "U 盘" in text or "U盘" in text:
            lines.append(f"外接存储: {'未认证设备' if bad_flag else '已认证设备'}")
        if "生产" in text:
            lines.append(f"生产环境操作: {'是' if '操作' in text or '变更' in text else '否'}")
            lines.append(f"生产变更审批: {'未审批' if bad_flag or '审批' not in text else '已审批'}")
        if dates:
            lines.append(f"月份: {min(dates).strftime('%Y-%m')}")
        lines.append(f"事由: {text[:80]}")

    return "\n".join(lines) if lines else text


def _audit_via_engine(text: str, scene_key: str) -> dict[str, Any]:
    """调度 audit_agent 的规则引擎，跑完解析 → 逐维度判定 → 裁决三个节点。"""
    os.environ.setdefault("AUDIT_LLM", "0")
    os.environ.setdefault("AUDIT_VECTOR", "0")

    from audit_agent.nodes import assess_and_decide, judge_dimension, parse_document
    from audit_agent.rules import get_scene_spec

    try:
        from audit_agent.rules import DECISION_LABELS, SEVERITY_LABELS
    except ImportError:  # 兼容旧版本命名
        DECISION_LABELS = _FALLBACK_LABELS["decision"]
        SEVERITY_LABELS = _FALLBACK_LABELS["severity"]

    spec = get_scene_spec(scene_key)
    state: dict[str, Any] = {
        "scene": scene_key,
        "scene_label": spec.label,
        "document_text": _to_standard_document(text, scene_key),
        "relevant_clauses": [],
        "violations": [],
        "dimension_results": [],
        "trace": [],
    }
    state.update(parse_document(state))

    violations: list[dict[str, Any]] = []
    dimension_results: list[dict[str, Any]] = []
    for dimension in spec.dimensions:
        state["active_dimension"] = dimension
        outcome = judge_dimension(state)
        violations.extend(outcome.get("violations") or [])
        dimension_results.extend(outcome.get("dimension_results") or [])

    state["violations"] = violations
    state["dimension_results"] = dimension_results
    state.update(assess_and_decide(state))

    score = int(state.get("risk_score") or 0)
    level = state.get("risk_level") or "low"
    decision = state.get("decision") or "manual_review"
    issues = [
        {
            "rule_id": item.get("rule_id"),
            "dimension": item.get("dimension"),
            "rule": item.get("title"),
            "level": SEVERITY_LABELS.get(item.get("severity"), item.get("severity")),
            "detail": item.get("detail"),
            "basis": item.get("basis"),
            "suggest": item.get("suggest"),
        }
        for item in violations
    ]
    top = issues[0]["rule"] if issues else "未发现明显问题"
    summary = (
        f"审核完成：命中 {len(issues)} 项违规，风险分 {score}/100（{SEVERITY_LABELS.get(level, level)}风险），"
        f"决定为{DECISION_LABELS.get(decision, decision)}。主要问题：{top}"
    )
    data = {
        "scene": scene_key,
        "scene_label": spec.label,
        "engine": "audit_agent",
        "risk_score": score,
        "risk_level": SEVERITY_LABELS.get(level, level),
        "decision": decision,
        "decision_label": DECISION_LABELS.get(decision, decision),
        "conclusion": state.get("review_request", {}).get("summary", ""),
        "issues": issues,
        "dimension_results": dimension_results,
        "extracted": state.get("document_fields", {}),
        "parse_confidence": state.get("parse_confidence"),
        "missing_fields": state.get("missing_fields", []),
        "rules_total": len(spec.rules),
        "rules_hit": len(issues),
    }
    return {"summary": summary, "data": data}


def audit_document(text: str, scene: str = "expense") -> dict[str, Any]:
    text = (text or "").strip()
    raw_scene = (scene or "expense").strip().lower()
    if not text:
        raise ToolError("invalid_argument", "text 不能为空", "请把报销单/请假说明的内容贴进来，例如「住宿 620 元一晚，杭州」")
    scene_key = _SCENE_ALIAS.get(raw_scene)
    if not scene_key:
        raise ToolError(
            "invalid_argument",
            f"不支持的 scene：{raw_scene}",
            "scene 只支持 expense / attendance / it_spec，旧写法 leave 与 general 也可以",
        )

    try:
        return _audit_via_engine(text, scene_key)
    except Exception as exc:  # 引擎不可用时降级，接口不报错
        result = _audit_lightweight(text, _LEGACY_SCENE[scene_key])
        result["data"]["engine"] = "lightweight"
        result["data"]["engine_note"] = f"audit_agent 规则引擎不可用，已降级为轻量规则：{exc}"
        result["summary"] = "（降级模式）" + result["summary"]
        return result


def _audit_lightweight(text: str, scene: str = "expense") -> dict[str, Any]:
    text = (text or "").strip()
    scene = (scene or "expense").strip().lower()
    if not text:
        raise ToolError("invalid_argument", "text 不能为空", "请把报销单/请假说明的内容贴进来，例如「住宿 620 元一晚，杭州」")
    if scene not in {"expense", "leave", "general"}:
        raise ToolError("invalid_argument", f"不支持的 scene：{scene}", "scene 只支持 expense / leave / general")

    issues: list[dict[str, Any]] = []
    passed: list[str] = []

    def hit(rule: str, level: str, detail: str, penalty: int) -> None:
        issues.append({"rule": rule, "level": level, "detail": detail, "penalty": penalty})

    amounts = _amounts(text)
    dates = _dates(text)
    city = _city_in(text)
    max_amount = max(amounts) if amounts else 0.0

    # --- 通用规则 ---
    bad = [w for w in _FORBIDDEN_WORDS if w in text]
    if bad:
        hit("不予报销情形", "高", f"命中不予报销关键词：{'、'.join(bad)}（制度 2.4 条）", 45)
    else:
        passed.append("未命中不予报销情形关键词")

    if scene == "expense":
        if "发票" not in text:
            hit("票据完整性", "中", "未提及发票信息；制度 2.2 要求发票抬头为公司全称并提供原件/PDF", 20)
        else:
            passed.append("已提及发票信息")

        if not re.search(r"事由|原因|客户|会议|培训|出差|项目|拜访", text):
            hit("费用事由", "低", "未说明费用事由，报销单须注明业务用途", 8)
        else:
            passed.append("已说明费用事由")

        per_night = None
        m = _PER_NIGHT_RE.search(text)
        if m:
            per_night = float(m.group(1))
        elif "住宿" in text and amounts:
            per_night = max(amounts)

        if per_night:
            if city:
                limit_row = store.get_expense_limits(city, "住宿")
                if limit_row:
                    limit = float(limit_row["limit_amount"])
                    if per_night > limit:
                        hit(
                            "住宿标准",
                            "高",
                            f"住宿 {per_night:g} 元/晚，超出{city}（{limit_row['city_tier']} 档）"
                            f"{limit:g} 元/晚的标准 {per_night - limit:g} 元（制度 4.3 条，超标部分个人承担，需提前申请）",
                            35,
                        )
                    else:
                        passed.append(f"住宿 {per_night:g} 元/晚未超 {city} 标准 {limit:g} 元/晚")
            else:
                hit("住宿标准", "低", "提到了住宿金额但未写城市，无法核对城市分档标准", 10)
        elif "住宿" in text or "酒店" in text:
            hit("住宿标准", "低", "提到住宿但未给出金额，无法核对标准", 6)

        if re.search(r"餐|伙食", text) and amounts:
            meal_limit = store.get_expense_limits(city or "A", "餐补")
            limit = float(meal_limit["limit_amount"]) if meal_limit else 100.0
            if max_amount > limit and "住宿" not in text:
                hit("餐补标准", "中", f"餐补 {max_amount:g} 元/天，超过 {limit:g} 元/天标准（制度 4.4 条）", 20)
            elif "餐" in text:
                passed.append(f"餐补未超 {limit:g} 元/天标准")

        if len(dates) >= 2:
            gap = abs((max(dates) - min(dates)).days)
            if gap > 30:
                hit("报销时限", "高", f"费用发生到提交间隔 {gap} 天，超过 30 个自然日时限（制度 2.1 条）", 30)
            else:
                passed.append(f"费用发生到提交间隔 {gap} 天，未超 30 天时限")
        elif len(dates) == 1:
            passed.append("已提供日期，但缺少提交日期，无法校验 30 天报销时限")

        if max_amount >= 20000:
            hit("审批权限", "中", f"金额 {max_amount:,.0f} 元 ≥ 2 万元，需财务总监审批（制度 3.1 条）", 15)
        elif max_amount >= 5000:
            hit("审批权限", "低", f"金额 {max_amount:,.0f} 元 ≥ 5 千元，需部门负责人审批（制度 3.1 条）", 8)
        elif max_amount > 0:
            passed.append(f"金额 {max_amount:g} 元属于直属上级审批权限（5 千元以下）")

        if not amounts:
            hit("要素完整性", "中", "未识别到金额，报销单必须包含明确金额", 15)

    elif scene == "leave":
        if not dates:
            hit("请假日期", "中", "未给出请假起止日期", 20)
        else:
            passed.append(f"已提供请假日期（{dates[0].isoformat()}）")
        m = re.search(r"(\d+(?:\.5)?)\s*天", text)
        days = float(m.group(1)) if m else 1.0
        if "病假" in text and "证明" not in text:
            hit("病假证明", "中", "病假需提供二级及以上医院诊断证明（员工手册 3.4 条）", 25)
        if days > 3 and "审批" not in text:
            hit("审批层级", "低", f"请假 {days:g} 天超过 3 天，需 HR 备案并提高审批层级", 10)
        if "年假" in text:
            passed.append("年假为带薪假，按自然年计算，最小单位半天")

    score = min(100, sum(i["penalty"] for i in issues))
    if score >= 60:
        level, conclusion = "高", f"高风险（{score}/100），建议退回补充材料后再提交"
    elif score >= 30:
        level, conclusion = "中", f"中等风险（{score}/100），建议人工复核后提交"
    else:
        level, conclusion = "低", f"低风险（{score}/100），可正常提交"

    top_issue = issues[0]["detail"] if issues else "未发现明显问题"
    summary = f"审核完成：风险分 {score}/100（{level}风险）。主要问题：{top_issue}"
    data = {
        "scene": scene,
        "risk_score": score,
        "risk_level": level,
        "conclusion": conclusion,
        "issues": issues,
        "passed": passed,
        "extracted": {
            "amounts": amounts,
            "max_amount": max_amount,
            "city": city,
            "dates": [d.isoformat() for d in dates],
        },
        "rules_total": 8,
        "rules_hit": len(issues),
    }
    return {"summary": summary, "data": data}


# --------------------------------------------------------------------------- #
# 工具 8-9：写操作（真正执行前由 planner 挂起等人工确认）
# --------------------------------------------------------------------------- #
_VALID_REQUEST_TYPES = {"leave", "expense", "travel", "purchase", "other"}
_LEAVE_TYPE_CN = {"annual": "年假", "sick": "病假", "comp": "调休", "personal": "事假", "marriage": "婚假"}


def _coerce_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            val = json.loads(payload)
            if isinstance(val, dict):
                return val
        except json.JSONDecodeError:
            raise ToolError("invalid_argument", "payload 不是合法的 JSON 对象", '例：{"amount": 620, "category": "住宿", "city": "杭州"}')
    raise ToolError("invalid_argument", "payload 必须是对象", "请按工具 schema 提供 payload 对象")


def submit_request(employee_id: str, request_type: str, payload: Any) -> dict[str, Any]:
    employee_id = (employee_id or "").strip()
    request_type = (request_type or "").strip().lower()
    if not employee_id:
        raise ToolError("invalid_argument", "employee_id 不能为空", "先用 get_employee 查到工号")
    if request_type not in _VALID_REQUEST_TYPES:
        raise ToolError(
            "invalid_argument",
            f"不支持的 request_type：{request_type}",
            "request_type 只支持 leave / expense / travel / purchase / other",
        )
    emp = store.find_employee(employee_id)
    if emp is None:
        raise ToolError("not_found", f"没有找到员工「{employee_id}」", "先用 get_employee 确认工号")
    data = _coerce_payload(payload)

    if request_type == "leave":
        leave_type = str(data.get("leave_type") or "annual").lower()
        data["leave_type"] = leave_type
        days = _to_float(data.get("days"), default=None)
        if days is None:
            days = _days_between(data.get("start"), data.get("end"))
        if days is None:
            raise ToolError("missing_argument", "请假缺少天数或起止日期", "请提供 days，或 start/end（YYYY-MM-DD）")
        data["days"] = days
        if leave_type == "annual":
            bal = store.get_balance(emp["employee_id"])
            if bal and days > bal["annual_remaining"]:
                raise ToolError(
                    "insufficient_balance",
                    f"{emp['name']} 年假只剩 {bal['annual_remaining']:g} 天，不够请 {days:g} 天",
                    "可以减少天数、改用调休/事假，或提示用户年假额度不足",
                )
    elif request_type == "expense":
        amount = _to_float(data.get("amount"), default=None)
        if amount is None:
            raise ToolError("missing_argument", "报销缺少 amount 金额", "请提供报销金额数字，例如 620")
        data["amount"] = amount

    created = store.create_request(emp["employee_id"], request_type, data)
    detail = _describe_payload(request_type, data)
    summary = f"已提交{detail}，单号 {created['request_id']}，状态：待审批（pending，已通过人工确认）"
    return {
        "summary": summary,
        "data": {
            "request_id": created["request_id"],
            "employee_id": emp["employee_id"],
            "name": emp["name"],
            "request_type": request_type,
            "payload": data,
            "status": "pending",
            "created_at": created["created_at"],
        },
    }


def cancel_request(request_id: str) -> dict[str, Any]:
    request_id = (request_id or "").strip()
    if not request_id:
        raise ToolError("invalid_argument", "request_id 不能为空", "先用 list_requests 查询要撤销的单号")
    try:
        item = store.cancel_request(request_id)
    except ValueError as exc:
        raise ToolError("invalid_state", str(exc), "用 list_requests 确认单号与当前状态后再试")
    emp = store.find_employee(item["employee_id"])
    name = emp["name"] if emp else item["employee_id"]
    summary = f"已撤销申请单 {item['request_id']}（{name}，{_describe_payload(item['request_type'], item['payload'])}），当前状态：已撤销"
    return {"summary": summary, "data": item}


def _describe_payload(request_type: str, payload: dict[str, Any]) -> str:
    if request_type == "leave":
        leave_cn = _LEAVE_TYPE_CN.get(str(payload.get("leave_type", "annual")).lower(), "请假")
        start, end = payload.get("start", ""), payload.get("end", "")
        days = payload.get("days", "")
        span = f"{start} 至 {end}" if start and end else (start or "未填日期")
        return f"{leave_cn}申请（{span}，共 {days:g} 天）" if isinstance(days, (int, float)) else f"{leave_cn}申请（{span}）"
    if request_type == "expense":
        amount = payload.get("amount", 0)
        cat = payload.get("category", "费用")
        city = payload.get("city", "")
        return f"报销申请（{cat}{'·' + city if city else ''}，金额 {amount:,.2f} 元）" if isinstance(amount, (int, float)) else f"报销申请（{cat}）"
    if request_type == "travel":
        return f"出差申请（{payload.get('destination', payload.get('city', '目的地未填'))}）"
    return f"{request_type} 申请"


def preview_write(name: str, args: dict[str, Any]) -> str:
    """给前端/用户看的写操作预览文案（人工确认时展示）。"""
    args = args or {}
    if name == "submit_request":
        emp = store.find_employee(str(args.get("employee_id", "")))
        who = f"{emp['name']}（{emp['employee_id']}）" if emp else str(args.get("employee_id", "未知员工"))
        try:
            payload = _coerce_payload(args.get("payload", {}))
        except ToolError:
            payload = {}
        rtype = str(args.get("request_type", "")).lower()
        text = f"将提交：{who} {_describe_payload(rtype, payload)}"
        if rtype == "leave" and payload.get("leave_type", "annual") == "annual" and emp:
            bal = store.get_balance(emp["employee_id"])
            days = _to_float(payload.get("days"), default=None)
            if bal and days is not None:
                text += f"；年假余额 {bal['annual_remaining']:g} → {bal['annual_remaining'] - days:g} 天"
        return text
    if name == "cancel_request":
        rid = str(args.get("request_id", ""))
        item = store.get_request(rid) if rid else None
        if item:
            emp = store.find_employee(item["employee_id"])
            who = emp["name"] if emp else item["employee_id"]
            return (
                f"将撤销：申请单 {item['request_id']}（{who}，"
                f"{_describe_payload(item['request_type'], item['payload'])}，当前状态 {item['status']}）"
            )
        return f"将撤销：申请单 {rid or '（未填单号）'}"
    return f"将执行写操作：{name}"


# --------------------------------------------------------------------------- #
# 统一调度入口
# --------------------------------------------------------------------------- #
TOOL_FUNCS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_policy": search_policy,
    "search_faq": search_faq,
    "get_employee": get_employee,
    "get_leave_balance": get_leave_balance,
    "query_expense_limit": query_expense_limit,
    "list_requests": list_requests,
    "audit_document": audit_document,
    "submit_request": submit_request,
    "cancel_request": cancel_request,
}


def call_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """执行工具并统一错误结构，planner 与 MCP server 共用。"""
    args = dict(args or {})
    spec = TOOL_BY_NAME.get(name)
    if spec is None:
        return {
            "ok": False,
            "summary": f"不存在名为 {name} 的工具",
            "data": {"ok": False, "error": "unknown_tool", "message": f"工具 {name} 不存在", "hint": "可用工具：" + "、".join(TOOL_BY_NAME)},
        }
    missing = [p["name"] for p in spec["params"] if p.get("required") and args.get(p["name"]) in (None, "")]
    if missing:
        return {
            "ok": False,
            "summary": f"调用 {name} 缺少必填参数：{'、'.join(missing)}",
            "data": {"ok": False, "error": "missing_argument", "message": f"缺少必填参数 {'、'.join(missing)}", "hint": "请向用户追问后重试"},
        }
    try:
        result = TOOL_FUNCS[name](**{k: v for k, v in args.items() if k in {p["name"] for p in spec["params"]}})
        return {"ok": True, "summary": result["summary"], "data": result["data"]}
    except ToolError as exc:
        return {"ok": False, "summary": exc.message, "data": exc.as_data()}
    except Exception as exc:  # 兜底：任何未预期异常都转成结构化错误，绝不让 SSE 断掉
        return {
            "ok": False,
            "summary": f"工具 {name} 执行失败：{exc}",
            "data": {"ok": False, "error": "tool_exception", "message": str(exc), "hint": "可以换一个工具或如实告知用户"},
        }


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def _to_float(value: Any, default: float | None = 0.0) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(str(value).replace("元", "").strip())
    except (TypeError, ValueError):
        return default


def _parse_date(value: Any) -> date | None:
    if not value:
        return None
    raw = str(value).strip()
    m = re.match(r"^(20\d{2})-(\d{1,2})-(\d{1,2})$", raw)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def _days_between(start: Any, end: Any) -> float | None:
    s, e = _parse_date(start), _parse_date(end)
    if not s or not e or e < s:
        return None
    return float((e - s).days + 1)
