"""
规则集：把制度条款拆成可执行的判定函数，并按场景组装。

为什么用规则而不是全交给 LLM：
1. 金额上限、时限、审批层级这类判定是"硬约束"，规则引擎 100% 可复现、可解释、可审计；
2. LLM 负责单据字段抽取、条款语义匹配和整改建议生成，规则负责最终定性与兜底；
3. 每条规则都带 rule_id 和制度条款出处，报告里能直接给出"哪条规则、依据哪一条制度"。
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable

# ============================ 基础数据结构 ============================


@dataclass(frozen=True)
class Rule:
    rule_id: str
    dimension: str
    title: str
    severity: str  # high / medium / low
    basis: str  # 制度条款出处，写进报告
    checker: Callable[[dict], list[dict]]


@dataclass(frozen=True)
class SceneSpec:
    scene: str
    label: str
    doc_dir: str  # rag_qa/data/company_docs 下的子目录
    doc_file: str
    dimensions: tuple[str, ...]  # 该场景需要并行判定的维度（决定并行度）
    rules: tuple[Rule, ...]


DIMENSION_LABELS = {
    "amount": "金额标准",
    "timeliness": "时限合规",
    "invoice": "票据合规",
    "approval": "审批权限",
    "attendance": "考勤合规",
    "security": "信息安全",
}

DIMENSION_KEYWORDS = {
    "amount": "住宿 标准 上限 招待 补贴 超标 单价",
    "timeliness": "时限 三十个自然日 工作日 逾期 提交 跨年度",
    "invoice": "发票 抬头 税号 票据 电子发票 发票遗失",
    "approval": "审批 层级 直属上级 部门负责人 财务总监 申请",
    "attendance": "迟到 早退 旷工 补卡 请假 加班 年休假",
    "security": "密码 账号 数据 权限 终端 开源 变更",
}

SEVERITY_WEIGHT = {"high": 40, "medium": 20, "low": 10}
SEVERITY_LABELS = {"high": "高", "medium": "中", "low": "低"}
DECISION_LABELS = {"pass": "自动通过", "manual_review": "转人工复核", "reject": "建议驳回"}


def _v(title: str, detail: str, suggest: str, evidence: str = "") -> dict:
    return {"title": title, "detail": detail, "suggest": suggest, "evidence": evidence}


def _text(fields: dict, key: str) -> str:
    return str(fields.get(key) or "")


def _num(fields: dict, key: str, default: float | None = None) -> float | None:
    value = fields.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        return default
    cleaned = str(value).replace(",", "").replace("元", "").replace(" ", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return default


def _date(fields: dict, key: str) -> date | None:
    value = fields.get(key)
    if isinstance(value, date):
        return value
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y年%m月%d日", "%Y%m%d"):
        try:
            return datetime.strptime(str(value).strip(), fmt).date()
        except ValueError:
            continue
    return None


def _flag(fields: dict, key: str) -> bool:
    value = fields.get(key)
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("是", "true", "1", "y", "yes", "有", "已", "已审批", "已提交")


def _workdays_between(start: date, end: date) -> int:
    """两个日期之间的工作日数（不含起始日，周六周日不计）。"""
    days = 0
    cursor = start
    while cursor < end:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            days += 1
    return days


# ============================ 费用报销规则 ============================

COMPANY_NAME = "XX科技有限公司"
COMPANY_TAX_NO = "913301XXXXXXXXXX"

TIER1_CITIES = {"北京", "上海", "广州", "深圳"}
TIER2_CITIES = {
    "杭州", "南京", "成都", "武汉", "西安", "苏州", "天津", "重庆", "长沙", "郑州",
    "青岛", "宁波", "厦门", "合肥", "济南", "福州", "大连", "沈阳", "无锡", "昆明",
    "南昌", "贵阳", "南宁", "石家庄", "太原", "长春", "哈尔滨", "兰州", "海口", "珠海",
}
LODGING_LIMIT = {"一线": 500, "二线": 400, "其他": 300}
ENTERTAIN_LIMIT = {"普通": 100, "重要": 200, "高层陪同": 300}


def check_lodging(fields: dict) -> list[dict]:
    """4.3 住宿标准：一线 500 / 二线 400 / 其他 300，超标须提前申请。"""
    category = _text(fields, "category")
    if "差旅" not in category and "住宿" not in category:
        return []
    nights = _num(fields, "nights")
    rate = _num(fields, "nightly_rate")
    if not nights or not rate:
        return []

    city = _text(fields, "city")
    tier = "一线" if city in TIER1_CITIES else ("二线" if city in TIER2_CITIES else "其他")
    limit = LODGING_LIMIT[tier]
    if rate <= limit or _flag(fields, "over_standard_approved"):
        return []

    over = (rate - limit) * nights
    return [_v(
        "住宿费超标",
        f"{city or '出差地'}属{tier}城市，标准上限 {limit:g} 元/晚，实际 {rate:g} 元/晚 × {nights:g} 晚，"
        f"超标 {over:g} 元；未见提前超标审批。",
        "超标部分由个人承担；如属特殊情况，须补充提前审批材料后重新提交。",
        f"住宿 {rate:g} 元/晚 × {nights:g} 晚",
    )]


def check_entertain(fields: dict) -> list[dict]:
    """5.1 招待标准（人均 100/200/300）+ 5.2 单次超 1000 元须提前申请。"""
    if "招待" not in _text(fields, "category"):
        return []

    findings: list[dict] = []
    headcount = _num(fields, "headcount")
    amount = _num(fields, "amount")
    per_person = _num(fields, "per_person_amount")
    if per_person is None and amount and headcount:
        per_person = amount / headcount

    if per_person:
        level = _text(fields, "guest_level") or "普通"
        limit = ENTERTAIN_LIMIT.get(level, 100)
        if per_person > limit and not _flag(fields, "over_standard_approved"):
            findings.append(_v(
                "招待人均超标",
                f"{level}客户招待人均 {per_person:g} 元，标准 {limit:g} 元/人，超出 {per_person - limit:g} 元/人。",
                "超出标准部分须提前提交申请并经分管领导审批，否则由个人承担。",
            ))
    if amount and amount > 1000 and not _flag(fields, "pre_approved"):
        findings.append(_v(
            "未提前提交招待申请",
            f"单次招待 {amount:g} 元已超过 1000 元，但未见提前提交的招待申请单。",
            "补交招待申请单（注明招待对象、人数、事由、预计金额）后再提交报销。",
        ))
    return findings


def check_meal_allowance(fields: dict) -> list[dict]:
    """4.4 伙食补贴 100 元/人/天，公司或客户已安排用餐的不再发放。"""
    category = _text(fields, "category")
    if "伙食" not in category and "餐补" not in category:
        return []
    amount = _num(fields, "amount")
    days = _num(fields, "days")
    people = _num(fields, "headcount", 1) or 1
    if not amount or not days:
        return []
    actual = amount / days / people
    if actual <= 100:
        return []
    return [_v(
        "伙食补贴超标",
        f"按 {days:g} 天 × {people:g} 人折算，人均 {actual:g} 元/天，标准 100 元/天。",
        "超出部分不予报销；如公司或客户已安排用餐，当日餐补应剔除。",
    )]


def check_overtime_taxi(fields: dict) -> list[dict]:
    """8.2 加班交通：21:00 后下班，凭行程单单次上限 80 元。"""
    category = _text(fields, "category")
    if "交通" not in category or not _flag(fields, "overtime_trip"):
        return []
    amount = _num(fields, "amount")
    if not amount or amount <= 80:
        return []
    return [_v(
        "加班交通费超标",
        f"单次打车报销 {amount:g} 元，制度上限 80 元/次。",
        "超出 80 元部分由个人承担；同时须在报销单注明加班日期及事由。",
    )]


def check_timeliness(fields: dict) -> list[dict]:
    """2.1 报销时限 30 个自然日；4.5 差旅结束后 7 个工作日；跨年度最迟次年 1 月 15 日。"""
    occur = _date(fields, "occur_date")
    submit = _date(fields, "submit_date")
    if not occur or not submit or submit <= occur:
        return []

    category = _text(fields, "category")
    findings: list[dict] = []

    if "差旅" in category:
        used = _workdays_between(occur, submit)
        if used > 7:
            findings.append(_v(
                "差旅报销逾期",
                f"费用发生日 {occur}，提交日 {submit}，间隔 {used} 个工作日，超过差旅结束后 7 个工作日的时限。",
                "说明逾期原因并由直属上级确认；无正当理由的，财务部有权拒绝报销。",
            ))
    else:
        used = (submit - occur).days
        if used > 30:
            findings.append(_v(
                "报销申请逾期",
                f"费用发生日 {occur}，提交日 {submit}，间隔 {used} 个自然日，超过 30 个自然日时限。",
                "说明逾期原因并由直属上级确认；无正当理由的，财务部有权拒绝报销。",
            ))

    if occur.year != submit.year and submit > date(submit.year, 1, 15):
        findings.append(_v(
            "跨年度报销逾期",
            f"费用发生于 {occur.year} 年，提交日为 {submit}，晚于次年 1 月 15 日的跨年度报销截止日。",
            "跨年度费用须在次年 1 月 15 日前提交，逾期原则上不予报销。",
        ))
    return findings


def check_invoice(fields: dict) -> list[dict]:
    """2.2 / 2.3 发票抬头、税号、票种与"无票不报"。"""
    findings: list[dict] = []

    if not _flag(fields, "has_invoice"):
        findings.append(_v(
            "缺少合法有效发票",
            "单据未提供发票或票据不合规，属于制度 2.4 明确的不予报销情形。",
            "补充发票原件（电子发票提供 PDF 原件）后重新提交；发票遗失须按 2.3 流程处理。",
        ))
        return findings

    title = _text(fields, "invoice_title")
    if title and title != COMPANY_NAME:
        findings.append(_v(
            "发票抬头错误",
            f"发票抬头为「{title}」，制度要求必须为公司全称「{COMPANY_NAME}」。",
            "联系开票方作废重开；抬头不符的发票不得作为报销凭证。",
        ))

    tax_no = _text(fields, "invoice_tax_no")
    if tax_no and tax_no != COMPANY_TAX_NO:
        findings.append(_v(
            "发票税号不符",
            f"发票税号为「{tax_no}」，与公司税号「{COMPANY_TAX_NO}」不一致。",
            "要求开票方更正税号后重新开具。",
        ))

    invoice_type = _text(fields, "invoice_type")
    if "电子" in invoice_type and not _flag(fields, "pdf_original"):
        findings.append(_v(
            "电子发票缺少 PDF 原件",
            "电子发票须提供原件 PDF 文件，当前仅登记了发票信息，未见 PDF 原件。",
            "上传电子发票 PDF 原件后重新提交。",
        ))
    return findings


def check_approval_level(fields: dict) -> list[dict]:
    """3.1 审批层级：<5000 直属上级；5000-20000 部门负责人；>20000 财务总监。"""
    amount = _num(fields, "amount")
    if not amount:
        return []

    if amount <= 5000:
        required = "直属上级"
    elif amount <= 20000:
        required = "部门负责人"
    else:
        required = "财务总监"

    approved = fields.get("approved_roles") or []
    if required in approved:
        return []
    return [_v(
        "审批层级不足",
        f"报销金额 {amount:g} 元，按制度须由「{required}」审批；当前已审批节点为 {approved or '无'}。",
        f"补充「{required}」审批后再提交；财务部审核票据合规性后方可付款。",
        f"金额 {amount:g} 元",
    )]


def check_pre_application(fields: dict) -> list[dict]:
    """4.1 出差须提前提交出差申请，未申请产生的费用原则上不予报销。"""
    if "差旅" not in _text(fields, "category"):
        return []
    if _flag(fields, "pre_trip_approved"):
        return []
    return [_v(
        "未见提前出差申请",
        "差旅费用未关联已审批的出差申请单，不符合制度 4.1 的提前申请要求。",
        "补交出差异常说明并由直属上级确认，否则该项费用原则上不予报销。",
    )]


def check_blacklist(fields: dict) -> list[dict]:
    """2.4 不予报销情形：个人消费、娱乐健身旅游、罚款赔偿、重复报销。"""
    text = _text(fields, "category") + " " + _text(fields, "description")
    forbidden = [word for word in ("个人消费", "娱乐", "健身", "旅游", "罚款", "赔偿", "重复报销") if word in text]
    if not forbidden:
        return []
    return [_v(
        "命中不予报销情形",
        f"费用描述包含「{'、'.join(forbidden)}」，属于制度 2.4 明确不予报销的支出。",
        "该项费用不予报销，请从报销单中剔除。",
    )]


EXPENSE_RULES = (
    Rule("EXP-AMT-01", "amount", "住宿费超标", "high", "《费用报销管理制度》4.3 住宿标准", check_lodging),
    Rule("EXP-AMT-02", "amount", "业务招待超标", "medium", "《费用报销管理制度》5.1 5.2 招待标准与申请", check_entertain),
    Rule("EXP-AMT-03", "amount", "伙食补贴超标", "medium", "《费用报销管理制度》4.4 伙食补贴", check_meal_allowance),
    Rule("EXP-AMT-04", "amount", "加班交通超标", "medium", "《费用报销管理制度》8.2 加班交通", check_overtime_taxi),
    Rule("EXP-TIME-01", "timeliness", "报销时限逾期", "high", "《费用报销管理制度》2.1 报销时限 / 4.5 差旅报销时限", check_timeliness),
    Rule("EXP-INV-01", "invoice", "发票要素不合规", "high", "《费用报销管理制度》2.2 票据要求 / 2.3 发票遗失", check_invoice),
    Rule("EXP-APP-01", "approval", "审批层级不足", "high", "《费用报销管理制度》3.1 标准流程", check_approval_level),
    Rule("EXP-APP-02", "approval", "未提前出差申请", "medium", "《费用报销管理制度》4.1 出差申请", check_pre_application),
    Rule("EXP-BAN-01", "invoice", "命中不予报销情形", "high", "《费用报销管理制度》2.4 不予报销的情形", check_blacklist),
)

# ============================ 考勤规则 ============================


def check_late(fields: dict) -> list[dict]:
    """3.1 迟到：月累计 ≤30 分钟不罚；30-60 扣 5%；60-120 扣 10%；单次 >2 小时按旷工半天。"""
    single = _num(fields, "late_single_minutes", 0) or 0
    monthly = _num(fields, "late_minutes", 0) or 0

    if single > 120:
        return [_v(
            "单次迟到超两小时",
            f"单次迟到 {single:g} 分钟，超过 120 分钟，应按旷工半天计。",
            "按旷工半天扣发工资，并纳入季度绩效扣分。",
        )]
    if monthly <= 30:
        return []
    if monthly <= 60:
        return [_v("月度迟到累计超标", f"月度累计迟到 {monthly:g} 分钟，处于 30-60 分钟区间，应扣当月绩效分值 5%。", "由人力资源部在月度考勤中执行绩效扣分。")]
    if monthly <= 120:
        return [_v("月度迟到累计超标", f"月度累计迟到 {monthly:g} 分钟，处于 60-120 分钟区间，应扣当月绩效分值 10%。", "由人力资源部在月度考勤中执行绩效扣分。")]
    return [_v("月度迟到严重超标", f"月度累计迟到 {monthly:g} 分钟，超过 120 分钟。", "按制度 3.1 执行绩效扣分，并核查是否存在多次单次超时。")]


def check_forget_punch(fields: dict) -> list[dict]:
    """3.4 每月补卡不超过 3 次，超过部分按迟到处理。"""
    count = _num(fields, "forget_punch_count", 0) or 0
    if count <= 3:
        return []
    return [_v(
        "补卡次数超限",
        f"当月补卡 {count:g} 次，超过每月 3 次上限，超出部分按迟到处理。",
        "超出次数按迟到计入考勤异常，并提示员工规范打卡。",
    )]


def check_leave_approval(fields: dict) -> list[dict]:
    """4.1 请假审批层级：≤1 天直属上级；≤3 天部门负责人；>3 天人力资源部。"""
    days = _num(fields, "leave_days")
    if not days:
        return []
    required = "直属上级" if days <= 1 else ("部门负责人" if days <= 3 else "人力资源部")
    approver = _text(fields, "leave_approver")
    if required in approver:
        return []
    return [_v(
        "请假审批层级不足",
        f"请假 {days:g} 天，按制度须由「{required}」审批，当前审批人为「{approver or '未提供'}」。",
        f"补充「{required}」审批后再提交请假单。",
    )]


def check_overtime_hours(fields: dict) -> list[dict]:
    """6.2 月加班不超过 36 小时，每日一般不超过 3 小时。"""
    monthly = _num(fields, "ot_hours_month")
    daily = _num(fields, "ot_hours_day")
    findings: list[dict] = []
    if monthly and monthly > 36:
        findings.append(_v(
            "月加班时长超限",
            f"当月加班 {monthly:g} 小时，超过 36 小时上限，须经部门负责人及人力资源部特批。",
            "补充特批记录；未特批部分不计入加班费。",
        ))
    if daily and daily > 3:
        findings.append(_v(
            "单日加班超限",
            f"单日加班 {daily:g} 小时，超过每日 3 小时的常规上限。",
            "核查加班申请与审批记录，超出部分须特批。",
        ))
    return findings


ATTENDANCE_RULES = (
    Rule("ATT-TIME-01", "attendance", "迟到达标判定", "low", "《考勤管理制度》3.1 迟到", check_late),
    Rule("ATT-TIME-02", "attendance", "补卡次数超限", "medium", "《考勤管理制度》3.4 忘打卡", check_forget_punch),
    Rule("ATT-APP-01", "approval", "请假审批层级不足", "medium", "《考勤管理制度》4.1 请假流程", check_leave_approval),
    Rule("ATT-TIME-03", "timeliness", "加班时长超限", "medium", "《考勤管理制度》6.2 加班时长限制", check_overtime_hours),
)

# ============================ IT 权限与安全规则 ============================


def check_password_strength(fields: dict) -> list[dict]:
    """2.2 密码不少于 8 位，且包含大小写字母、数字、特殊字符。"""
    password = _text(fields, "password")
    if not password:
        return []
    missing = []
    if len(password) < 8:
        missing.append("长度不足 8 位")
    if not any(c.isupper() for c in password):
        missing.append("缺少大写字母")
    if not any(c.islower() for c in password):
        missing.append("缺少小写字母")
    if not any(c.isdigit() for c in password):
        missing.append("缺少数字")
    if not any(not c.isalnum() for c in password):
        missing.append("缺少特殊字符")
    if not missing:
        return []
    return [_v(
        "密码强度不达标",
        f"密码{'、'.join(missing)}，不符合制度 2.2 的强度要求。",
        "要求用户重置为符合强度要求的密码，禁止使用姓名拼音、生日、手机号等弱口令。",
    )]


def check_password_rotation(fields: dict) -> list[dict]:
    """2.3 核心系统密码每 90 天更换，不得与最近 5 次重复。"""
    age = _num(fields, "password_age_days")
    findings: list[dict] = []
    if age and age > 90:
        findings.append(_v(
            "密码超期未更换",
            f"当前密码已使用 {age:g} 天，超过 90 天更换周期。",
            "通知用户更换密码，并核对新密码是否与最近 5 次重复。",
        ))
    if _flag(fields, "password_reused"):
        findings.append(_v(
            "重复使用历史密码",
            "新密码与最近 5 次使用过的密码重复，违反制度 2.3。",
            "要求重新设置未使用过的密码。",
        ))
    return findings


def check_device_usage(fields: dict) -> list[dict]:
    """3.2 / 3.3 禁止非工作软件、未认证外接存储。"""
    findings: list[dict] = []
    software = _text(fields, "software")
    forbidden = [word for word in ("游戏", "视频剪辑", "股票", "挖矿", "虚拟货币") if word in software]
    if forbidden:
        findings.append(_v(
            "安装非工作软件",
            f"终端安装「{'、'.join(forbidden)}」类软件，属于制度 3.2 禁止行为。",
            "卸载相关软件；专业软件须走 OA 软件申请审批。",
        ))
    if _text(fields, "usb") and not _flag(fields, "usb_certified"):
        findings.append(_v(
            "使用未认证外接存储",
            "使用未经公司认证的 U 盘/移动硬盘，违反制度 3.3。",
            "先进行病毒扫描并申请认证后再使用。",
        ))
    return findings


def check_data_channel(fields: dict) -> list[dict]:
    """5.3 工作文件仅可通过企业微信、OA 或公司云盘传输。"""
    channel = _text(fields, "data_channel")
    if not channel:
        return []
    if any(word in channel for word in ("个人微信", "QQ", "个人邮箱", "私人邮箱")):
        return [_v(
            "使用个人渠道传输工作文件",
            f"通过「{channel}」传输工作文件，违反制度 5.3。",
            "改用企业微信 / OA / 公司云盘；已外发文件须评估泄露风险并上报。",
        )]
    return []


def check_prod_change(fields: dict) -> list[dict]:
    """6.3 严禁在生产环境直接改数据或执行脚本，须走变更流程。"""
    if _flag(fields, "prod_change_approved"):
        return []
    if not _flag(fields, "prod_operation"):
        return []
    return [_v(
        "生产环境变更未审批",
        "在生产环境执行变更但未见变更申请与审批记录，违反制度 6.3。",
        "立即停止操作并回滚，补走变更流程（评估、测试验证、审批、窗口期执行）。",
    )]


def check_license(fields: dict) -> list[dict]:
    """9.1 GPL / AGPL 协议禁止直接用于产品；协议不明确须合规评估。"""
    license_type = _text(fields, "license_type").upper()
    if not license_type:
        return []
    if "GPL" in license_type:
        return [_v(
            "使用传染性开源协议组件",
            f"组件协议为 {license_type}，具有传染性，禁止在产品中直接使用。",
            "替换为 MIT / Apache 2.0 / BSD 类组件，或提交信息技术部合规岗评估。",
        )]
    if license_type in ("UNKNOWN", "未知"):
        return [_v(
            "开源协议不明确",
            "组件协议类型不明确，须提交信息技术部合规岗评估后方可使用。",
            "补充组件协议信息并登记到软件物料清单。",
        )]
    return []


IT_RULES = (
    Rule("IT-SEC-01", "security", "密码强度不达标", "high", "《IT与信息安全规范》2.2 密码强度", check_password_strength),
    Rule("IT-SEC-02", "security", "密码超期或重复使用", "high", "《IT与信息安全规范》2.3 密码更换", check_password_rotation),
    Rule("IT-SEC-03", "security", "终端违规使用", "medium", "《IT与信息安全规范》3.2 3.3 软件安装与设备安全", check_device_usage),
    Rule("IT-SEC-04", "security", "数据外传渠道违规", "high", "《IT与信息安全规范》5.3 数据传输", check_data_channel),
    Rule("IT-APP-01", "approval", "生产变更未审批", "high", "《IT与信息安全规范》6.3 生产环境操作", check_prod_change),
    Rule("IT-SEC-05", "security", "开源协议不合规", "high", "《IT与信息安全规范》9.1 开源协议", check_license),
)

# ============================ 场景注册表 ============================

SCENES: dict[str, SceneSpec] = {
    "expense": SceneSpec(
        scene="expense",
        label="费用报销合规审核",
        doc_dir="expense_data",
        doc_file="费用报销管理制度.md",
        dimensions=("amount", "timeliness", "invoice", "approval"),
        rules=EXPENSE_RULES,
    ),
    "attendance": SceneSpec(
        scene="attendance",
        label="考勤异常合规审核",
        doc_dir="attendance_data",
        doc_file="考勤管理制度.md",
        dimensions=("attendance", "timeliness", "approval"),
        rules=ATTENDANCE_RULES,
    ),
    "it_spec": SceneSpec(
        scene="it_spec",
        label="IT 权限与操作合规审核",
        doc_dir="it_spec_data",
        doc_file="IT与信息安全规范.md",
        dimensions=("security", "approval"),
        rules=IT_RULES,
    ),
}

DEFAULT_SCENE = "expense"


def get_scene_spec(scene: str | None) -> SceneSpec:
    """未知场景统一回落到费用报销，保证图不会因为入参异常而中断。"""
    return SCENES.get(scene or DEFAULT_SCENE, SCENES[DEFAULT_SCENE])


def run_dimension(scene: str, dimension: str, fields: dict) -> list[dict]:
    """执行某一维度的全部规则，返回该维度的违规项。"""
    spec = get_scene_spec(scene)
    findings: list[dict] = []
    for rule in spec.rules:
        if rule.dimension != dimension:
            continue
        for item in rule.checker(fields):
            findings.append({
                **item,
                "rule_id": rule.rule_id,
                "dimension": dimension,
                "dimension_label": DIMENSION_LABELS.get(dimension, dimension),
                "severity": rule.severity,
                "severity_label": SEVERITY_LABELS[rule.severity],
                "basis": rule.basis,
                "source": "rule_engine",
            })
    return findings


def assess_violations(violations: list[dict]) -> tuple[int, str, str]:
    """确定性裁决：按严重度加权累计风险分，映射风险等级与处理决定。

    高风险一票即建议驳回；中风险转人工复核；无违规则自动通过。
    """
    if not violations:
        return 0, "low", "pass"

    score = sum(SEVERITY_WEIGHT.get(item.get("severity", "low"), 10) for item in violations)
    score = min(100, score)

    if any(item.get("severity") == "high" for item in violations) or score >= 60:
        level, decision = "high", "reject"
    elif any(item.get("severity") == "medium" for item in violations) or score >= 20:
        level, decision = "medium", "manual_review"
    else:
        level, decision = "low", "pass"
    return score, level, decision
