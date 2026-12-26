"""SQLite 存储层：建表、灌种子数据、制度切分入库、中文 bigram 检索。

设计要点：
- 制度/FAQ 只从 rag_qa、mysql_qa 的原始文件读取，切分后写入本地 SQLite，不改动源文件；
- 检索用「中文 bigram + IDF 打分」，不依赖 Milvus/向量模型，保证离线可演示；
- 所有业务表（员工、假期、申请、报销标准）首次运行自动建表并灌种子数据。
"""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from . import config

_init_lock = threading.Lock()
_initialized = False

# 城市 -> 报销城市分档（A 一线 / B 二线 / C 其他）
CITY_TIER: dict[str, str] = {
    "北京": "A", "上海": "A", "广州": "A", "深圳": "A",
    "杭州": "B", "南京": "B", "成都": "B", "武汉": "B", "西安": "B",
    "苏州": "B", "天津": "B", "重庆": "B", "长沙": "B", "厦门": "B", "青岛": "B",
}

TIER_NAME = {"A": "A 档（一线城市）", "B": "B 档（二线城市）", "C": "C 档（其他城市）"}

_CATEGORY_ALIAS = {
    "住宿": "住宿", "住宿费": "住宿", "酒店": "住宿",
    "餐补": "餐补", "伙食": "餐补", "伙食补贴": "餐补", "餐饮": "餐补", "吃饭": "餐补",
    "交通": "市内交通", "市内交通": "市内交通", "打车": "市内交通",
    "招待": "业务招待", "业务招待": "业务招待", "业务招待费": "业务招待",
}

EMPLOYEES: list[tuple] = [
    ("E1001", "张三", "销售部", "P6", "高级销售经理", "2018-03-05", "zhang.san@example.com", "王海"),
    ("E1002", "李四", "技术部", "P7", "资深后端工程师", "2016-07-11", "li.si@example.com", "陈晓"),
    ("E1003", "王五", "财务部", "P5", "财务专员", "2021-09-01", "wang.wu@example.com", "何静"),
    ("E1004", "赵六", "人力资源部", "P6", "HRBP", "2019-11-18", "zhao.liu@example.com", "何静"),
    ("E1005", "陈晓", "技术部", "P8", "技术专家", "2014-02-24", "chen.xiao@example.com", "王海"),
    ("E1006", "刘洋", "市场部", "P5", "市场专员", "2022-04-06", "liu.yang@example.com", "王海"),
    ("E1007", "周敏", "法务部", "P6", "法务经理", "2025-11-03", "zhou.min@example.com", "何静"),
    ("E1008", "吴强", "运营部", "P4", "运营助理", "2026-06-15", "wu.qiang@example.com", "王海"),
]

# employee_id, 年假总额, 已用, 病假总额, 已用, 调休余额
BALANCES: list[tuple] = [
    ("E1001", 10.0, 5.0, 10.0, 2.0, 1.5),
    ("E1002", 15.0, 6.0, 10.0, 1.0, 2.0),
    ("E1003", 5.0, 0.0, 10.0, 0.0, 0.0),
    ("E1004", 10.0, 10.0, 10.0, 3.0, 0.5),
    ("E1005", 15.0, 3.0, 10.0, 0.0, 3.0),
    ("E1006", 5.0, 2.0, 10.0, 1.0, 0.0),
    ("E1007", 5.0, 0.0, 10.0, 0.0, 0.0),
    ("E1008", 0.0, 0.0, 10.0, 0.0, 0.0),
]

REQUESTS: list[tuple] = [
    ("REQ-20261120-0001", "E1001", "leave", {"leave_type": "annual", "start": "2026-11-24", "end": "2026-11-25", "days": 2, "reason": "家庭事务"}, "approved", "2026-11-20 10:12:00", "直属上级已同意"),
    ("REQ-20261128-0002", "E1002", "expense", {"amount": 1860.0, "category": "差旅费", "city": "上海", "note": "客户现场支持"}, "pending", "2026-11-28 16:40:00", ""),
    ("REQ-20261202-0003", "E1003", "expense", {"amount": 620.0, "category": "住宿", "city": "杭州", "note": "培训出差"}, "rejected", "2026-12-02 09:05:00", "住宿超标 220 元且未提前申请"),
    ("REQ-20261210-0004", "E1005", "leave", {"leave_type": "comp", "start": "2026-12-14", "end": "2026-12-14", "days": 1, "reason": "调休"}, "approved", "2026-12-10 14:22:00", ""),
    ("REQ-20261218-0005", "E1008", "expense", {"amount": 300.0, "category": "办公用品", "note": "显示器支架"}, "pending", "2026-12-18 11:30:00", ""),
]

# city_tier, tier_name, category, limit, unit, note
EXPENSE_LIMITS: list[tuple] = [
    ("A", TIER_NAME["A"], "住宿", 500.0, "元/晚", "北京、上海、广州、深圳"),
    ("A", TIER_NAME["A"], "餐补", 100.0, "元/天", "按实际出差天数计算"),
    ("A", TIER_NAME["A"], "市内交通", 200.0, "元/天", "凭行程单实报实销"),
    ("A", TIER_NAME["A"], "业务招待", 300.0, "元/人", "副总裁及以上陪同"),
    ("B", TIER_NAME["B"], "住宿", 400.0, "元/晚", "杭州、南京、成都、武汉等"),
    ("B", TIER_NAME["B"], "餐补", 100.0, "元/天", "按实际出差天数计算"),
    ("B", TIER_NAME["B"], "市内交通", 150.0, "元/天", "凭行程单实报实销"),
    ("B", TIER_NAME["B"], "业务招待", 200.0, "元/人", "重要客户"),
    ("C", TIER_NAME["C"], "住宿", 300.0, "元/晚", "其他城市"),
    ("C", TIER_NAME["C"], "餐补", 100.0, "元/天", "按实际出差天数计算"),
    ("C", TIER_NAME["C"], "市内交通", 100.0, "元/天", "凭行程单实报实销"),
    ("C", TIER_NAME["C"], "业务招待", 100.0, "元/人", "普通客户"),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    department  TEXT NOT NULL,
    level       TEXT,
    title       TEXT,
    hire_date   TEXT,
    email       TEXT,
    manager     TEXT
);
CREATE TABLE IF NOT EXISTS leave_balance (
    employee_id    TEXT PRIMARY KEY,
    annual_total   REAL NOT NULL DEFAULT 0,
    annual_used    REAL NOT NULL DEFAULT 0,
    sick_total     REAL NOT NULL DEFAULT 0,
    sick_used      REAL NOT NULL DEFAULT 0,
    comp_remaining REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS requests (
    request_id   TEXT PRIMARY KEY,
    employee_id  TEXT NOT NULL,
    request_type TEXT NOT NULL,
    payload      TEXT NOT NULL,
    status       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    note         TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS expense_limits (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    city_tier    TEXT NOT NULL,
    tier_name    TEXT NOT NULL,
    category     TEXT NOT NULL,
    limit_amount REAL NOT NULL,
    unit         TEXT NOT NULL,
    note         TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chunks (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    doc     TEXT NOT NULL,
    source  TEXT NOT NULL,
    chapter TEXT,
    clause  TEXT,
    title   TEXT,
    content TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS faq (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    question TEXT NOT NULL,
    answer   TEXT NOT NULL,
    source   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_requests_emp ON requests(employee_id);
"""


def connect() -> sqlite3.Connection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# --------------------------------------------------------------------------- #
# 初始化
# --------------------------------------------------------------------------- #
def ensure_db(force_rebuild: bool = False) -> None:
    """建表 + 灌种子数据 + 制度切分入库。幂等，首次调用真正干活。"""
    global _initialized
    with _init_lock:
        if _initialized and not force_rebuild:
            return
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = connect()
        try:
            conn.executescript(SCHEMA)
            _seed_business(conn)
            _seed_knowledge(conn, force=force_rebuild)
            conn.commit()
        finally:
            conn.close()
        _initialized = True


def _seed_business(conn: sqlite3.Connection) -> None:
    if conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0] == 0:
        conn.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?,?)", EMPLOYEES)
    if conn.execute("SELECT COUNT(*) FROM leave_balance").fetchone()[0] == 0:
        conn.executemany("INSERT INTO leave_balance VALUES (?,?,?,?,?,?)", BALANCES)
    if conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
            [
                (rid, eid, rtype, json.dumps(payload, ensure_ascii=False), status, created, note)
                for rid, eid, rtype, payload, status, created, note in REQUESTS
            ],
        )
    if conn.execute("SELECT COUNT(*) FROM expense_limits").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO expense_limits (city_tier, tier_name, category, limit_amount, unit, note)"
            " VALUES (?,?,?,?,?,?)",
            EXPENSE_LIMITS,
        )


def _seed_knowledge(conn: sqlite3.Connection, force: bool = False) -> None:
    if not force and conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0:
        return
    if force:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM faq")

    for key, meta in config.DOC_FILES.items():
        path: Path = meta["path"]
        if not path.exists():
            continue
        for chunk in split_markdown(path.read_text(encoding="utf-8")):
            conn.execute(
                "INSERT INTO chunks (doc, source, chapter, clause, title, content) VALUES (?,?,?,?,?,?)",
                (key, meta["source"], chunk["chapter"], chunk["clause"], chunk["title"], chunk["content"]),
            )

    faq_path = config.FAQ_CSV_PATH
    if faq_path.exists():
        with faq_path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                conn.execute(
                    "INSERT INTO faq (category, question, answer, source) VALUES (?,?,?,?)",
                    (
                        (row.get("类别") or "").strip(),
                        (row.get("问题") or "").strip(),
                        (row.get("答案") or "").strip(),
                        "FAQ 知识库（mysql_qa）",
                    ),
                )


def split_markdown(text: str) -> list[dict[str, str]]:
    """按 `### 条款号 标题` 切分制度文件，条款正文到下一个标题为止。"""
    chunks: list[dict[str, str]] = []
    chapter = ""
    current: dict[str, str] | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal current, buf
        if current is not None:
            body = "\n".join(line.strip() for line in buf if line.strip())
            if body:
                current["content"] = body
                chunks.append(current)
        current, buf = None, []

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("## ") and not line.startswith("### "):
            flush()
            chapter = line[3:].strip()
            continue
        if line.startswith("### "):
            flush()
            heading = line[4:].strip()
            m = re.match(r"^(\d+\.\d+)\s+(.*)$", heading)
            current = {
                "chapter": chapter,
                "clause": m.group(1) if m else "",
                "title": m.group(2).strip() if m else heading,
            }
            continue
        if line.startswith("# "):
            flush()
            continue
        buf.append(line)
    flush()
    return chunks


# --------------------------------------------------------------------------- #
# 中文 bigram 检索
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> set[str]:
    text = (text or "").lower()
    toks: set[str] = set(re.findall(r"[a-z0-9]+", text))
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        toks.update(seg)
        toks.update(seg[i:i + 2] for i in range(len(seg) - 1))
    return toks


_TOKEN_CACHE: dict[str, Any] = {"stamp": None, "chunks": [], "df": {}, "faq": []}


def _load_search_cache(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT id, doc, source, chapter, clause, title, content FROM chunks"
    ).fetchall()
    chunks = []
    df: dict[str, int] = {}
    for row in rows:
        toks = tokenize(f"{row['title']} {row['chapter']} {row['content']}")
        chunks.append({"row": dict(row), "tokens": toks})
        for t in toks:
            df[t] = df.get(t, 0) + 1
    faq_rows = conn.execute("SELECT category, question, answer, source FROM faq").fetchall()
    faq = [
        {"row": dict(r), "tokens": tokenize(f"{r['question']} {r['answer']} {r['category']}")}
        for r in faq_rows
    ]
    _TOKEN_CACHE.update({"chunks": chunks, "df": df, "faq": faq})


def _idf(token: str, total: int) -> float:
    df = _TOKEN_CACHE["df"].get(token, 0)
    return math.log(1 + total / (1 + df))


def _score(query_tokens: set[str], tokens: set[str], total: int, boost_tokens: set[str] = set()) -> float:
    score = 0.0
    for t in query_tokens:
        if t in tokens:
            score += _idf(t, total)
        if t in boost_tokens:
            score += 0.6 * _idf(t, total)
    return score


def search_chunks(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    ensure_db()
    conn = connect()
    try:
        if not _TOKEN_CACHE["chunks"]:
            _load_search_cache(conn)
    finally:
        conn.close()

    chunks = _TOKEN_CACHE["chunks"]
    total = max(len(chunks), 1)
    q = tokenize(query)
    scored = []
    for item in chunks:
        row = item["row"]
        title_tokens = tokenize(f"{row['title']} {row['chapter']}")
        s = _score(q, item["tokens"], total, title_tokens)
        if s > 0:
            scored.append((s, row))
    scored.sort(key=lambda x: -x[0])
    out = []
    for score, row in scored[: max(1, top_k)]:
        out.append(
            {
                "clause": row["clause"] or row["chapter"],
                "title": row["title"],
                "snippet": _snippet(row["content"], q),
                "source": row["source"],
                "doc": row["doc"],
                "score": round(score, 2),
            }
        )
    return out


def _snippet(content: str, q: set[str], width: int = 160) -> str:
    """截取与查询最相关的一段原文，避免整段返回。"""
    if len(content) <= width:
        return content
    best, best_hit = 0, -1
    for i in range(0, max(1, len(content) - 40), 30):
        hit = sum(1 for t in q if t in content[i:i + width])
        if hit > best_hit:
            best, best_hit = i, hit
    piece = content[best:best + width]
    return ("…" if best > 0 else "") + piece + ("…" if best + width < len(content) else "")


def search_faq(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    ensure_db()
    conn = connect()
    try:
        if not _TOKEN_CACHE["faq"]:
            _load_search_cache(conn)
    finally:
        conn.close()

    faq = _TOKEN_CACHE["faq"]
    total = max(len(faq), 1)
    q = tokenize(query)
    scored = []
    for item in faq:
        row = item["row"]
        s = _score(q, item["tokens"], total, tokenize(row["question"]))
        if s > 0:
            scored.append((s, row))
    scored.sort(key=lambda x: -x[0])
    return [
        {
            "question": row["question"],
            "answer": row["answer"],
            "category": row["category"],
            "source": row["source"],
            "score": round(score, 2),
        }
        for score, row in scored[: max(1, top_k)]
    ]


# --------------------------------------------------------------------------- #
# 业务查询 / 写操作
# --------------------------------------------------------------------------- #
def find_employee(keyword: str) -> dict[str, Any] | None:
    ensure_db()
    kw = (keyword or "").strip()
    if not kw:
        return None
    conn = connect()
    try:
        row = conn.execute(
            "SELECT * FROM employees WHERE UPPER(employee_id) = UPPER(?) OR name = ?",
            (kw, kw),
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM employees WHERE employee_id LIKE ? OR name LIKE ?"
                " OR department LIKE ? OR email LIKE ?",
                (f"%{kw}%", f"%{kw}%", f"%{kw}%", f"%{kw}%"),
            ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def find_employees_by_name(name: str) -> list[dict[str, Any]]:
    if not name:
        return []
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM employees WHERE name LIKE ?", (f"%{name}%",)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_balance(employee_id: str) -> dict[str, Any] | None:
    ensure_db()
    conn = connect()
    try:
        row = conn.execute(
            "SELECT * FROM leave_balance WHERE UPPER(employee_id) = UPPER(?)", (employee_id,)
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["annual_remaining"] = round(data["annual_total"] - data["annual_used"], 1)
        data["sick_remaining"] = round(data["sick_total"] - data["sick_used"], 1)
        return data
    finally:
        conn.close()


def resolve_city_tier(city_tier: str) -> str:
    """接受 A/B/C 或城市名，统一成 A/B/C。"""
    raw = (city_tier or "").strip()
    if not raw:
        return ""
    m = re.match(r"^([ABCabc])", raw)
    if m:
        return m.group(1).upper()
    for city, tier in CITY_TIER.items():
        if city in raw:
            return tier
    if re.search(r"一线|北上广深", raw):
        return "A"
    if re.search(r"二线", raw):
        return "B"
    if re.search(r"三线|其他", raw):
        return "C"
    return "C"


def normalize_category(category: str) -> str:
    raw = (category or "").strip()
    if not raw:
        return "住宿"
    if raw in _CATEGORY_ALIAS:
        return _CATEGORY_ALIAS[raw]
    for key, val in _CATEGORY_ALIAS.items():
        if key in raw:
            return val
    return raw


def get_expense_limits(city_tier: str, category: str) -> dict[str, Any] | None:
    ensure_db()
    tier = resolve_city_tier(city_tier)
    cat = normalize_category(category)
    conn = connect()
    try:
        if tier:
            row = conn.execute(
                "SELECT * FROM expense_limits WHERE city_tier = ? AND category = ?", (tier, cat)
            ).fetchone()
            if row:
                data = dict(row)
                data["all_categories"] = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT category, limit_amount, unit FROM expense_limits WHERE city_tier = ?"
                        " ORDER BY id",
                        (tier,),
                    ).fetchall()
                ]
                return data
        row = conn.execute(
            "SELECT * FROM expense_limits WHERE category = ? ORDER BY city_tier", (cat,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_requests(employee_id: str, status: str = "all") -> list[dict[str, Any]]:
    ensure_db()
    conn = connect()
    try:
        sql = "SELECT * FROM requests WHERE employee_id = ?"
        args: list[Any] = [employee_id]
        if status and status.lower() in {"pending", "approved", "rejected"}:
            sql += " AND status = ?"
            args.append(status.lower())
        sql += " ORDER BY created_at DESC"
        out = []
        for row in conn.execute(sql, args).fetchall():
            item = dict(row)
            item["payload"] = json.loads(item["payload"]) if item["payload"] else {}
            out.append(item)
        return out
    finally:
        conn.close()


def get_request(request_id: str) -> dict[str, Any] | None:
    ensure_db()
    conn = connect()
    try:
        row = conn.execute(
            "SELECT * FROM requests WHERE UPPER(request_id) = UPPER(?)", ((request_id or "").strip(),)
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["payload"] = json.loads(item["payload"]) if item["payload"] else {}
        return item
    finally:
        conn.close()


def create_request(employee_id: str, request_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    ensure_db()
    conn = connect()
    try:
        today = datetime.now().strftime("%Y%m%d")
        seq = conn.execute(
            "SELECT COUNT(*) FROM requests WHERE request_id LIKE ?", (f"REQ-{today}-%",)
        ).fetchone()[0] + 1
        existing = {r[0] for r in conn.execute("SELECT request_id FROM requests").fetchall()}
        request_id = f"REQ-{today}-{seq:04d}"
        while request_id in existing:
            seq += 1
            request_id = f"REQ-{today}-{seq:04d}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "INSERT INTO requests (request_id, employee_id, request_type, payload, status, created_at, note)"
            " VALUES (?,?,?,?,?,?,?)",
            (request_id, employee_id, request_type, json.dumps(payload, ensure_ascii=False), "pending", created_at, ""),
        )
        conn.commit()
        return {
            "request_id": request_id,
            "employee_id": employee_id,
            "request_type": request_type,
            "payload": payload,
            "status": "pending",
            "created_at": created_at,
        }
    finally:
        conn.close()


def cancel_request(request_id: str) -> dict[str, Any]:
    ensure_db()
    conn = connect()
    try:
        item = get_request(request_id)
        if item is None:
            raise ValueError(f"申请单 {request_id} 不存在")
        if item["status"] == "cancelled":
            raise ValueError(f"申请单 {request_id} 已经是撤销状态")
        if item["status"] == "rejected":
            raise ValueError(f"申请单 {request_id} 已被驳回，无需撤销")
        conn.execute(
            "UPDATE requests SET status = 'cancelled', note = ? WHERE request_id = ?",
            ("员工主动撤销（已人工确认）", item["request_id"]),
        )
        conn.commit()
        item["status"] = "cancelled"
        return item
    finally:
        conn.close()


def all_employees() -> list[dict[str, Any]]:
    ensure_db()
    conn = connect()
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM employees ORDER BY employee_id").fetchall()]
    finally:
        conn.close()


def doc_fulltext(doc_key: str) -> str:
    meta = config.DOC_FILES.get(doc_key)
    if not meta:
        raise KeyError(f"未知制度标识：{doc_key}")
    path: Path = meta["path"]
    return path.read_text(encoding="utf-8")


def stats() -> dict[str, int]:
    ensure_db()
    conn = connect()
    try:
        return {
            "employees": conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0],
            "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "faq": conn.execute("SELECT COUNT(*) FROM faq").fetchone()[0],
            "requests": conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0],
        }
    finally:
        conn.close()
