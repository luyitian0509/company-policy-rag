"""mcp_agent 全局配置：目录、端口、模型、密钥与环境变量读取。

只读引用 rag_qa / mysql_qa 下的制度与 FAQ 原始数据，不做任何写入。
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "hr.db"

# ---- 原始数据源（只读）----
DOCS_DIR = PROJECT_ROOT / "rag_qa" / "data" / "company_docs"
FAQ_CSV_PATH = PROJECT_ROOT / "mysql_qa" / "data" / "policy_faq.csv"

DOC_FILES = {
    "handbook": {
        "path": DOCS_DIR / "handbook_data" / "员工手册.md",
        "source": "员工手册 V3.2（人力资源部）",
    },
    "expense": {
        "path": DOCS_DIR / "expense_data" / "费用报销管理制度.md",
        "source": "费用报销管理制度 V2.8（财务部）",
    },
    "attendance": {
        "path": DOCS_DIR / "attendance_data" / "考勤管理制度.md",
        "source": "考勤管理制度（人力资源部）",
    },
    "it": {
        "path": DOCS_DIR / "it_spec_data" / "IT与信息安全规范.md",
        "source": "IT与信息安全规范（IT 部）",
    },
}

# MCP resource uri -> 制度 key
RESOURCES = {
    "policy://handbook": "handbook",
    "policy://expense": "expense",
    "policy://attendance": "attendance",
    "policy://it": "it",
}

# ---- HTTP / MCP 服务 ----
API_HOST = "127.0.0.1"
API_PORT = int(os.getenv("MCP_AGENT_PORT", "8018"))
MCP_HTTP_HOST = "127.0.0.1"
MCP_HTTP_PORT = int(os.getenv("MCP_STREAMABLE_PORT", "8019"))

# ---- LLM ----
DEEPSEEK_BASE_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
LLM_TIMEOUT_S = 90

# ---- Agent 循环参数 ----
MAX_TOOL_ROUNDS = 6          # 最多 6 轮工具调用
HISTORY_TURNS = 10           # 会话保留最近 10 轮
APPROVAL_TIMEOUT_S = 300     # 等待人工确认的超时时间

WRITE_TOOLS = {"submit_request", "cancel_request"}


def _load_env_file(path: Path) -> None:
    """极简 .env 解析：KEY=VALUE，忽略注释与空行，不覆盖已存在的环境变量。"""
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_env_file(BASE_DIR / ".env")


def deepseek_api_key() -> str | None:
    """读取 DeepSeek 密钥，没有则返回 None（planner 自动降级到离线模式）。"""
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    return key or None


def planner_mode() -> str:
    return "llm" if deepseek_api_key() else "offline"


# ---- MCP 客户端传输（Agent 调工具走哪条链路）----
MCP_TRANSPORTS = ("inproc", "stdio", "http")


def mcp_transport() -> str:
    """inproc（默认，进程内直调）/ stdio（起子进程走 MCP 协议）/ http（连 8019 的 streamable-http）。"""
    value = os.getenv("MCP_TRANSPORT", "inproc").strip().lower()
    return value if value in MCP_TRANSPORTS else "inproc"


def mcp_stdio_python() -> str:
    """stdio 模式拉起 MCP server 的解释器，默认与当前进程一致。"""
    import sys

    return os.getenv("MCP_STDIO_PYTHON", "").strip() or sys.executable


def mcp_http_url() -> str:
    return os.getenv("MCP_HTTP_URL", f"http://{MCP_HTTP_HOST}:{MCP_HTTP_PORT}/mcp").strip()


MCP_SERVER_MODULE = "mcp_agent.mcp_server"
MCP_CONNECT_TIMEOUT_S = 40    # 建连（含子进程冷启动）超时
MCP_CALL_TIMEOUT_S = 60       # 单次工具调用超时
