"""FastMCP server：把 9 个业务能力封装成 MCP tools，并暴露 4 个制度 resources。

启动方式（在 CompanyPolicyRAG 目录下）：
    python -m mcp_agent.mcp_server                    # 默认 stdio
    python -m mcp_agent.mcp_server --transport streamable-http   # http://127.0.0.1:8019/mcp

工具描述统一取自 tools.TOOL_SPECS，保证 MCP 侧、HTTP /api/tools、LLM function calling
三处对模型的描述完全一致（描述质量 = 模型选工具的准确率）。
"""

from __future__ import annotations

import argparse
import sys
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

if __package__ in (None, ""):  # 支持 `python mcp_agent/mcp_server.py` 直接运行
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    from mcp_agent import config, store, tools  # type: ignore[no-redef]
else:
    from . import config, store, tools


def _desc(tool: str, param: str) -> str:
    for spec in tools.TOOL_SPECS:
        if spec["name"] == tool:
            for p in spec["params"]:
                if p["name"] == param:
                    return p["description"]
    return ""


def _default(tool: str, param: str, fallback: Any) -> Any:
    for spec in tools.TOOL_SPECS:
        if spec["name"] == tool:
            for p in spec["params"]:
                if p["name"] == param:
                    return p.get("default", fallback)
    return fallback


def _tool_desc(name: str) -> str:
    return tools.TOOL_BY_NAME[name]["description"]


mcp = FastMCP(
    name="company-policy-hr",
    instructions=(
        "公司制度与人事业务 MCP 服务器。提供制度检索、FAQ 检索、员工档案、假期余额、差旅标准、"
        "申请单查询、单据审核（只读）与提交/撤销申请（写，需人工确认）共 9 个工具，"
        "以及 4 份制度全文 resource。回答制度问题时请引用条款号与出处；"
        "写操作调用后需等待人工确认，不要重复调用。"
    ),
    host=config.MCP_HTTP_HOST,
    port=config.MCP_HTTP_PORT,
)


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
@mcp.tool(name="search_policy", description=_tool_desc("search_policy"))
def search_policy(
    query: Annotated[str, Field(description=_desc("search_policy", "query"))],
    top_k: Annotated[int, Field(description=_desc("search_policy", "top_k"))] = _default("search_policy", "top_k", 3),
) -> dict[str, Any]:
    return tools.call_tool("search_policy", {"query": query, "top_k": top_k})


@mcp.tool(name="search_faq", description=_tool_desc("search_faq"))
def search_faq(
    query: Annotated[str, Field(description=_desc("search_faq", "query"))],
    top_k: Annotated[int, Field(description=_desc("search_faq", "top_k"))] = _default("search_faq", "top_k", 5),
) -> dict[str, Any]:
    return tools.call_tool("search_faq", {"query": query, "top_k": top_k})


@mcp.tool(name="get_employee", description=_tool_desc("get_employee"))
def get_employee(
    keyword: Annotated[str, Field(description=_desc("get_employee", "keyword"))],
) -> dict[str, Any]:
    return tools.call_tool("get_employee", {"keyword": keyword})


@mcp.tool(name="get_leave_balance", description=_tool_desc("get_leave_balance"))
def get_leave_balance(
    employee_id: Annotated[str, Field(description=_desc("get_leave_balance", "employee_id"))],
) -> dict[str, Any]:
    return tools.call_tool("get_leave_balance", {"employee_id": employee_id})


@mcp.tool(name="query_expense_limit", description=_tool_desc("query_expense_limit"))
def query_expense_limit(
    city_tier: Annotated[str, Field(description=_desc("query_expense_limit", "city_tier"))],
    category: Annotated[str, Field(description=_desc("query_expense_limit", "category"))],
) -> dict[str, Any]:
    return tools.call_tool("query_expense_limit", {"city_tier": city_tier, "category": category})


@mcp.tool(name="list_requests", description=_tool_desc("list_requests"))
def list_requests(
    employee_id: Annotated[str, Field(description=_desc("list_requests", "employee_id"))],
    status: Annotated[str, Field(description=_desc("list_requests", "status"))] = _default("list_requests", "status", "all"),
) -> dict[str, Any]:
    return tools.call_tool("list_requests", {"employee_id": employee_id, "status": status})


@mcp.tool(name="audit_document", description=_tool_desc("audit_document"))
def audit_document(
    text: Annotated[str, Field(description=_desc("audit_document", "text"))],
    scene: Annotated[str, Field(description=_desc("audit_document", "scene"))] = _default("audit_document", "scene", "expense"),
) -> dict[str, Any]:
    return tools.call_tool("audit_document", {"text": text, "scene": scene})


@mcp.tool(name="submit_request", description=_tool_desc("submit_request"))
def submit_request(
    employee_id: Annotated[str, Field(description=_desc("submit_request", "employee_id"))],
    request_type: Annotated[str, Field(description=_desc("submit_request", "request_type"))],
    payload: Annotated[dict[str, Any], Field(description=_desc("submit_request", "payload"))],
) -> dict[str, Any]:
    return tools.call_tool(
        "submit_request",
        {"employee_id": employee_id, "request_type": request_type, "payload": payload},
    )


@mcp.tool(name="cancel_request", description=_tool_desc("cancel_request"))
def cancel_request(
    request_id: Annotated[str, Field(description=_desc("cancel_request", "request_id"))],
) -> dict[str, Any]:
    return tools.call_tool("cancel_request", {"request_id": request_id})


# --------------------------------------------------------------------------- #
# resources：4 份制度全文
# --------------------------------------------------------------------------- #
_RESOURCE_META = {
    "policy://handbook": ("员工手册", "员工手册全文（V3.2，含入职试用期、工时休假、薪酬福利、绩效晋升、保密竞业、离职）。"),
    "policy://expense": ("费用报销管理制度", "报销管理制度全文（V2.8，含报销时限、票据要求、审批流程、差旅与招待标准、违规处理）。"),
    "policy://attendance": ("考勤管理制度", "考勤管理制度全文（含标准工时、迟到早退旷工、请假管理、出差、加班补偿、绩效关联）。"),
    "policy://it": ("IT与信息安全规范", "IT 与信息安全规范全文（含账号密码、终端设备、网络使用、数据安全、权限、安全红线）。"),
}


@mcp.resource(
    "policy://handbook",
    name="员工手册",
    title="员工手册全文",
    description=_RESOURCE_META["policy://handbook"][1],
    mime_type="text/markdown",
)
def handbook() -> str:
    return store.doc_fulltext("handbook")


@mcp.resource(
    "policy://expense",
    name="费用报销管理制度",
    title="费用报销管理制度全文",
    description=_RESOURCE_META["policy://expense"][1],
    mime_type="text/markdown",
)
def expense_policy() -> str:
    return store.doc_fulltext("expense")


@mcp.resource(
    "policy://attendance",
    name="考勤管理制度",
    title="考勤管理制度全文",
    description=_RESOURCE_META["policy://attendance"][1],
    mime_type="text/markdown",
)
def attendance_policy() -> str:
    return store.doc_fulltext("attendance")


@mcp.resource(
    "policy://it",
    name="IT与信息安全规范",
    title="IT与信息安全规范全文",
    description=_RESOURCE_META["policy://it"][1],
    mime_type="text/markdown",
)
def it_policy() -> str:
    return store.doc_fulltext("it")


def main() -> None:
    parser = argparse.ArgumentParser(description="CompanyPolicyRAG MCP server（9 tools + 4 resources）")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="传输方式，默认 stdio；streamable-http 监听 %s:%s" % (config.MCP_HTTP_HOST, config.MCP_HTTP_PORT),
    )
    args = parser.parse_args()

    store.ensure_db()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
