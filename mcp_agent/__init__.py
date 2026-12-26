"""mcp_agent：MCP 工具调度 Agent 子系统。

模块：
- config   路径/端口/模型/密钥
- store    SQLite 建表、种子数据、制度切分与 bigram 检索
- tools    9 个工具的业务实现
- mcp_server  FastMCP 暴露 9 tools + 4 resources（stdio / streamable-http）
- planner  LLM function calling 循环 + 离线 planner + 写操作人工确认
- api      FastAPI + SSE 网关
"""

__all__ = ["api", "config", "mcp_server", "planner", "store", "tools"]
