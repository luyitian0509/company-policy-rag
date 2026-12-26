"""真实 MCP 客户端：Agent 通过官方 SDK 的 ClientSession 调用 mcp_server 暴露的工具。

三种执行层（由环境变量 MCP_TRANSPORT 决定）：
- inproc：进程内直调 tools.call_tool（默认，降级路径）
- stdio：stdio_client 起 `python -m mcp_agent.mcp_server` 子进程，全程 MCP 协议
- http：连 http://127.0.0.1:8019/mcp 的 streamable-http server

连接只建立一次并复用；MCP 会话跑在独立 task 里（anyio 的 cancel scope 必须在同一 task
进出，不能跨请求创建/关闭），请求通过队列投递，退出时统一关闭。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from . import config, tools

logger = logging.getLogger("mcp_agent.mcp_client")


class MCPConnectionError(RuntimeError):
    """MCP 建连/调用失败，上层据此降级到 inproc。"""


def _brief(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
    return text[:180]


def _to_internal(name: str, result: Any) -> dict[str, Any]:
    """把 MCP CallToolResult 转成 tools.call_tool 的统一返回结构 {ok, summary, data}。"""
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict) and "summary" in structured:
        return {
            "ok": bool(structured.get("ok", True)),
            "summary": str(structured.get("summary") or ""),
            "data": structured.get("data", {}),
        }

    text = ""
    for item in getattr(result, "content", None) or []:
        chunk = getattr(item, "text", None)
        if chunk:
            text += chunk
    if text.strip().startswith("{") or text.strip().startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "summary" in parsed:
                return {
                    "ok": bool(parsed.get("ok", True)),
                    "summary": str(parsed.get("summary") or ""),
                    "data": parsed.get("data", {}),
                }
        except json.JSONDecodeError:
            pass

    ok = not bool(getattr(result, "isError", False))
    return {
        "ok": ok,
        "summary": text.strip()[:300] or f"工具 {name} 返回空结果",
        "data": structured if isinstance(structured, dict) else {"raw": text[:2000]},
    }


class MCPToolRunner:
    """维护一条长期 MCP 会话（stdio 子进程 或 streamable-http），复用连接。"""

    def __init__(self, transport: str) -> None:
        self.transport = transport
        self._task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[tuple[str, Any, asyncio.Future[Any]]] | None = None
        self._ready: asyncio.Event | None = None
        self._error: BaseException | None = None
        self._tools: list[dict[str, Any]] = []

    # ---- 生命周期 ----
    @property
    def connected(self) -> bool:
        return (
            self._task is not None
            and not self._task.done()
            and self._error is None
            and self._ready is not None
            and self._ready.is_set()
        )

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            if self.connected:
                return
            if self._ready is None:
                raise MCPConnectionError("MCP 会话状态异常")
            await asyncio.wait_for(self._ready.wait(), timeout=config.MCP_CONNECT_TIMEOUT_S)
            if self._error:
                raise MCPConnectionError(_brief(self._error))
            return

        self._queue = asyncio.Queue()
        self._ready = asyncio.Event()
        self._error = None
        self._task = asyncio.create_task(self._session_loop(), name=f"mcp-{self.transport}")
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=config.MCP_CONNECT_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            await self.close()
            raise MCPConnectionError(f"MCP({self.transport}) 建连超时（{config.MCP_CONNECT_TIMEOUT_S}s）") from exc
        if self._error is not None:
            await self.close()
            raise MCPConnectionError(_brief(self._error))

    async def close(self) -> None:
        task, queue = self._task, self._queue
        self._task, self._queue = None, None
        if task is None:
            return
        if task.done() or queue is None:
            with contextlib.suppress(BaseException):
                task.result()
            return
        with contextlib.suppress(Exception):
            queue.put_nowait(("stop", None, asyncio.get_running_loop().create_future()))
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task

    async def _session_loop(self) -> None:
        """独占一个 task 跑 MCP 会话，串行处理队列里的请求。"""
        stack = AsyncExitStack()
        try:
            if self.transport == "stdio":
                params = StdioServerParameters(
                    command=config.mcp_stdio_python(),
                    args=["-m", config.MCP_SERVER_MODULE, "--transport", "stdio"],
                    cwd=str(config.PROJECT_ROOT),
                    env={
                        **os.environ,
                        "PYTHONUNBUFFERED": "1",
                        "PYTHONIOENCODING": "utf-8",
                        "PYTHONPATH": str(config.PROJECT_ROOT),
                    },
                )
                read, write = await stack.enter_async_context(stdio_client(params))
            elif self.transport == "http":
                read, write, _ = await stack.enter_async_context(streamablehttp_client(config.mcp_http_url()))
            else:  # pragma: no cover - 由 config.mcp_transport() 保证
                raise MCPConnectionError(f"不支持的 MCP 传输：{self.transport}")

            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listed = await session.list_tools()
            self._tools = [
                {"name": t.name, "description": t.description or "", "input_schema": getattr(t, "inputSchema", {})}
                for t in listed.tools
            ]
            logger.info("MCP(%s) 已连接，tools=%d", self.transport, len(self._tools))
            if self._ready is not None:
                self._ready.set()
            if self._queue is None:
                return
            queue = self._queue
            while True:
                op, payload, fut = await queue.get()
                if op == "stop":
                    break
                if fut.done():
                    continue
                try:
                    if op == "list":
                        fut.set_result(self._tools)
                    else:
                        tool_name, arguments = payload
                        result = await session.call_tool(tool_name, arguments)
                        fut.set_result(_to_internal(tool_name, result))
                except Exception as exc:  # 单个工具失败不影响会话：交回调用方处理
                    if not fut.done():
                        fut.set_exception(exc)
        except BaseException as exc:  # noqa: BLE001 - 记录后由 start()/call 抛出
            self._error = exc
            logger.warning("MCP(%s) 会话异常：%s", self.transport, _brief(exc))
        finally:
            with contextlib.suppress(BaseException):
                await stack.aclose()
            if self._ready is not None:
                self._ready.set()
            if self._queue is not None:
                while not self._queue.empty():
                    _, _, fut = self._queue.get_nowait()
                    if not fut.done():
                        fut.set_exception(MCPConnectionError("MCP 会话已关闭"))

    # ---- 对外接口 ----
    async def list_tools(self) -> list[dict[str, Any]]:
        if self.connected and self._tools:
            return self._tools
        await self.start()
        if self._tools:
            return self._tools
        if self._queue is None:
            raise MCPConnectionError("MCP 会话未建立")
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self._queue.put(("list", None, fut))
        return await asyncio.wait_for(fut, timeout=config.MCP_CALL_TIMEOUT_S)

    async def call_tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.connected:
            await self.start()
        if self._queue is None:
            raise MCPConnectionError("MCP 会话未建立")
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self._queue.put(("call", (name, args or {}), fut))
        try:
            return await asyncio.wait_for(fut, timeout=config.MCP_CALL_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            raise MCPConnectionError(f"调用 {name} 超时（{config.MCP_CALL_TIMEOUT_S}s）") from exc
        except MCPConnectionError:
            raise
        except Exception as exc:
            raise MCPConnectionError(f"调用 {name} 失败：{_brief(exc)}") from exc


class InProcExecutor:
    """进程内直调：默认路径，也是 MCP 失败后的降级路径。"""

    transport = "inproc"

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(tools.call_tool, name, args)

    def consume_notice(self) -> str | None:
        return None

    @property
    def effective_transport(self) -> str:
        return "inproc"

    async def close(self) -> None:
        return None


class MCPExecutor:
    """走真实 MCP 协议；任何连接/协议异常都降级到 inproc，保证请求不失败。"""

    def __init__(self, transport: str) -> None:
        self.transport = transport
        self.runner = MCPToolRunner(transport)
        self._degraded = False
        self._notice: str | None = None

    @property
    def effective_transport(self) -> str:
        return "inproc" if self._degraded else self.transport

    def degrade(self, exc: BaseException | str) -> None:
        reason = exc if isinstance(exc, str) else _brief(exc)
        if not self._degraded:
            self._notice = f"MCP 传输（{self.transport}）不可用，已自动降级为进程内直调：{reason}"
            logger.warning(self._notice)
        self._degraded = True

    async def warmup(self) -> None:
        try:
            count = len(await self.runner.list_tools())
            logger.info("MCP(%s) 预热完成，可用工具 %d 个", self.transport, count)
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, asyncio.CancelledError):
                raise
            self.degrade(exc)
            await self.runner.close()

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._degraded:
            return await asyncio.to_thread(tools.call_tool, name, args)
        try:
            return await self.runner.call_tool(name, args)
        except BaseException as exc:  # noqa: BLE001 - 降级而不是让整个请求 500
            if isinstance(exc, asyncio.CancelledError):
                raise
            self.degrade(exc)
            await self.runner.close()
            return await asyncio.to_thread(tools.call_tool, name, args)

    def consume_notice(self) -> str | None:
        notice, self._notice = self._notice, None
        return notice

    async def close(self) -> None:
        await self.runner.close()


_Executor = InProcExecutor | MCPExecutor

_executor: _Executor | None = None
_lock: asyncio.Lock | None = None


def _get_lock() -> asyncio.Lock:
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


async def get_executor() -> _Executor:
    global _executor
    if _executor is not None:
        return _executor
    async with _get_lock():
        if _executor is None:
            transport = config.mcp_transport()
            _executor = MCPExecutor(transport) if transport in ("stdio", "http") else InProcExecutor()
            logger.info("工具执行层：%s", _executor.transport)
    return _executor


async def warmup() -> str:
    """非 inproc 模式预建连接，返回实际生效的传输方式。"""
    executor = await get_executor()
    if isinstance(executor, MCPExecutor):
        await executor.warmup()
    return executor.effective_transport


def current_transport() -> str:
    """当前实际生效的传输方式（健康检查用；未初始化时返回配置值）。"""
    if _executor is not None:
        return _executor.effective_transport
    transport = config.mcp_transport()
    return transport if transport in ("stdio", "http") else "inproc"


async def shutdown() -> None:
    global _executor
    executor, _executor = _executor, None
    if executor is not None:
        await executor.close()
