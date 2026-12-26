"""FastAPI + SSE 网关：给前端提供 4 个接口。

接口契约（前端按此对接，字段名固定）：
  GET  /api/health   -> {"ok": true, "planner": "llm"|"offline"}
  GET  /api/tools    -> {"tools": [{name, description, kind, params[]}]}
  POST /api/chat     -> text/event-stream（status/plan/tool_call/tool_result/approval_required/final/error）
  POST /api/approve  -> {"ok": true}
  POST /api/reset    -> {"ok": true}
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import config, mcp_client, planner, store, tools

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mcp_agent.api")

app = FastAPI(
    title="CompanyPolicyRAG - MCP Agent API",
    description="MCP 工具调度 Agent：制度检索 / 人事查询 / 单据审核 / 写操作人工确认",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_planner = None


def get_planner():
    global _planner
    if _planner is None:
        _planner = planner.get_planner()
        logger.info("planner 初始化：mode=%s", _planner.mode)
    return _planner


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", description="会话 ID，前端自行生成")
    message: str = Field(..., description="用户消息")


class ApproveRequest(BaseModel):
    session_id: str = "default"
    call_id: str
    approved: bool = True
    note: str = ""


class ResetRequest(BaseModel):
    session_id: str = "default"


@app.on_event("startup")
async def _startup() -> None:
    store.ensure_db()
    logger.info("SQLite 初始化完成：%s", store.stats())
    transport = await mcp_client.warmup()
    logger.info("工具执行层已就绪：transport=%s", transport)
    get_planner()


@app.on_event("shutdown")
async def _shutdown() -> None:
    await mcp_client.shutdown()
    logger.info("MCP 客户端已关闭")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "planner": config.planner_mode(), "transport": mcp_client.current_transport()}


@app.get("/api/tools")
async def list_tools() -> dict[str, Any]:
    items = []
    for spec in tools.TOOL_SPECS:
        items.append(
            {
                "name": spec["name"],
                "description": spec["description"],
                "kind": spec["kind"],
                "title": spec.get("title", ""),
                "params": [
                    {
                        "name": p["name"],
                        "type": p["type"],
                        "required": bool(p.get("required")),
                        "description": p["description"],
                        "default": p.get("default") if not p.get("required") else None,
                    }
                    for p in spec["params"]
                ],
            }
        )
    return {"tools": items}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    if not (req.message or "").strip():
        return JSONResponse({"ok": False, "error": "message 不能为空"}, status_code=400)

    engine = get_planner()

    async def event_stream() -> AsyncIterator[str]:
        # planner 在独立 task 里跑，主循环负责推送事件并每 15 秒发一次心跳，
        # 这样等待人工确认（可能几分钟）期间连接不会被代理/浏览器判为空闲。
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def pump() -> None:
            try:
                async for event in engine.stream(req.session_id, req.message.strip()):
                    await queue.put(event)
            except Exception as exc:  # 兜底：任何异常都以 error 事件告知前端
                logger.exception("chat 流异常")
                await queue.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                await queue.put(None)

        task = asyncio.create_task(pump())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if await request.is_disconnected():
                    logger.info("客户端断开，停止会话 %s 的流", req.session_id)
                    return
        finally:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/approve")
async def approve(req: ApproveRequest) -> dict[str, Any]:
    found = planner.get_sessions().approve(req.session_id, req.call_id, req.approved, req.note)
    logger.info("approve session=%s call=%s approved=%s found=%s", req.session_id, req.call_id, req.approved, found)
    return {"ok": found}


@app.post("/api/reset")
async def reset(req: ResetRequest) -> dict[str, Any]:
    planner.get_sessions().reset(req.session_id)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT, log_level="info")
