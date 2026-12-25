# -*- coding: utf-8 -*-
"""
企业制度智能问答系统 · FastAPI Web 服务
=====================================
基于 main_plus.py 的 IntegratedQASystem 封装：
  - REST      : 会话创建 / 历史查询 / 历史清除 / 非流式问答 / 制度类别列表 / 健康检查
  - WebSocket : 流式问答（FQA/RAG 自动路由） + 纯 LLM 流式对话

降级策略：
  启动时尝试导入项目真实依赖（main_plus.IntegratedQASystem），
  若 MySQL/Redis/向量库/LLM 任一不可用，自动切换为内置 MockIntegratedQASystem，
  保证前端可独立联调（接口契约完全一致）。

启动方式:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
  浏览器访问 http://127.0.0.1:8000/
"""

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path
from typing import AsyncGenerator, Optional, Tuple

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

# ================================================================
# 一、业务系统加载（真实优先，失败降级 Mock）
# ================================================================

BACKEND_MODE = "real"
_IMPORT_ERROR = ""

try:
    # 真实业务系统：与 main_plus.py 同目录部署时生效
    from main_plus import IntegratedQASystem  # noqa: F401
except Exception as exc:  # noqa: BLE001
    IntegratedQASystem = None
    BACKEND_MODE = "mock"
    _IMPORT_ERROR = repr(exc)


class MockIntegratedQASystem:
    """
    演示替身：与 IntegratedQASystem 公开方法签名完全一致。
      - query()                : FQA 命中一次性返回；未命中模拟 RAG 逐字流式输出
      - call_llm()             : 模拟纯 LLM 流式输出
      - 历史读写                 : 内存 dict 实现，保留最近 5 轮
    """

    FAQS = {
        "你好": "你好！我是企业制度智能助手（演示环境），可以问我员工手册、报销、考勤、IT规范等问题。",
        "报销": "【演示·FQA命中】报销流程：填写报销单 → 直属上级审批 → 财务审核 → 打款到工资卡。",
        "客服": "【演示·FQA命中】人工客服电话：400-000-0000（工作日 9:00-18:00）。",
    }

    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    # ---- 核心问答（生成器，与真实系统契约一致）----
    def query(self, query, source_filter=None, session_id=None):
        history = self._store.get(session_id, []) if session_id else []
        for key, ans in self.FAQS.items():
            if key in query:
                if session_id:
                    self._update_session_history(session_id, query, ans)
                yield ans, True
                return
        answer = (
            f"【演示·RAG路径】你问的是「{query}」。真实环境中将执行：意图识别 → 策略选择 → "
            f"BGE-M3 双路检索（制度类别过滤：{source_filter or '不限'}）→ Reranker → LLM 流式生成。"
            f"当前会话已记忆 {len(history)} 轮历史。"
        )
        collected = ""
        for ch in answer:
            collected += ch
            time.sleep(0.015)  # 模拟逐 token 输出（在独立线程中执行）
            yield ch, False
        if session_id:
            self._update_session_history(session_id, query, collected)
        yield "", True

    def call_llm(self, prompt):
        text = (f"【演示·纯LLM】已收到你的输入：「{prompt}」。"
                f"接入真实模型后，此处为大模型直答（不经过检索）。")
        for ch in text:
            time.sleep(0.015)
            yield ch

    # ---- 会话历史 ----
    def _get_session_history(self, session_id):
        return list(self._store.get(session_id, []))[-5:]

    def _update_session_history(self, session_id, question, answer):
        lst = self._store.setdefault(session_id, [])
        lst.append({"question": question, "answer": answer})
        self._store[session_id] = lst[-5:]
        return self._store[session_id]

    def _clear_session_history(self, session_id):
        self._store.pop(session_id, None)
        return True


# ================================================================
# 二、应用初始化
# ================================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# 制度类别列表：优先取项目 Config，失败时用默认制度类别
DEFAULT_SOURCES = [
    {"value": "handbook", "label": "员工手册"},
    {"value": "expense", "label": "费用报销"},
    {"value": "attendance", "label": "考勤管理"},
    {"value": "it_spec", "label": "IT与信息安全"},
]
try:
    from base import Config  # type: ignore
    VALID_SOURCES = [{"value": s, "label": s} for s in Config.VALID_SOURCES] or DEFAULT_SOURCES
except Exception:  # noqa: BLE001
    VALID_SOURCES = DEFAULT_SOURCES

qa_system = None  # 启动时初始化（真实系统加载模型较重）


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    global qa_system
    if BACKEND_MODE == "real":
        qa_system = await run_in_threadpool(IntegratedQASystem)
    else:
        qa_system = MockIntegratedQASystem()
    yield


app = FastAPI(
    title="企业制度智能问答系统 API",
    description="FQA(BM25) + RAG(向量检索+LLM) 双路问答，支持多轮记忆与流式输出",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 开发环境放开，生产请收敛到前端域名
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ================================================================
# 三、请求 / 响应模型
# ================================================================

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题")
    source_filter: Optional[str] = Field(None, description="制度类别过滤，如 handbook/expense；None 不限")
    session_id: Optional[str] = Field(None, description="会话ID；不传则单轮无记忆")
    mode: str = Field("qa", description="qa=智能问答(FQA/RAG) | llm=纯大模型")


class ChatResponse(BaseModel):
    answer: str
    source: str          # fqa | rag | llm
    session_id: str
    processing_time: float


class SessionResponse(BaseModel):
    session_id: str


class HistoryResponse(BaseModel):
    session_id: str
    history: list
    count: int


# ================================================================
# 四、工具：同步生成器 → 异步迭代器（线程桥接，避免阻塞事件循环）
# ================================================================

async def aiter_sync_gen(factory) -> AsyncGenerator[Tuple[str, bool], None]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _run():
        try:
            for item in factory():
                loop.call_soon_threadsafe(queue.put_nowait, ("item", item))
        except Exception as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    threading.Thread(target=_run, daemon=True).start()
    while True:
        kind, payload = await queue.get()
        if kind == "item":
            yield payload
        elif kind == "error":
            raise payload
        else:
            break


def _llm_gen_adapter(prompt: str):
    """把 call_llm（只 yield str）适配为 (chunk, is_complete) 协议"""
    for chunk in qa_system.call_llm(prompt):
        yield chunk, False
    yield "", True


# ================================================================
# 五、REST 接口
# ================================================================

@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(str(STATIC_DIR / "index5.html"))


@app.get("/api/health", tags=["系统"])
async def health():
    return {"status": "ok", "backend_mode": BACKEND_MODE, "import_error": _IMPORT_ERROR}


@app.get("/api/sources", tags=["系统"], summary="获取制度类别列表")
async def get_sources():
    return {"sources": VALID_SOURCES}


@app.post("/api/session", response_model=SessionResponse, tags=["会话"], summary="创建新会话")
async def create_session():
    return {"session_id": str(uuid.uuid4())}


@app.get("/api/history/{session_id}", response_model=HistoryResponse, tags=["会话"], summary="查询会话历史")
async def get_history(session_id: str):
    try:
        history = await run_in_threadpool(qa_system._get_session_history, session_id)
        return {"session_id": session_id, "history": history, "count": len(history)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {exc}")


@app.delete("/api/history/{session_id}", tags=["会话"], summary="清除会话历史")
async def clear_history(session_id: str):
    success = await run_in_threadpool(qa_system._clear_session_history, session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    raise HTTPException(status_code=500, detail="清除历史记录失败")


@app.post("/api/chat", response_model=ChatResponse, tags=["问答"], summary="非流式问答（一次性返回完整答案）")
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    start = time.time()
    try:
        if req.mode == "llm":
            factory = lambda: _llm_gen_adapter(req.query)  # noqa: E731
            source = "llm"
        else:
            factory = lambda: qa_system.query(req.query, req.source_filter, session_id)  # noqa: E731
            source = "rag"

        parts, first_complete = [], None
        async for chunk, is_complete in aiter_sync_gen(factory):
            if first_complete is None:
                first_complete = is_complete  # 首片即完成 → FQA 一次性答案
            if chunk:
                parts.append(chunk)
            if is_complete:
                break
        if req.mode == "qa" and first_complete:
            source = "fqa"
        return ChatResponse(
            answer="".join(parts),
            source=source,
            session_id=session_id,
            processing_time=round(time.time() - start, 4),
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"问答处理失败: {exc}")


# ================================================================
# 六、WebSocket 流式接口
# ================================================================

@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    """
    流式问答协议（JSON 文本帧）：

    客户端 → 服务端:
      {"query": "...", "source_filter": "ai|null", "session_id": "uuid|null", "mode": "qa|llm"}

    服务端 → 客户端:
      {"type": "start",  "session_id": "...", "mode": "..."}
      {"type": "chunk",  "content": "..."}            # 0..N 次
      {"type": "done",   "source": "fqa|rag|llm", "processing_time": 1.23, "answer": "完整答案"}
      {"type": "error",  "message": "..."}
    """
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
                query = (data.get("query") or "").strip()
                if not query:
                    raise ValueError("query 不能为空")
                mode = data.get("mode", "qa")
                source_filter = data.get("source_filter") or None
                session_id = data.get("session_id") or str(uuid.uuid4())
            except (json.JSONDecodeError, ValueError) as exc:
                await websocket.send_json({"type": "error", "message": f"请求格式错误: {exc}"})
                continue

            await websocket.send_json({"type": "start", "session_id": session_id, "mode": mode})
            start = time.time()
            collected = []

            try:
                if mode == "llm":
                    factory = lambda: _llm_gen_adapter(query)  # noqa: E731
                    source = "llm"
                else:
                    factory = lambda: qa_system.query(query, source_filter, session_id)  # noqa: E731
                    source = "rag"

                first_complete = None
                async for chunk, is_complete in aiter_sync_gen(factory):
                    if first_complete is None:
                        first_complete = is_complete
                    if chunk:
                        collected.append(chunk)
                        await websocket.send_json({"type": "chunk", "content": chunk})
                    if is_complete:
                        break

                if mode == "qa" and first_complete:
                    source = "fqa"

                await websocket.send_json({
                    "type": "done",
                    "source": source,
                    "processing_time": round(time.time() - start, 4),
                    "answer": "".join(collected),
                    "session_id": session_id,
                })
            except Exception as exc:  # noqa: BLE001
                await websocket.send_json({"type": "error", "message": f"生成失败: {exc}"})

    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass


# ================================================================
# 七、本地启动入口
# ================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main_bak:app", host="0.0.0.0", port=8000, reload=True)
