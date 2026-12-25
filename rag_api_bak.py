"""
rag_api_bak.py - 智能问答系统 API 服务

本模块基于 FastAPI 框架实现一个集 MySQL FAQ、BM25 检索、RAG 流式生成于一体的
智能问答系统后端 API 服务。支持：
  - HTTP REST 接口（非流式查询、会话管理、历史记录）
  - WebSocket 接口（流式问答输出）
  - 静态文件服务（前端页面托管）
  - 日常问候语模板快速匹配（无需走 RAG 流程）

作者：制度问答项目组
版本：v1.0
"""

import os          # 文件系统操作，用于创建目录等
import re          # 正则表达式，用于问候语模式匹配
import json        # JSON 序列化/反序列化，WebSocket 通信数据解析
import time        # 计时，用于记录请求处理耗时
import uuid        # 生成唯一会话标识符
import asyncio     # 异步支持，用于 WebSocket 流式输出的速率控制

from typing import Optional  # 可选类型注解

from pydantic import BaseModel  # 数据验证模型，用于请求/响应的结构化定义

from starlette.websockets import WebSocketDisconnect  # WebSocket 断开连接异常

# ---------- FastAPI 框架相关导入 ----------
from fastapi.staticfiles import StaticFiles        # 静态文件服务（托管前端 HTML/CSS/JS）
from fastapi.middleware.cors import CORSMiddleware # 跨域资源共享中间件
from fastapi.responses import FileResponse         # 文件响应（用于返回前端页面）
from fastapi import FastAPI, WebSocket, HTTPException  # 核心组件：应用、WebSocket、HTTP异常

# ---------- 项目内部模块导入 ----------
from base import Config                    # 全局配置（数据库连接、有效制度类别列表等）
from main_plus import IntegratedQASystem   # 集成问答系统核心类（封装 BM25 + RAG + MySQL FAQ）


# =============================================================================
# 一、FastAPI 应用实例创建与基础配置
# =============================================================================

# 创建 FastAPI 应用实例，设置 API 文档标题和描述
app = FastAPI(
    title="问答系统API",
    description="集成MySQL和RAG的智能问答系统"
)

# 配置 CORS 跨域中间件，允许前端（如浏览器中的 JS）跨域访问本 API
# 生产环境建议将 allow_origins 限制为具体域名，而非 "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # 允许所有来源域名发起请求
    allow_credentials=True,    # 允许携带 Cookie 和 Authorization 头
    allow_methods=["*"],       # 允许所有 HTTP 方法（GET/POST/PUT/DELETE 等）
    allow_headers=["*"],       # 允许所有自定义请求头
)

# 创建静态文件目录（如果不存在则新建），用于存放前端 index.html 等资源
os.makedirs("./static", exist_ok=True)


# =============================================================================
# 二、全局问答系统实例初始化
# =============================================================================

# 实例化集成问答系统（内部会初始化 MySQL 连接池、BM25 搜索引擎、RAG 管道等）
qa_system = IntegratedQASystem()


# =============================================================================
# 三、日常问候语模式匹配配置
# =============================================================================

# 预定义常见问候语的「正则模式 + 模板回复」列表
# 命中后直接返回固定回复，无需走 BM25/RAG 检索流程，提升响应速度
GREETING_PATTERNS = [
    {
        "pattern": r"^(你好|您好|hi|hello)",
        "response": "你好！我是企业制度智能助手，专注于回答公司规章制度相关的问题，很高兴为你服务！"
    },
    {
        "pattern": r"^(你是谁|您是谁|你叫什么|你的名字|who are you)",
        "response": "我是企业制度问答助手，致力于提供员工手册、报销、考勤、IT规范等制度相关的解答！"
    },
    {
        "pattern": r"^(在吗|在不在|有人吗)",
        "response": "我在！我是企业制度智能助手，随时为你解答问题！"
    },
    {
        "pattern": r"^(干嘛呢|你在干嘛|做什么)",
        "response": "我正在待命，随时为你解答 IT 学习相关的问题！有什么我可以帮你的？"
    }
]


# =============================================================================
# 四、Pydantic 数据模型定义（用于请求体验证与响应结构约束）
# =============================================================================

class QueryRequest(BaseModel):
    """
    非流式查询接口 POST /api/query 的请求体模型

    Attributes:
        query:        用户输入的查询文本（必填）
        source_filter: 可选的制度类别/来源过滤条件，如 "java"、"python"
        session_id:   可选的会话 ID，用于关联多轮对话上下文
    """
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    """
    查询接口的标准响应体模型

    Attributes:
        answer:          问答系统返回的答案文本
        is_streaming:    是否建议前端切换为 WebSocket 流式接口
        session_id:      本次会话的唯一标识
        processing_time: 服务端处理耗时（秒）
    """
    answer: str
    is_streaming: bool
    session_id: str
    processing_time: float


# =============================================================================
# 五、静态文件服务挂载与根路由
# =============================================================================

# 将 ./static 目录挂载到 /static 路径，前端可通过 http://host:8000/static/xxx 访问资源
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def read_root():
    """
    根路径 GET /
    访问 http://host:8000/ 时自动返回前端主页 index.html
    """
    return FileResponse("static/index.html")


# =============================================================================
# 六、会话管理 REST 接口
# =============================================================================

@app.post("/api/create_session")
async def create_session():
    """
    创建新会话  POST /api/create_session

    功能：生成一个全局唯一的 UUID 作为 session_id，前端在开始对话前调用此接口。

    Returns:
        {"session_id": "<uuid字符串>"}
    """
    session_id = str(uuid.uuid4())
    return {"session_id": session_id}


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """
    查询历史消息  GET /api/history/{session_id}

    功能：根据 session_id 从存储（MySQL/Redis）中拉取该会话的全部对话记录。

    Path Params:
        session_id: 会话唯一标识

    Returns:
        {"session_id": "<uuid>", "history": [{"role": "user/assistant", "content": "..."}, ...]}

    Raises:
        HTTPException 500: 获取历史失败时抛出
    """
    try:
        # 调用问答系统内部方法获取指定会话的对话历史列表
        history = qa_system._get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    """
    清除历史消息  DELETE /api/history/{session_id}

    功能：删除指定 session_id 下所有对话记录（如用户点击「清空对话」按钮时调用）。

    Path Params:
        session_id: 会话唯一标识

    Returns:
        {"status": "success", "message": "历史记录已清除"}

    Raises:
        HTTPException 500: 清除失败时抛出
    """
    success = qa_system._clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    else:
        raise HTTPException(status_code=500, detail="清除历史记录失败")


# =============================================================================
# 七、问候语匹配辅助函数
# =============================================================================

def check_greeting(query: str) -> Optional[str]:
    """
    检查用户输入是否匹配预设的日常问候语模式。

    Args:
        query: 用户输入的原始文本

    Returns:
        匹配成功时返回预设的模板回复字符串；未匹配则返回 None。
        调用方据此决定是走「模板直接回复」还是「BM25/RAG 检索」流程。
    """
    query_text = query.strip()  # 去除首尾空白字符（含可能的 "#" 等前缀标记）
    for pattern_info in GREETING_PATTERNS:
        # 使用 re.IGNORECASE 忽略大小写进行正则匹配
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            return pattern_info["response"]
    return None


# =============================================================================
# 八、非流式查询接口（HTTP POST，基于 BM25 + MySQL FAQ 检索）
# =============================================================================

@app.post("/api/query")
async def query(request: QueryRequest):
    """
    非流式查询  POST /api/query

    业务流程：
        1. 优先匹配日常问候语 → 直接返回模板回复（零延迟）
        2. 未匹配问候语 → 执行 BM25 检索
           a. 若检索置信度 >= threshold(0.85) → 直接返回 MySQL FAQ 答案
           b. 若检索置信度 < threshold → 标记 is_streaming=True，提示前端改用 WebSocket

    Args:
        request: QueryRequest 模型，包含 query / source_filter / session_id

    Returns:
        dict: 包含 answer、is_streaming、session_id、processing_time
    """
    start_time = time.time()  # 记录请求到达时间，用于计算处理耗时

    # 如果请求未携带 session_id，则自动生成一个新的会话标识
    session_id = request.session_id or str(uuid.uuid4())

    # ---------- 第 1 步：问候语快速匹配 ----------
    greeting_response = check_greeting(request.query)
    if greeting_response:
        # 命中问候模式，直接返回模板回复，无需进入检索流程
        return {
            "answer": greeting_response,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }

    # ---------- 第 2 步：BM25 关键词检索 ----------
    # threshold=0.85: 检索匹配分数高于此阈值则认为命中 MySQL FAQ 库中的标准答案
    answer, need_rag = qa_system.bm25_search.search(
        request.query, threshold=0.85)

    if need_rag:
        # BM25 未命中或分数不足，需要走 RAG（向量检索 + LLM 生成）流程
        # 由于 RAG 是流式输出，提示前端切换到 WebSocket 接口
        return {
            "answer": "请使用WebSocket接口获取流式响应",
            "is_streaming": True,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }

    # BM25 命中 MySQL FAQ，直接返回标准答案
    return {
        "answer": answer,
        "is_streaming": False,
        "session_id": session_id,
        "processing_time": time.time() - start_time
    }


# =============================================================================
# 九、流式查询接口（WebSocket，支持 RAG 逐 token 推送）
# =============================================================================

@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    流式查询  WebSocket /api/stream

    通信协议（JSON 消息格式）：
        客户端发送：{"query": "...", "source_filter": "...", "session_id": "..."}
        服务端发送：
            {"type": "start", "session_id": "..."}
            {"type": "token", "token": "...", "session_id": "..."}   × N 次
            {"type": "end", "session_id": "...", "is_complete": true, "processing_time": ...}
            或 {"type": "error", "error": "..."}

    业务流程：
        1. 接收 JSON 消息并解析参数
        2. 问候语匹配 → 直接推送模板回复
        3. 未匹配 → 调用 qa_system.query() 生成器逐 token 推送
        4. 生成完毕 → 推送 end 信号

    连接管理：
        - 进入 while True 循环持续监听消息（支持多轮对话复用同一连接）
        - 客户端断开时触发 WebSocketDisconnect 异常
        - finally 块确保连接被正确关闭
    """
    await websocket.accept()  # 完成 WebSocket 握手，建立双向连接

    try:
        # 持续监听客户端消息，支持同一连接上的多轮问答
        while True:
            # 阻塞等待并接收客户端发送的文本消息
            data = await websocket.receive_text()
            request_data = json.loads(data)  # 将 JSON 字符串解析为 Python 字典

            # 提取查询参数（session_id 缺省时自动生成）
            query = request_data.get("query")
            source_filter = request_data.get("source_filter")
            session_id = request_data.get(
                "session_id", str(uuid.uuid4()))

            start_time = time.time()  # 记录本次查询的处理起始时间

            # 向客户端推送「流式响应开始」信号，前端据此展示加载状态
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.send_json({
                    "type": "start",
                    "session_id": session_id
                })

            # ---------- 问候语快速通道 ----------
            greeting_response = check_greeting(query)
            if greeting_response:
                if websocket.client_state == websocket.client_state.CONNECTED:
                    # 一次性推送完整问候回复
                    await websocket.send_json({
                        "type": "token",
                        "token": greeting_response,
                        "session_id": session_id
                    })
                    # 推送结束标志，本轮问答完成
                    await websocket.send_json({
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time
                    })
                # 问候回复处理完毕后退出当前 while 循环（不再继续接收该连接的消息）
                break

            # ---------- RAG 流式生成通道 ----------
            # qa_system.query() 返回一个生成器，每次 yield 一个 (token, is_complete) 元组
            collected_answer = ""  # 累积所有 token，用于判断最终是否有有效内容
            for token, is_complete in qa_system.query(
                    query, source_filter=source_filter, session_id=session_id):

                collected_answer += token  # 逐步拼接完整答案

                # 特殊情况：生成器结束但未产生任何 token（如查询失败、无结果）
                if is_complete and not collected_answer:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break

                # 正常情况：逐 token 推送给前端（实现打字机效果）
                if token and websocket.client_state == websocket.client_state.CONNECTED:
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })

                # 生成器标记本轮结束，推送 end 信号
                if is_complete:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break

                # 短暂休眠控制推送速率，模拟「打字」节奏，避免前端渲染压力
                await asyncio.sleep(0.01)

    # ---------- 异常处理 ----------
    except WebSocketDisconnect as e:
        # 客户端主动断开连接（正常关闭、页面刷新等）
        print(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    except Exception as e:
        # 服务端内部错误（如 LLM 调用失败、数据库异常等）
        print(f"WebSocket error: {str(e)}")
        if websocket.client_state == websocket.client_state.CONNECTED:
            # 尝试向客户端推送错误信息
            await websocket.send_json({
                "type": "error",
                "error": str(e)
            })
    finally:
        # 无论正常结束还是异常，都确保关闭 WebSocket 连接以释放资源
        try:
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.close()
        except Exception as e:
            print(f"Error closing WebSocket: {str(e)}")


# =============================================================================
# 十、辅助信息接口
# =============================================================================

@app.get("/health")
async def health_check():
    """
    健康检查  GET /health

    用于负载均衡器、监控平台或前端轮询检测服务是否存活。
    返回固定 JSON: {"status": "healthy"}
    """
    return {"status": "healthy"}


@app.get("/api/sources")
async def get_sources():
    """
    获取有效制度类别列表  GET /api/sources

    前端下拉框「选择制度类别」数据源，从全局 Config 中读取合法的制度类别标识。

    Returns:
        {"sources": ["java", "python", "frontend", ...]}
    """
    return {"sources": Config.VALID_SOURCES}


# =============================================================================
# 十一、服务启动入口
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    # 使用 uvicorn 启动 ASGI 服务器
    # host="0.0.0.0"：监听所有网络接口（容器化部署需要）
    # port=8000：默认 API 服务端口
    # reload=False：生产环境关闭热重载
    # workers=1：单工作进程（避免多进程下 qa_system 全局状态不一致）
    uvicorn.run("rag_api:app", host="0.0.0.0", port=8000, reload=False, workers=1)