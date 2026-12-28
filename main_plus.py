# ============================================================
# 模块名称: main_plus.py
# 功能描述: 集成问答系统主入口，整合 FQA（FAQ问答）和 RAG（检索增强生成）
#           两大子系统，支持多轮对话记忆、流式输出、制度类别过滤等能力。
# 架构说明:
#   - FQA 路径: 基于 MySQL + BM25 算法在预定义问答库中精确匹配，返回标准答案。
#   - RAG 路径: 当 FQA 无法给出可靠答案时，回退到 RAG 系统，通过向量检索
#               知识库 + 大语言模型生成答案。
#   - 会话管理: 使用 MySQL 存储对话历史（最多保留最近 5 轮），Redis 缓存答案。
#   - 流式输出: 使用 generator (yield) 实现逐块输出，适用于终端和 FastAPI 场景。
# 依赖组件:
#   - mysql_qa.core_search.Bm25SoftmaxSearch  → BM25 搜索 + MySQL/Redis 客户端
#   - rag_qa.core.vector_store.VectorStore     → 向量数据库检索
#   - rag_qa.core.rag_system.RAGSystem        → RAG 检索 + LLM 生成一体化
#   - rag_qa.core.llm_provider.get_llm         → 大语言模型实例工厂
#   - base (logger, Config)                    → 日志工具 & 全局配置
# ============================================================

import time  # 用于记录查询处理耗时，便于性能监控
import traceback  # 用于异常堆栈追踪（当前未直接使用，预留调试用途）
import uuid  # 导入 UUID 库，生成唯一会话 ID，确保不同用户/会话之间隔离

# ---------------------------------------------------------------
# 导入 MySQL QA 核心搜索模块
# Bm25SoftmaxSearch: 封装了 BM25 算法 + Softmax 概率映射，
#   用于在 FAQ 预定义问答库中检索最匹配的答案，
#   同时内部持有 MySQL 客户端和 Redis 客户端引用。
# ---------------------------------------------------------------
from mysql_qa.core_search import Bm25SoftmaxSearch

# ---------------------------------------------------------------
# 导入向量存储模块，用于 RAG 系统中的文档向量化检索
# VectorStore: 封装向量数据库操作（如 Milvus / ChromaDB 等），
#   支持相似度搜索，为 RAG 提供知识召回能力。
# ---------------------------------------------------------------
from rag_qa.core.vector_store import VectorStore

# ---------------------------------------------------------------
# 导入新版 RAG 系统核心模块
# RAGSystem: 整合了「向量检索 → 上下文拼接 → LLM 生成」的完整 RAG 链路，
#   提供 generate_answer_withhistory 方法，支持携带对话历史生成答案。
# ---------------------------------------------------------------
from rag_qa.core.rag_system import RAGSystem

# ---------------------------------------------------------------
# 导入 LLM 提供者工厂函数
# get_llm(): 根据配置返回可用的大语言模型实例（如 Ollama / vLLM 等），
#   支持 stream() 流式推理接口。
# ---------------------------------------------------------------
from rag_qa.core.llm_provider import get_llm

# ---------------------------------------------------------------
# 导入基础工具模块
# logger: 统一日志记录器，输出到控制台和/或日志文件
# Config: 全局配置对象，包含 VALID_SOURCES（有效制度类别列表）等参数
# ---------------------------------------------------------------
from base import logger, Config


class IntegratedQASystem:
    """
    集成问答系统 —— 核心业务类

    职责:
      1. 整合 FQA（基于 BM25 的 FAQ 精确问答）和 RAG（向量检索 + LLM 生成）两套问答引擎。
      2. 管理多轮对话的会话历史（MySQL 持久化，最多保留最近 5 轮）。
      3. 提供统一的 query() 入口方法，内部自动判断走 FQA 还是 RAG 路径。
      4. 支持流式输出答案（generator），适配终端交互和 Web API（如 FastAPI）两种场景。

    设计要点:
      - query() 方法使用 yield 返回 (chunk, is_complete) 元组：
          · chunk:      当前输出片段（FQA 为完整答案，RAG 为逐 token 片段）
          · is_complete: 标记当前片段是否为本次回答的最后一块
      - 会话 ID (session_id) 为可选参数，不传则不记录历史（适用于单轮问答场景）。
      - 所有 MySQL 操作前均调用 check_and_reconnect() 防止长连接超时断开。
    """

    def __init__(self):
        """
        初始化集成问答系统的所有核心组件。

        各组件作用:
          - bm25_search:   FQA 搜索引擎，在预定义 FAQ 库中做 BM25 + Softmax 匹配。
          - mysql_client:  MySQL 连接管理器，用于读写会话历史表 (conversations)。
          - redis_client:  Redis 缓存客户端，用于缓存高频问答对以加速响应。
          - vector_store:  向量数据库操作对象，供 RAG 系统检索知识库。
          - rag_system:    RAG 系统核心，完成「检索 → 拼接 → 生成」全流程。
          - llm:           大语言模型实例，用于 RAG 的答案生成（流式）。
        """

        # ---- FQA 子系统初始化 ----
        # 创建 BM25+Softmax 搜索对象（内部自动建立 MySQL 和 Redis 连接）
        self.bm25_search = Bm25SoftmaxSearch()
        # 复用 Bm25SoftmaxSearch 内部的 MySQL 客户端，避免重复建连
        self.mysql_client = self.bm25_search.mysql_client
        # 复用 Bm25SoftmaxSearch 内部的 Redis 客户端，用于答案缓存
        self.redis_client = self.bm25_search.redis_client

        # ---- RAG 子系统初始化 ----
        # 创建向量存储对象（连接向量数据库，如 Milvus / FAISS 等）
        self.vector_store = VectorStore()
        # 创建 RAG 系统实例（内部封装了向量检索 + LLM 生成的完整流程）
        self.rag_system = RAGSystem()
        # 获取大语言模型实例（由 llm_provider 工厂根据配置创建）
        self.llm = get_llm()
        self._init_conversation_table()

    def _init_conversation_table(self):
        """
        初始化 MySQL 中的 conversations 表，用于持久化存储多轮对话历史。

        表结构设计:
          - id (int, 自增主键):  每条对话记录的唯一标识
          - session_id (varchar): 会话 ID（UUID v4，36 字符），用于隔离不同用户/会话
          - question (text):      用户提出的问题
          - answer (text):        系统返回的答案
          - timestamp (datetime): 记录写入时间，用于排序和清理旧记录
          - idx_session_id:       session_id 上的索引，加速按会话查询

        注意: 使用 IF NOT EXISTS 保证幂等性，重复调用不会报错。
        引擎选择 InnoDB 以支持事务和行级锁。
        """
        # 检测连接是否有效，若超时断开则自动重连
        self.mysql_client.check_and_reconnect()
        try:
            # 构造建表 SQL：包含自增主键、会话 ID、问答内容、时间戳及索引
            create_table_sql = """
                create table if not exists company_conversations(
                    id int auto_increment primary key,
                    session_id varchar(36) not null,
                    question text not null,
                    answer text not null,
                    timestamp datetime not null,
                    index idx_session_id (session_id)
                ) engine=InnoDB
                """
            # 执行建表语句（使用参数化查询防 SQL 注入，此处为静态 DDL 无需参数）
            self.mysql_client.cur.execute(create_table_sql)
            # DDL 语句在 MySQL 中自动提交，但显式 commit 确保事务一致性
            self.mysql_client.conn.commit()
            logger.info('对话历史表创建成功')
        except Exception:
            # 记录异常堆栈并向上抛出，阻止系统在表缺失的情况下继续运行
            logger.exception('对话历史表创建失败')
            raise

    def call_llm(self, prompt):
        """
        直接调用 LLM 生成答案，支持流式输出（generator）。

        本方法为独立的 LLM 调用接口，当前主要用于：
          - 开发调试：绕过 FQA/RAG 链路，直接测试 LLM 能力
          - 后续扩展：可作为 FastAPI 端点，为前端提供纯 LLM 对话能力

        参数:
            prompt (str): 发送给 LLM 的用户提示词（含上下文/指令）

        返回:
            generator[str]: 逐 token 产出 LLM 回复的文本片段

        异常处理:
            捕获所有异常后以文本形式 yield 错误信息，保证调用方不会因异常中断。
        """
        try:
            # 构造 OpenAI 风格的消息列表
            # system 角色设定模型行为；user 角色携带实际提问内容
            messages = [
                {'role': 'system', 'content': '你是一个有用的助手'},
                {"role": "user", "content": prompt},  # 用户输入的提示词
            ]
            # 以流式方式调用 LLM，逐 chunk 产出回复内容
            # stream() 返回可迭代对象，每个元素为含 .content 属性的 chunk 对象
            for chunk in self.llm.stream(messages):
                yield chunk.content

        except Exception as e:
            # 记录 LLM 调用异常（如网络超时、模型加载失败等）
            logger.exception('调用LLM生成答案时出错')
            # 将错误信息作为文本片段 yield 出去，保证流式输出不中断
            yield f'错误：llm调用失败 {e}'

    def _get_session_history(self, session_id):
        """
        从 MySQL 获取指定会话的最近 5 轮对话历史。

        查询逻辑:
          - 按 timestamp 降序取最新 5 条记录（即最近的 5 轮）
          - 结果反转为时间升序（最早 → 最晚），方便 LLM 按对话顺序理解上下文

        参数:
            session_id (str): 目标会话的唯一标识（UUID）

        返回:
            list[dict]: 形如 [{'question': ..., 'answer': ...}, ...] 的列表，
                        按时间从旧到新排列（最多 5 个元素）。
                        查询失败时返回空列表 []（优雅降级，不阻断主流程）。

        注意:
          - 返回顺序为 [Q1, Q2, Q3, Q4, Q5]（Q1 最早，Q5 最新）
          - 调用前需确保 session_id 不为 None（由调用方 query() 判断）
        """
        # 检测 MySQL 连接有效性，超时则自动重连
        self.mysql_client.check_and_reconnect()
        try:
            # 查询该会话最近 5 条对话记录，按时间戳降序排列
            # 使用参数化查询 (%s) 防止 SQL 注入
            self.mysql_client.cur.execute(
                "select question, answer from company_conversations "
                "where session_id = %s "
                "order by timestamp desc limit 5",
                (session_id,)
            )

            # 将数据库行元组转换为字典列表，便于后续传递和展示
            # 此时顺序为时间降序: [Q5, Q4, Q3, Q2, Q1]
            history = [
                {'question': row[0], 'answer': row[1]}
                for row in self.mysql_client.cur.fetchall()
            ]
            # 反转为时间升序: [Q1, Q2, Q3, Q4, Q5]
            # LLM 需要按对话发生的先后顺序理解上下文
            return history[::-1]

        except Exception:
            # 查询失败时返回空列表，保证上层 query() 流程不中断
            logger.exception('获取会话历史时出错')
            return []

    def _update_session_history(
            self,
            session_id: str,
            question: str,
            answer: str) -> list:
        """
        将最新一轮问答写入 MySQL，并清理超出 5 轮的旧记录。

        操作流程（同一事务内）:
          1. INSERT  → 插入当前轮问答记录
          2. SELECT  → 立即读取最新 5 轮历史（同一连接未 commit 的数据可见）
          3. DELETE  → 删除该 session 中超出 5 轮的旧记录
          4. COMMIT  → 一次性提交所有变更，保证原子性

        事务说明:
          同一个 MySQL 连接（同一事务）内，自己写入的数据自己一定能读到，
          无需提前 commit。commit 是将变更「存档」对其他连接可见。

        参数:
            session_id (str): 会话唯一标识
            question   (str): 用户本轮提问
            answer     (str): 系统本轮回答

        返回:
            list[dict]: 更新后的最近 5 轮对话历史（时间升序）

        异常处理:
            任何步骤失败均回滚整个事务，防止数据不一致（如只插入未删除旧记录）。
        """
        # 确保 MySQL 连接可用
        self.mysql_client.check_and_reconnect()
        try:
            # ---- 步骤 1: 插入新的对话记录 ----
            # timestamp 使用数据库端 now() 生成，避免应用服务器与数据库时钟不一致
            self.mysql_client.cur.execute("""
                    insert into company_conversations (
                        session_id, question,
                        answer, timestamp
                    )
                    values (%s, %s, %s, now())
                """, (session_id, question, answer))

            # ---- 步骤 2: 读取更新后的最近 5 轮历史 ----
            # 注意：虽然尚未 commit，但同一连接内可立即读到刚插入的数据
            history = self._get_session_history(session_id)

            # ---- 步骤 3: 删除超出 5 轮的旧记录 ----
            # 策略：找出该 session 按时间降序的前 5 条 id，删除不在此范围内的其余记录
            # MySQL 不允许 DELETE 中直接子查询引用同一张表，故用派生表 (sub) 绕过限制
            self.mysql_client.cur.execute("""
                    delete from company_conversations
                    where session_id = %s and id not in (
                        select id from (
                            select id
                            from company_conversations
                            where session_id = %s
                            order by timestamp desc
                            limit %s
                        ) as sub
                    )
                """, (session_id, session_id, 5))

            # ---- 步骤 4: 一次性提交 INSERT + DELETE ----
            # 保证「插入新记录」和「清理旧记录」要么同时生效，要么同时回滚
            self.mysql_client.conn.commit()
            logger.info(f'会话{session_id} 历史更新成功')
            # 返回最新的 5 轮对话历史，供调用方使用
            return history

        except Exception:
            logger.exception(f'会话{session_id} 历史更新失败')
            # 回滚未提交的事务，防止部分写入导致数据不一致
            self.mysql_client.conn.rollback()
            raise  # 向上抛出异常，由调用方（query）决定后续处理策略

    def _clear_session_history(self, session_id: str) -> bool:
        """
        清除指定会话的所有对话历史记录。

        适用场景:
          - 用户主动要求「重置对话」
          - 会话结束后的清理操作

        参数:
            session_id (str): 要清除的会话唯一标识

        返回:
            bool: True 表示清除成功，False 表示清除失败（不抛异常，便于上层处理）
        """
        # 确保连接可用
        self.mysql_client.check_and_reconnect()
        try:
            # 删除该 session_id 下的所有对话记录（不限数量，全量清除）
            self.mysql_client.cur.execute(
                "delete from company_conversations "
                "where session_id = %s",
                (session_id,)
            )
            # 提交删除操作
            self.mysql_client.conn.commit()
            logger.info(f'会话{session_id} 历史清除成功')
            return True  # 清除成功
        except Exception:
            # 清除失败时记录日志但不抛异常，返回 False 让上层自行决策
            logger.exception(f'会话{session_id} 历史清除失败')
            # self.mysql_client.conn.rollback()
            return False  # 清除失败

    def query(
            self, query, source_filter=None, session_id=None):
        """
        【核心入口方法】集成系统统一查询接口。

        内部流程:
          1. 记录查询起始时间，用于性能监控
          2. 获取该会话的历史对话（如有 session_id）
          3. 先尝试 FQA（BM25）精确匹配：
             - 若命中（need_rag=False）→ 直接返回标准答案，一次性输出
             - 若未命中（need_rag=True）→ 回退到 RAG 系统
          4. RAG 路径：逐 chunk 流式输出答案，结束后缓存 + 更新历史
          5. 无论哪条路径，均更新会话历史（如果提供了 session_id）

        参数:
            query         (str):  用户输入的查询问题
            source_filter (str | None):
                                  制度类别过滤条件（如 'math', 'physics'），
                                  仅对 RAG 路径生效；None 表示不限制度类别
            session_id    (str | None):
                                  会话 ID，用于多轮对话记忆；
                                  None 时跳过历史读写（纯单轮问答）

        返回:
            generator[tuple[str, bool]]:
              - 第一个元素 (chunk): 当前输出文本片段
              - 第二个元素 (is_complete):
                  · True  → 本次回答已完成（FQA 一次性返回，或 RAG 最后标记）
                  · False → 还有后续片段（RAG 流式中间块）

        设计注意:
          - 本方法内只能使用 yield，不能使用 return（Python generator 限制）
          - FQA 路径 yield 一次完整答案；RAG 路径 yield 多次片段 + 最后一次空字符串标记结束
        """
        # ---- 阶段 0: 记录处理起始时间 ----
        start_time = time.time()
        logger.info(f'用户查询: {query}，'
                    f'制度类别过滤条件: {source_filter}，'
                    f'会话ID: {session_id}')

        # ---- 阶段 1: 获取会话历史 ----
        # 如果有 session_id，从 MySQL 查询最近 5 轮对话；否则返回空列表
        # 空列表表示无上下文（单轮问答场景）
        session_history = self._get_session_history(session_id) \
            if session_id else []

        # ---- 阶段 2: FQA 搜索（BM25 + Softmax）----
        # 在预定义的 FAQ 问答库中检索最匹配的标准答案
        # 返回值: answer - 匹配到的答案文本；need_rag - 是否需要回退到 RAG
        answer, need_rag = self.bm25_search.search(query)

        if not need_rag:
            # ========== FQA 路径：命中预定义答案，直接返回 ==========
            logger.info(f'FQA系统答案长度：{len(answer)}')

            # 如果有会话 ID，将本轮问答写入历史表
            if session_id:
                self._update_session_history(
                    session_id, query, answer)

            # 计算并记录总处理耗时
            processing_time = time.time() - start_time
            logger.info(f'FQA系统 ➡️ '
                        f'问题：{query}；'
                        f'答案：{answer[:30]}；'  # 日志中截取前 30 字符防止日志过长
                        f'处理时间：{processing_time:.4f}秒')

            # 一次性 yield 完整答案
            # is_complete=True 告知调用方「本次回答已全部输出，无需等待后续」
            # 注意：generator 函数中不能混用 return（除非返回 None），只能用 yield
            yield answer, True

        else:
            # ========== RAG 路径：FQA 无可靠答案，切换到检索增强生成 ==========
            logger.info('FQA无可靠答案，切换到RAG系统')

            # 用于累积 RAG 流式输出的完整答案字符串（最终存入历史/缓存）
            collected_answer = ''

            # 调用 RAG 系统的流式生成接口
            # generate_answer_withhistory 内部流程：
            #   1. 向量检索知识库（可选制度类别过滤 source_filter）
            #   2. 将检索到的文档片段 + 对话历史 + 用户问题拼接为 prompt
            #   3. 调用 LLM 流式生成答案
            for chunk in self.rag_system.generate_answer_withhistory(
                    query, source_filter, session_history):
                collected_answer += chunk  # 逐步累积完整答案
                # 流式返回当前片段
                # is_complete=False 告知调用方「还有后续内容」
                yield chunk, False

            # ---- 缓存答案到 Redis ----
            # 将本次 RAG 生成的完整答案写入 Redis，
            # 后续相同问题可直接命中缓存，避免重复调用向量检索 + LLM
            # TODO: 当前无条件缓存，后续可加入置信度判断或 TTL 过期策略
            self.redis_client.set_answer(query, collected_answer)

            # ---- 更新会话历史 ----
            # 将完整答案（而非逐 chunk）写入 MySQL conversations 表
            if session_id:
                self._update_session_history(
                    session_id, query, collected_answer)

            # 计算并记录总处理耗时（含向量检索 + LLM 生成 + 历史写入）
            processing_time = time.time() - start_time
            logger.info(f'RAG系统 ➡️ '
                        f'问题：{query}；'
                        f'答案：{collected_answer[:30]}；'  # 截取前 30 字符用于日志展示
                        f'处理时间：{processing_time:.4f}秒')

            # 发送最终结束标记
            # chunk 为空字符串表示无实际内容需要输出
            # is_complete=True 通知调用方「本次 RAG 回答已全部完成」
            # 调用方（如 FastAPI SSE）收到后可关闭连接
            yield '', True


# ================================================================
# 系统入口：命令行交互式问答主函数
# 功能: 提供一个 while 循环，让用户在终端连续提问，
#       支持 FQA/RAG 自动切换、多轮对话记忆、流式输出。
# 生产环境: 后续将替换为 FastAPI Web 服务，本函数仅用于开发调试。
# ================================================================
def main():
    """命令行交互式问答入口函数。"""

    # ---- 初始化系统组件（MySQL/Redis/向量库/LLM 连接在此建立）----
    qa_system = IntegratedQASystem()

    # ---- 生成本次运行会话的唯一 ID ----
    # uuid4 生成 36 字符随机 UUID（如 '550e8400-e29b-41d4-a716-446655440000'）
    # 整个 while 循环共享同一个 session_id，实现跨轮对话记忆
    session_id = str(uuid.uuid4())

    # ---- 打印欢迎信息 ----
    print('\n欢迎使用集成问答系统')
    print(f'会话ID：{session_id}')

    # ---- 主交互循环 ----
    while True:
        # 提示用户输入问题，'exit'（不区分大小写）退出
        print('输入查询进行问答，输入 "exit" 退出系统')
        query = input('\n请输入您的问题：').strip()
        if query.lower() == 'exit':
            print('感谢使用，再见！')
            break  # 退出 while 循环，程序结束

        # ---- 获取制度类别过滤条件（仅影响 RAG 路径的向量检索）----
        # Config.VALID_SOURCES 定义了合法制度类别列表，如 ['math', 'physics', 'english']
        source_filter = input(f"请输入制度类别 "
                              f"({'/'.join(Config.VALID_SOURCES)}) "
                              f"(直接回车默认不过滤): ").strip().lower()

        # 校验用户输入：非空但不在合法列表中 → 置为 None（不过滤）并提示
        if source_filter and source_filter not in Config.VALID_SOURCES:
            print(f'无效的制度类别，将使用默认值None(不过滤)')
            source_filter = None
        # 直接回车（空字符串）→ 也置为 None，表示不限制度类别
        if source_filter == '':
            source_filter = None

        # ---- 输出答案提示 ----
        # end='' 防止 print 自动换行；flush=True 强制刷新缓冲区实现实时流式显示
        print('\n➡️ 答案 ：', end='', flush=True)

        # ---- 调用核心查询方法并流式打印 ----
        # query() 是 generator，每次 yield 返回 (chunk, is_complete)
        for chunk, is_complete in qa_system.query(query,
                                                  source_filter,
                                                  session_id):
            if chunk:
                # 非空片段直接打印，不换行（实现打字机效果）
                print(chunk, end='', flush=True)
            if is_complete:
                # 回答完成标记：强制换行结束本次输出
                # 因为前面所有 chunk 都用 end='' 输出，不会自动换行
                print()
                break  # 退出 for 循环，等待下一轮用户输入

        # ---- 展示最近历史对话（验证多轮记忆是否正常工作）----
        history = qa_system._get_session_history(session_id)
        print('\n最近对话历史：')
        for idx, entry in enumerate(history, 1):
            # enumerate(history, 1) 使序号从 1 开始而非默认的 0
            print(f'{idx}. 问题：{entry["question"]}\n '
                  f'回答：{entry["answer"]}')


# ---- 程序入口守护 ----
# 仅当脚本被直接运行时执行 main()，被 import 时不执行
# 这是后续扩展为 FastAPI 应用时的重要保障（import 不会启动终端循环）
if __name__ == '__main__':
    """程序入口：启动命令行交互式问答循环"""
    # FAQ_eg: 用上下文管理器实现函数运行时间的计算?
    # RAG_eg: 请你详细的给我介绍一下差旅费报销制度
    main()
