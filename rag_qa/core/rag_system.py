"""
RAG（检索增强生成）系统核心模块
===================================
本模块实现了企业制度智能问答项目的核心 RAG 问答系统，封装了从"用户提问"到"生成最终答案"的完整流程。

整体架构流程：
    用户查询 → 意图识别(通用知识/专业咨询)
                ├── 通用知识 → 直接调用大模型回答（无需检索）
                └── 专业咨询 → 检索策略选择 → 向量库混合检索 → 上下文构建 → 大模型生成答案

支持 4 种检索策略（由 StrategySelector 自动选择）：
    1. 直接检索（direct）：原始问题 → 向量库混合检索 → 文档
    2. 回溯检索（backtracking）：原始问题 → LLM简化 → 向量库检索 → 文档
    3. 子查询检索（subquery）：原始问题 → LLM拆解多个子问题 → 分别检索 → 合并去重 → 文档
    4. HyDE检索（假设文档嵌入）：原始问题 → LLM生成假设答案 → 用假设答案检索 → 文档
"""

import time
# 导入 RAG 提示词模板类（包含各种策略对应的 prompt 模板）
from rag_qa.core.prompts import RAGPrompts  # 提示模板：backtracking/subquery/hyde/rag 等
# 导入查询分类器（基于 BERT 微调模型，用于意图识别：区分"通用知识"和"专业咨询"）
from rag_qa.core.query_classifier import QueryClassifier  # 查询分类器(意图识别)
# 导入检索策略选择器（根据查询复杂度/长度等特征，从4种策略中自动选择最合适的）
from rag_qa.core.strategy_selector import StrategySelector  # 策略选择器(4种策略)
# 导入统一 LLM 提供者（屏蔽底层模型差异，支持多种大模型后端）
from rag_qa.core.llm_provider import get_llm  # 统一LLM提供
# 导入向量库操作类（封装 Milvus 向量数据库的混合检索 + 重排序功能）
from rag_qa.core.vector_store import VectorStore  # 向量库混合检索
# 导入项目公共模块：日志记录器 和 配置类（含路径、超时、客服信息等常量）
from base import logger, Config  # 日志和配置


class RAGSystem:
    """
    RAG 系统核心类
    ==================
    封装了 RAG 问答系统所需的所有核心组件，对外提供统一的问答接口。

    核心职责：
        1. 意图识别：判断用户问题是"通用知识"还是"专业咨询"
        2. 策略选择：根据问题特征自动选择最优检索策略
        3. 检索执行：调用向量库进行混合检索（BM25 + 向量相似度 + 重排序）
        4. 答案生成：将检索到的文档作为上下文，调用大模型生成最终回答

    对外接口：
        - generate_answer(query, source_filter): 标准 RAG 问答（一次性返回完整答案）
        - generate_answer_withhistory(query, source_filter, history): 带历史会话的流式 RAG 问答（生成器）
    """

    def __init__(self):
        """
        初始化 RAG 系统所需的所有核心组件。
        
        各组件职责说明：
            - vector_store: 向量数据库封装层，负责文档的存储、混合检索（稠密+稀疏）、重排序
            - rag_prompt: 基础 RAG 提示词模板，包含 {question}、{context}、{phone} 占位符
            - query_classifier: 基于 BERT 的分类器，判断问题属于"通用知识"还是"专业咨询"
            - strategy_selector: 策略选择器，根据问题长度、复杂度等自动分配4种检索策略之一
            - llm: 大语言模型实例，用于生成简化问题、子问题、假设答案、最终回答等
        
        注意：所有组件在实例化时即加载模型，因此 RAGSystem 应在应用启动时创建单例，
              避免重复初始化带来的内存和时间开销。
        """
        # 向量库对象：封装了 Milvus 的连接、集合管理、混合检索（向量+关键词）及 Reranker 重排序
        self.vector_store = VectorStore()

        # 基础提示词模板：用于将用户问题 + 检索文档 + 客服电话 组装为最终的 LLM 输入
        # 模板格式大致为：「请根据以下参考资料回答... 上下文:{context} 问题:{question} 客服电话:{phone}」
        self.rag_prompt = RAGPrompts.rag_prompt()

        # 查询分类器：基于本地 BERT 微调模型，对问题进行二分类
        #   "通用知识" → 如 "地球为什么是圆的" → 无需检索，LLM 可直接回答
        #   "专业咨询" → 如 "差旅报销标准" → 需要检索制度文档库
        self.query_classifier = QueryClassifier(
            new_model_path=Config.BERT_QUERY_PATH)  # BERT 模型权重文件路径，从配置中读取

        # 检索策略选择器：根据用户查询的特征（长度、关键词、复杂度等）选择最优检索策略
        # 可选策略：直接检索 | 回溯问题检索 | 子查询检索 | 假设问题检索(HyDE)
        self.strategy_selector = StrategySelector()

        # 大模型对象：统一 LLM 接口实例，支持多种调用方式：
        #   - llm.invoke(prompt): 一次性生成（用于生成简化问题、子问题、假设答案、最终回答）
        #   - llm.stream(prompt): 流式生成（用于带历史会话的接口，逐 token 返回）
        self.llm = get_llm()

    # =====================================================================
    # 检索策略 1：直接检索（Direct Retrieval）
    # 流程：用户原始问题 → 向量库混合检索（BM25 + ANN + Rerank） → 返回文档列表
    # 适用场景：问题表述清晰、关键词明确，无需改写即可检索
    # =====================================================================
    def _retrieve_directly(self, query, source_filter):
        """
        直接检索策略：用用户原始查询文本调用向量库的混合检索，返回相关文档。
        
        这是最基础的检索方式，不做任何查询改写，直接将原始问题传入向量库。
        向量库内部执行：稠密向量检索 + 稀疏关键词检索(BM25) → 结果融合 → Reranker 重排序。

        :param query: str - 用户的原始查询文本，如 "出差住宿报销标准是多少?"
        :param source_filter: str|None - 检索来源过滤条件（制度类别标识），
                              例如 'expense' → 只检索费用报销制度，'handbook' → 只检索员工手册
        :return: list[Document] - 检索到的文档列表（按相关性降序排列），失败时返回空列表
        """
        logger.info(f"直接检索: {query}")
        try:
            # 调用向量库的混合检索接口：内部包含 向量相似度检索 + BM25关键词检索 + Reranker重排序
            # 返回的 docs 是 LangChain Document 对象列表，每个对象有 page_content(正文) 和 metadata(元数据)
            docs = self.vector_store.hybrid_search_with_rerank(
                query,  # 用户问题（原始文本，不做任何改写）
                source_filter=source_filter  # 制度类别过滤（如 'expense'），用于限定检索范围
            )
            logger.info(f"检索文档的数量: {len(docs)}")
            return docs
        except Exception:
            # 异常降级策略：检索失败时返回空列表，后续流程会提示用户"未找到相关资料"
            # 避免因为向量库临时不可用导致整个问答流程崩溃
            logger.exception(f'直接检索失败: {query}')
            return []  # 检索失败就降级为无文档

    def _test_RETRIEVE_DIRECTLY(
            self,
            # query="如何使用Milvus进行分布式部署?",
            query="语言模型的评估指标有哪些?",
            source_filter="ai"
    ):
        """测试直接检索策略：验证向量库混合检索是否正常工作"""
        print('测试 ➡️ 直接检索策略：')
        ret = self._retrieve_directly(
            query=query, source_filter=source_filter)
        print(ret)

    # =====================================================================
    # 检索策略 2：回溯检索（Backtracking / Query Rewriting）
    # 流程：用户复杂问题 → LLM用回溯提示词简化问题 → 简化后的问题 → 向量库混合检索 → 文档
    # 适用场景：用户问题过于复杂/包含冗余信息，需要提炼核心意图后再检索
    # =====================================================================
    def _retrieve_backtracking(self, query, source_filter):
        """
        回溯检索策略：先用 LLM 对用户问题进行简化/提炼，再用简化后的问题检索文档。
        
        核心思想：用户原始问题可能包含大量冗余信息、口语化表达、多层嵌套等，
        直接检索效果差。通过让 LLM "回溯"到问题的核心意图，生成简洁、明确的检索语句，
        从而提高向量库的检索命中率。
        
        流程：
            1. 构造回溯提示词（告知 LLM 需要简化问题）
            2. LLM 生成简化后的新问题
            3. 用新问题去向量库混合检索
            4. 返回检索到的文档列表

        :param query: str - 用户的原始查询文本（可能复杂、冗长）
        :param source_filter: str|None - 检索来源过滤条件，如 'expense' 表示只检索费用报销制度
        :return: list[Document] - 检索到的文档列表，失败时返回空列表
        """
        logger.info(f"回溯检索: {query}")
        # 第一步：使用【回溯问题】提示词模板，将用户问题填入模板，生成完整 prompt
        # backtracking_prompt 的模板类似："请将以下复杂问题简化为一个核心检索问题：{query}"
        prompt = RAGPrompts.backtracking_prompt().format(
            query=query)  # 将用户原始问题插入模板的 {query} 占位符

        try:
            # 第二步：调用大模型，生成简化后的新问题
            # llm.invoke(prompt) 返回一个 AIMessage 对象，.content 是生成的文本
            # .strip() 去除首尾空白字符（换行符、空格等）
            new_query = self.llm.invoke(
                prompt).content.strip()

            logger.info(f'简化后的问题: {new_query}')

            # 第三步：用简化后的新问题去向量库混合检索（而非原始复杂问题）
            # 简化后的问题关键词更精准，检索召回率和准确率更高
            docs = self.vector_store.hybrid_search_with_rerank(
                query=new_query,  # 简化后的核心问题（而非用户原始复杂问题）
                source_filter=source_filter  # 制度类别过滤条件保持不变
            )
            logger.info(f'检索文档的数量: {len(docs)}')
            return docs

        except Exception:
            # 异常降级：回溯失败时返回空列表（也可考虑降级为直接检索原问题）
            logger.exception(f'回溯检索失败: {query}')
            return []

    def _test_RETRIEVE_BACKTRACKING(
            self,
            query="在大语言模型领域, 我们要对大模型的效果进行评测, 那么都有哪些相关的评估指标可以使用?",
            source_filter="ai"
    ):
        """测试回溯检索策略：验证 LLM 问题简化 + 检索流程是否正常"""
        print('测试 ➡️ 回溯问题策略：')
        ret = self._retrieve_backtracking(
            query=query, source_filter=source_filter)
        print(ret)

    # =====================================================================
    # 检索策略 3：子查询检索（Sub-query Decomposition）
    # 流程：用户问题 → LLM拆解为多个子问题 → 每个子问题分别向量检索 → 合并所有文档 → 去重 → 返回
    # 适用场景：用户问题涉及多个方面/子主题，单次检索无法覆盖所有维度
    # =====================================================================
    def _retrieve_subqueries(self, query, source_filter):
        """
        子查询检索策略：将用户问题拆解为多个子问题，分别检索后合并去重。
        
        核心思想：一个复杂问题可能涉及多个子主题（如"年假和调休有什么区别？分别怎么申请？"
        可拆为 "年假和调休的规则区别" + "两者的申请流程"）。
        通过多次检索覆盖不同维度，再合并去重，提高文档召回的多样性。
        
        流程：
            1. 构造子查询提示词 → LLM 生成多个子问题（换行分隔）
            2. 解析 LLM 输出为子问题列表
            3. 遍历每个子问题，分别调用向量库混合检索
            4. 合并所有检索结果
            5. 基于文档 page_content 进行去重（利用字典 key 唯一性）
            6. 返回去重后的文档列表

        :param query: str - 用户的原始查询文本
        :param source_filter: str|None - 检索来源过滤条件，如 'expense' 表示只检索费用报销制度
        :return: list[Document] - 去重后的文档列表，失败时返回空列表
        """
        logger.info(f"子查询检索: {query}")
        # 第一步：构造子查询提示词模板
        # subquery_prompt 模板类似："请将以下问题拆解为3-5个子问题，每行一个：{query}"
        prompt = RAGPrompts.subquery_prompt().format(
            query=query)  # 将用户原始问题插入模板
        try:
            # 第二步：调用 LLM 生成多个子问题
            # LLM 返回的文本格式通常为多行，每行一个子问题
            new_querys = self.llm.invoke(prompt).content.strip()
            # 第三步：按换行符分割，构造子问题字符串列表
            # 对每个子问题再做 strip() 去除可能的行内首尾空白
            new_querys = [
                q.strip() for q in new_querys.split('\n')
            ]
            logger.info(f'多个子问题: {new_querys}')

            # 第四步：校验子问题列表有效性
            # 如果 LLM 未能生成有效的子问题（返回空字符串或空列表），则降级处理
            if not new_querys:
                logger.error(f'子查询生成无效，原问题：{query}')
                # 降级策略说明（此处选择直接返回空列表）：
                # 方案A（当前）：返回空列表，后续无上下文，LLM 可能回答不准确
                # 方案B：继续执行原问题的直接检索作为 fallback
                # 方案C：将原问题本身作为第一个子问题进行检索
                return []

            # 第五步：遍历每个子问题，分别调用向量库混合检索
            all_docs = []  # 存储所有子问题的检索结果（合并前的原始文档列表）
            for query in new_querys:  # 注意：此处 query 变量名覆盖了外层参数，是子问题遍历
                docs = self.vector_store.hybrid_search_with_rerank(
                    query=query,  # 当前子问题
                    source_filter=source_filter  # 制度类别过滤（所有子问题共享同一过滤条件）
                )
                logger.info(f'检索文档的数量: {len(docs)}')
                # 使用 list.extend() 将子问题检索到的文档列表追加到总列表中
                # 注意：如果多个子问题检索到同一文档，此处会出现重复，后续需要去重
                all_docs.extend(docs)
            logger.info(f'所有子查询完成，共计{len(all_docs)}条文档（含重复）')

            # 第六步：去重 —— 基于文档的 page_content（正文文本）作为字典 key
            # 原理：字典的 key 必须唯一，相同 page_content 的 Document 只会保留最后一个
            # 这是一种简单高效的去重方式，适用于文本完全一致的重复文档
            unique_docs_dict = {
                doc.page_content: doc  # key=文档正文(str)，value=Document对象
                for doc in all_docs
            }
            # 取出所有不重复的 Document 对象，构造为列表
            unique_docs = list(unique_docs_dict.values())
            logger.info(f'去重后的文档数量: {len(unique_docs)}')
            return unique_docs

        except Exception:
            # 异常降级：子查询流程中任何环节出错都返回空列表
            logger.exception(f'子查询检索失败: {query}')
            return []

    def _test_RETRIEVE_SUBQUERIES(self):
        """测试子查询检索策略：验证复杂问题拆解 + 多次检索 + 去重流程"""
        print('测试 ➡️ 子查询策略：')
        # 使用一个涉及多个维度的复杂问题来测试子查询拆解效果
        self._retrieve_subqueries(
            query="我有1个包含100亿条记录的数据集, 想把它存储到Milvus中进行查询, OK吗?",
            source_filter="ai"
        )

    # =====================================================================
    # 检索策略 4：HyDE 检索（Hypothetical Document Embeddings）
    # 流程：用户问题 → LLM生成假设性答案 → 用假设答案作为检索query → 向量库混合检索 → 文档
    # 适用场景：用户问题与文档表述差异大，用"答案"去检索比用"问题"检索命中率更高
    # =====================================================================
    def _retrieve_hyde(self, query, source_filter):
        """
        HyDE（假设性文档嵌入）检索策略：先让 LLM 生成一个假设性答案，再用该答案去检索。
        
        核心思想：用户的问题表述可能与文档中的答案表述存在语义鸿沟
        （如用户问"AI能干嘛"，文档写的是"人工智能在图像识别、自然语言处理等领域的应用"）。
        HyDE 让 LLM 先生成一个"假设性的详细答案"，用这个答案（而非问题）去向量库检索，
        因为答案与文档在语义空间中更接近，检索效果通常优于直接用问题检索。
        
        流程：
            1. 构造 HyDE 提示词（让 LLM 对问题生成一个假设性答案）
            2. LLM 生成假设答案（hyde_answer）
            3. 用假设答案（而非原始问题）去向量库混合检索
            4. 返回检索到的文档列表
        
        :param query: str - 用户的原始查询文本
        :param source_filter: str|None - 检索来源过滤条件，如 'expense' 表示只检索费用报销制度
        :return: list[Document] - 检索到的文档列表，失败时返回空列表
        """
        logger.info(f'hyde检索: {query}')
        # 第一步：构造 HyDE 提示词模板
        # hyde_prompt 模板类似："请对以下问题生成一个详细的假设性答案（无需检索资料）：{query}"
        prompt = RAGPrompts.hyde_prompt().format(
            query=query)  # 将用户问题填入模板

        try:
            # 第二步：调用 LLM 生成假设性答案
            # 这个答案是 LLM 基于自身知识"猜测"出来的，不一定完全正确，
            # 但其语义结构和表述方式更接近真实文档内容
            hyde_answer = self.llm.invoke(
                prompt).content.strip()
            logger.info(f'hyde答案: {hyde_answer}')

            # 第三步：用假设答案（而非用户原始问题）去向量库检索
            # 关键区别：query=hyde_answer（假设答案）而非 query=原始问题
            # 原理：在向量空间中，"答案"与"文档"的余弦相似度通常高于"问题"与"文档"
            docs = self.vector_store.hybrid_search_with_rerank(
                query=hyde_answer,  # 用假设答案作为检索 query
                source_filter=source_filter  # 制度类别过滤条件
            )
            logger.info(f'检索文档的数量: {len(docs)}')
            return docs  # 返回检索到的真实文档（供后续 RAG 生成使用）

        except Exception:
            # 异常降级：HyDE 流程失败时返回空列表
            logger.exception(f'hyde检索失败: {query}')
            return []

    def _test_RETRIEVE_HYDE(self):
        """测试 HyDE 检索策略：验证假设答案生成 + 用答案检索的流程"""
        print('测试 ➡️ HyDE策略：')
        ret = self._retrieve_hyde(
            query="公司对员工职业发展有哪些支持?",
            source_filter="handbook"
        )
        print(ret)

    # =====================================================================
    # 检索统一入口：根据策略路由到对应的检索方法
    # =====================================================================
    def _retrieve_entry(
            self,
            query,
            source_filter=None,
            strategy=None
    ):
        """
        💡 检索策略执行的统一入口（路由器）
        ======================================
        根据指定的检索策略（或自动选择策略），调用对应的检索方法，
        获取候选文档列表，并按配置截取 Top-M 文档。
        
        策略路由逻辑：
            strategy=None       → 调用 StrategySelector 自动选择
            strategy='直接检索'  → _retrieve_directly()
            strategy='回溯问题检索' → _retrieve_backtracking()
            strategy='子查询检索'  → _retrieve_subqueries()
            strategy='假设问题检索' → _retrieve_hyde()
        
        :param query: str - 用户的查询文本
        :param source_filter: str|None - 检索来源过滤条件（制度类别标识）
        :param strategy: str|None - 检索策略名称；None 表示由策略选择器自动决定
        :return: list[Document] - 最终候选上下文文档列表（最多 Config.CANDIDATE_M 条）
        """
        # 若未指定检索策略，由策略选择器根据问题特征自动分配最优策略
        if not strategy:
            strategy = self.strategy_selector.select_strategy(
                query)  # 内部逻辑：根据问题长度、关键词、复杂度等打分选择
            logger.info(f'自动选择的检索策略: {strategy}')
        # 根据确定的策略，路由到对应的检索实现方法
        if strategy == '回溯问题检索':
            # 回溯：LLM 简化问题后再检索
            ranked_docs = self._retrieve_backtracking(
                query, source_filter)
        elif strategy == '子查询检索':
            # 子查询：拆解多子问题 → 分别检索 → 合并去重
            ranked_docs = self._retrieve_subqueries(
                query, source_filter)
        elif strategy == '假设问题检索':
            # HyDE：生成假设答案 → 用答案检索
            ranked_docs = self._retrieve_hyde(
                query, source_filter)
        else:
            # 默认兜底：直接检索（包含 '直接检索' 及任何未知策略的 fallback）
            ranked_docs = self._retrieve_directly(
                query, source_filter)

        logger.info(f'检索策略: {strategy}，'
                    f'检索文档数量: {len(ranked_docs)}')

        # 截取 Top-M 文档：Config.CANDIDATE_M 是配置文件中的候选文档上限（如 M=5）
        # 控制送入 LLM 的上下文长度，避免超出 token 限制或引入过多噪声
        final_ranked_docs = ranked_docs[:Config.CANDIDATE_M]
        return final_ranked_docs

    def _test_RETRIEVE_ENTRY(self):
        """测试检索统一入口：验证策略选择 + 路由 + Top-M 截取"""
        print('测试 ➡️ 检索并合并:')
        ret = self._retrieve_entry(
            query="差旅费报销标准是什么?",
            source_filter="expense",
            # strategy 不传 → 由策略选择器自动判断使用哪种检索策略
            # 可选值: None | '直接检索' | '回溯问题检索' | '子查询检索' | '假设问题检索'
        )
        print(ret)

    # =====================================================================
    # RAG 对外核心接口（标准版，一次性返回完整答案）
    # =====================================================================
    def generate_answer(self, query, source_filter=None):
        """
        💡 RAG 系统对外核心接口（标准版）
        ======================================
        接收用户查询，完成「查询分类 → 策略选择 → 文档检索 → 答案生成」全流程。
        返回完整的字符串答案（非流式）。
        
        整体流程：
            1. 意图识别（查询分类器）：判断是"通用知识"还是"专业咨询"
            2a. 通用知识 → 直接调用 LLM（无上下文）→ 返回答案
            2b. 专业咨询 → 检索统一入口（自动选策略）→ 构建上下文 → LLM 生成答案 → 返回
            3. 记录耗时并返回最终答案
        
        :param query: str - 用户的原始查询文本，如 "地球为什么是圆的?" / "差旅费报销标准"
        :param source_filter: str|None - 检索来源过滤条件，仅对"专业咨询"生效
            - 'handbook'   → 只检索员工手册
            - 'expense'    → 只检索费用报销制度
            - None   → 不限制制度类别（检索全部文档）
        :return: str - 生成的最终答案文本
        """
        logger.info(f'用户查询: {query}，'
                    f'制度类别过滤条件: {source_filter}')
        start_time = time.time()  # 记录流程开始时间，用于计算总耗时

        # ========== 第一步：意图识别（查询分类） ==========
        # 调用 BERT 分类器，将问题分为 "通用知识" 或 "专业咨询"
        # "通用知识": 如科学常识、生活问题 → LLM 自身知识即可回答，无需检索
        # "专业咨询": 如报销标准、考勤规则 → 需要检索制度知识库获取上下文
        query_category = self.query_classifier.predict_category(query)
        logger.info(f'查询分类: {query_category}')

        # ========== 第二步a：通用知识路线（跳过检索，直接问答） ==========
        if query_category == '通用知识':
            logger.info(f'问题：{query}；'
                        f'查询分类: 通用知识，直接调用大模型')
            # 构造提示词：context 为空字符串（无检索文档），仅靠 LLM 自身知识回答
            prompt_input = self.rag_prompt.format(
                question=query,  # 用户原始提问
                context='',  # 通用知识：无上下文文档
                phone=Config.CUSTOMER_SERVICE_PHONE,  # 客服电话（写入提示词供LLM在无法回答时引导用户）
            )
            try:
                # 一次性调用 LLM 生成完整答案（非流式）
                answer = self.llm.invoke(
                    prompt_input).content.strip()
            except Exception:
                # 大模型调用异常时的兜底策略：返回友好的错误提示 + 客服电话
                logger.exception(f'通用知识-大模型生成答案异常，'
                                 f'问题：{query}')
                answer = (f'抱歉, 处理您的通用知识问题时出错, '
                          f'请联系人工客服: {Config.CUSTOMER_SERVICE_PHONE}')
            # 计算并记录总耗时
            processing_time = time.time() - start_time
            logger.info(f'问题：{query}；'
                        f'查询分类: 通用知识，直接调用大模型，'
                        f'答案: {answer}'
                        f'耗时: {processing_time:.4f}秒')
            return answer

        # ========== 第二步b：专业咨询路线（完整 RAG 流程） ==========
        logger.info("查询为<<专业咨询>>, 执行完整RAG流程")

        # 调用检索统一入口（内部自动选择策略 → 执行检索 → 截取 Top-M 文档）
        context_docs = self._retrieve_entry(
            query, source_filter)  # 返回 [Document] 列表

        # 将检索到的 Document 对象列表转换为纯文本字符串，作为 LLM 的上下文输入
        # context_docs -> [Document, Document, ...]
        if context_docs:
            # 提取每个 Document 的 page_content（文档正文文本）→ str 列表
            context_list = [doc.page_content for doc in context_docs]
            # 用双换行符连接，形成多段落的上下文字符串
            context = '\n\n'.join(context_list)
            logger.info(f'上下文文档数量: {len(context_docs)}')
        else:
            # 未检索到任何文档：context 为空字符串，LLM 可能无法给出基于文档的准确回答
            context = ''
            logger.warn(f'没有找到相关文档，返回空字符串')

        # 构造最终提示词：包含 用户问题 + 检索文档上下文 + 客服电话
        prompt = self.rag_prompt.format(
            question=query,  # 用户原始提问
            context=context,  # 向量库检索到的文档拼接文本
            phone=Config.CUSTOMER_SERVICE_PHONE,  # 客服电话（引导语）
        )
        # logger.info(f'提示词: {prompt}')

        # 调用大模型，基于上下文生成最终答案
        try:
            answer = self.llm.invoke(prompt).content.strip()
        except Exception:
            # 大模型调用异常兜底
            logger.exception(f'专业咨询-大模型生成答案异常，'
                             f'问题：{query}')
            answer = (f'抱歉, 处理您的专业咨询问题时出错, '
                      f'请联系人工客服: {Config.CUSTOMER_SERVICE_PHONE}')

        # 计算总耗时并返回最终答案
        processing_time = time.time() - start_time
        logger.info(f'问题：{query}；'
                    f'查询分类: 专业咨询，调用检索并合并，'
                    f'答案: {answer}'
                    f'耗时: {processing_time:.4f}秒')
        return answer

    def _test_GENERATE_ANSWER(self):
        """测试 RAG 标准流程（无历史）：验证完整的 分类→检索→生成 链路"""
        print('测试 ➡️ RAG主逻辑:')
        answer = self.generate_answer(
            query="差旅费报销标准是什么?",
            source_filter='expense'
        )
        print(answer)

    # =====================================================================
    # RAG 对外核心接口（带历史会话的流式版本）
    # 与 generate_answer 的区别：
    #   1. 接收 history 参数，将历史对话作为上下文信息传入提示词
    #   2. 检索时拼接历史问题增强检索效果（解决多轮指代消解）
    #   3. 使用流式输出（yield），适合前端逐字渲染
    #   4. 使用带历史会话的专用提示词模板 rag_prompt_withhistory
    # =====================================================================
    def generate_answer_withhistory(self,
                                    query,
                                    source_filter=None,
                                    history=None):
        """
        💡 RAG 系统对外核心接口（带历史会话 + 流式输出版）
        ======================================================
        接收用户查询 + 对话历史，完成「查询分类 → 策略选择 → 文档检索 → 答案生成」全流程。
        以生成器（yield）方式流式返回答案，适合前端 SSE/WebSocket 逐 token 渲染。
        
        与 generate_answer（标准版）的关键区别：
            1. history 参数：携带最近 N 轮对话，用于指代消解（如"详细说说"→ 需要知道上文）
            2. 检索增强：专业咨询时，将历史问题拼接到当前问题一起检索，提升召回
            3. 流式输出：使用 llm.stream() 逐块 yield，而非 llm.invoke() 一次性返回
            4. 专用模板：使用 rag_prompt_withhistory（包含 {history} 占位符）
        
        :param query: str - 用户当前轮的查询文本
        :param source_filter: str|None - 检索来源过滤条件，如 'ai'/'java'
        :param history: list[dict]|None - 对话历史列表，格式为：
            [{"question": "用户问题", "answer": "助手回答"}, ...]
            为 None 或 [] 时表示无历史（单轮对话）
        :return: Generator[str, None, None] - 流式生成器，每次 yield 一个文本片段
        """
        logger.info(f'用户查询: {query}，'
                    f'制度类别过滤条件: {source_filter}')
        start_time = time.time()  # 记录开始时间，最后计算总耗时

        # ========== 预处理：处理 history 历史对话 ==========
        history_context = ''  # 最终拼入提示词的历史对话文本（默认为空字符串）

        # 类型校验：history 应该是 list[dict] 或 None，其他类型视为无效
        if history is not None and not isinstance(history, list):
            logger.warning(f'历史参数类型错误: {type(history)}，'
                           f'忽略历史消息')
            history = []  # 强制重置为空列表，后续逻辑走无历史分支

        # 格式化历史对话：取最近 5 轮，拼接为 "Q:...\nA:..." 格式的多行字符串
        if history:
            # history[-5:]：只取列表中最后（最近）的 5 个元素，避免过长历史占满 token
            history_list = [
                f'Q:{h["question"]}\nA:{h["answer"]}'  # 每轮对话格式化为 Q/A 文本对
                for h in history[-5:]
            ]
            # 用换行符将所有轮次拼接为单个字符串，作为提示词中 {history} 的值
            # 最终格式示例：
            #   Q:1+1等于几
            #   A:等于2
            #   Q:什么是RAG
            #   A:检索增强生成
            history_context = '\n'.join(history_list)
            logger.info(f'历史对话内容: {history_context[:30]}...')  # 日志只打印前30字符避免刷屏

        # ========== 获取带历史会话的提示词模板 ==========
        # rag_prompt_withhistory 模板包含 {question}、{context}、{phone}、{history} 四个占位符
        # 与标准版区别：额外引入 {history}，让 LLM 感知多轮对话上下文
        prompt = RAGPrompts.rag_prompt_withhistory()

        # ========== 第一步：意图识别（判断问题类型） ==========
        # 注意：这里只判断"当前问题"的类型，不考虑历史
        query_category = self.query_classifier.predict_category(query)

        # ========== 第二步a：通用知识路线（流式返回） ==========
        if query_category == '通用知识':
            logger.info(f'问题：{query}；'
                        f'查询分类: 通用知识，直接调用大模型')
            # 组装完整提示词（含历史对话，但无检索上下文）
            prompt_input = prompt.format(
                question=query,  # 用户当前问题
                context='',  # 通用知识：无检索文档
                phone=Config.CUSTOMER_SERVICE_PHONE,  # 客服电话
                history=history_context  # 历史对话文本（让LLM理解"他/它/这个"等指代）
            )

            try:
                # 流式调用大模型：llm.stream() 返回迭代器，每次迭代产出一个 chunk 对象
                answer = ''  # 累积完整答案（用于最终日志记录）
                for chunk in self.llm.stream(prompt_input):
                    answer += chunk.content  # 逐块累加答案文本
                    yield chunk.content  # 流式返回当前块（前端逐字渲染）
                # 流式输出结束后记录完整日志
                processing_time = time.time() - start_time
                logger.info(f'问题：{query}；'
                            f'查询分类: 通用知识，直接调用大模型，'
                            f'答案: {answer[:30]}...'
                            f'耗时: {processing_time:.4f}秒')
            except Exception:
                # 流式过程中异常：yield 一段友好的错误提示文本
                logger.exception(f'通用知识-大模型生成答案异常，'
                                 f'问题：{query}')
                yield (f'抱歉, 处理您的通用知识问题时出错, '
                       f'请联系人工客服: '
                       f'{Config.CUSTOMER_SERVICE_PHONE}')

        # ========== 第二步b：专业咨询路线（检索增强 + 流式返回） ==========
        else:
            logger.info(f'问题：{query}；'
                        f'查询分类: 专业咨询，RAG流程开始...')

            # 获取检索策略（由策略选择器根据当前问题特征决定）
            strategy = self.strategy_selector.select_strategy(query)

            # 检索 query 增强：如果存在历史对话，将历史问题拼接到当前问题前
            # 目的：解决多轮对话中的"指代消解"问题
            #   例如：第1轮问"差旅费报销需要哪些材料？" 第2轮问"住宿标准那一部分具体是多少？"
            #   单独检索"住宿标准那一部分具体是多少？"无法命中文档，拼接历史问题后可以
            if history:
                # 提取所有历史对话中的用户问题，用双换行连接
                history_questions = '\n\n'.join(
                    [h['question'] for h in history]
                )
                # 拼接格式：历史问题1\n\n历史问题2\n\n当前问题
                retrieve_query = f"{history_questions}\n\n{query}"
            else:
                # 无历史对话：直接用当前问题检索
                retrieve_query = query

            # 用（历史问题 + 当前问题）去向量库检索文档
            # _retrieve_entry 内部会根据 strategy 路由到对应的检索方法
            context_docs = self._retrieve_entry(
                retrieve_query,  # 增强后的检索 query（含历史问题）
                source_filter,  # 制度类别过滤标识：handbook/expense/...
                strategy  # 指定的检索策略名称
            )

            # 构建上下文文本：将 Document 列表的 page_content 拼接为纯文本字符串
            if context_docs:
                context = '\n\n'.join([
                    doc.page_content for doc in context_docs
                ])
                logger.info(f'上下文文档长度: {len(context_docs)}')
            else:
                # 未检索到文档：context 为空，LLM 只能基于自身知识回答（可能不准确）
                context = ''
                logger.warning(f'没有找到相关文档，返回空字符串')

            # 组装最终提示词：当前问题 + 检索上下文 + 客服电话 + 历史对话
            prompt_input = prompt.format(
                question=query,  # 用户当前问题
                context=context,  # 向量库检索到的文档拼接文本
                phone=Config.CUSTOMER_SERVICE_PHONE,  # 客服电话
                history=history_context  # 历史对话文本
            )

            try:
                # 流式调用大模型生成答案
                answer = ''  # 累积完整答案
                for chunk in self.llm.stream(prompt_input):
                    answer += chunk.content  # 累加
                    yield chunk.content  # 流式返回当前文本块
                processing_time = time.time() - start_time
                logger.info(f'问题：{query}；'
                            f'查询分类: 专业咨询，调用RAG'
                            f'答案: {answer[:30]}...'
                            f'耗时: {processing_time:.4f}秒')
            except Exception:
                # 流式生成过程中异常兜底
                logger.exception(f'专业咨询-大模型生成答案异常，'
                                 f'问题：{query}')
                yield (f'抱歉, 处理您的专业咨询问题时出错, '
                       f'请联系人工客服: '
                       f'{Config.CUSTOMER_SERVICE_PHONE}')

    def _test_GENERATE_ANSWER_WITHHISTORY(
            self,
            query=None,
            source_filter='expense',
            history=None
    ):
        """
        测试带历史会话的流式 RAG 流程：
        模拟一个 3 轮的多轮对话场景，验证历史拼接 + 检索增强 + 流式输出是否正常工作。
        
        测试场景设计（模拟用户连续追问）：
            第1轮："差旅费报销需要哪些材料？"      → 标准 RAG（无历史）
            第2轮："住宿标准那一部分具体是多少？"  → 带历史 RAG（指代"差旅费报销中的住宿标准"）
            第3轮："详细说说"                      → 带历史 RAG（指代第2轮的答案内容）
        """
        print('测试 ➡️ 生成答案（带历史会话的多轮对话）:')

        # 第1轮对话：无历史，使用标准 generate_answer（一次性返回）
        query1 = "差旅费报销需要哪些材料？"
        answer1 = self.generate_answer(query1, source_filter)
        # 将第1轮问答存入 history 列表，供后续轮次使用
        history = [
            {'question': query1, 'answer': answer1}
        ]
        print(f'history: {history}')

        # 第2轮对话：携带第1轮历史，测试"住宿标准"能否正确指代
        query2 = "住宿标准那一部分具体是多少？"  # 脱离历史无法理解"那一部分"指什么
        # 生成器方式调用：需要遍历获取流式内容
        answer_gen = self.generate_answer_withhistory(query2, source_filter, history)
        # "".join(list(answer_gen))：将生成器收集为完整字符串（测试用，实际应逐块推送前端）
        answer2 = "".join(list(answer_gen))
        # 累积第2轮到 history
        history = [
            {'question': query1, 'answer': answer1},
            {'question': query2, 'answer': answer2}
        ]
        print(f'history: {history}')

        # 第3轮对话：携带前2轮历史，测试"详细说说"能否指代第2轮答案
        query3 = "详细说说"  # 极简追问，完全依赖历史上下文理解
        answer_gen = self.generate_answer_withhistory(query3, source_filter, history)
        answer3 = "".join(list(answer_gen))
        # 累积第3轮到 history
        history = [
            {'question': query1, 'answer': answer1},
            {'question': query2, 'answer': answer2},
            {'question': query3, 'answer': answer3}
        ]
        print(f'history: {history}')


# =====================================================================
# 脚本入口：用于本地测试各模块功能
# 取消注释对应的测试方法即可单独运行某个功能模块
# =====================================================================
if __name__ == '__main__':
    # 创建 RAG 系统实例（会加载 BERT 模型、向量库连接、LLM 等，耗时较长）
    rag_system = RAGSystem()

    # 以下各行为独立功能模块的单元测试，按需取消注释运行：
    # rag_system._test_RETRIEVE_DIRECTLY()      # 测试策略1：直接检索
    # rag_system._test_RETRIEVE_BACKTRACKING()  # 测试策略2：回溯（问题简化）检索
    # rag_system._test_RETRIEVE_SUBQUERIES()    # 测试策略3：子查询拆解检索
    # rag_system._test_RETRIEVE_HYDE()  # 测试策略4：HyDE假设答案检索
    # rag_system._test_RETRIEVE_ENTRY()  # 测试检索统一入口（策略路由+TopM截取）

    # rag_system._test_GENERATE_ANSWER()        # 测试标准RAG全流程（无历史，一次性返回）

    # 测试带记忆的流式 RAG 生成答案（3轮多轮对话模拟）
    rag_system._test_GENERATE_ANSWER_WITHHISTORY()
