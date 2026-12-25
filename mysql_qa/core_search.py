"""
核心搜索模块：BM25 + Softmax 问答匹配引擎

本模块实现了一个基于 BM25 算法的问答检索系统，核心流程为：
    用户提问 → BM25计算相关性得分 → Softmax归一化为概率 → 阈值判断 → 命中/未命中

设计思路：
    - 优先从 Redis 缓存中检索（快速响应）
    - 缓存未命中时，使用 BM25 在内存中进行语义匹配
    - 匹配成功则从 MySQL 获取标准答案并回写缓存
    - 匹配失败（相似度不足）则返回信号，交由下游 RAG 模块处理

依赖：
    - rank_bm25: BM25 关键词检索库
    - numpy: 数值计算（Softmax 归一化）
    - Redis: 缓存层（问题列表、分词列表、答案映射）
    - MySQL: 持久化数据源（原始问答对）
"""

import numpy as np  # 数值计算库，用于 BM25 得分的 Softmax 归一化
from rank_bm25 import BM25Okapi  # BM25 算法实现（Okapi BM25 变体），用于文本相关性打分

# TODO 从项目根路径开始导包！确保运行目录为项目根目录，否则模块路径解析会失败
from mysql_qa.utils.mysql_client import MysqlClient  # MySQL 数据访问层，负责持久化问答对的读取
from mysql_qa.utils.redis_client import RedisClient  # Redis 缓存层，负责快速查询问题列表/答案缓存
from mysql_qa.utils.preprocess import preprocess_text  # 文本预处理工具，负责中文分词、停用词过滤等
from base import logger  # 统一日志记录器，输出结构化运行日志


class Bm25SoftmaxSearch:
    """
    BM25 + Softmax 核心搜索引擎

    职责：
        1. 启动时从 Redis/MySQL 加载全量问题语料，构建 BM25 倒排索引（常驻内存）
        2. 对用户查询进行分词 → BM25 打分 → Softmax 归一化 → 阈值判定
        3. 命中则返回标准答案；未命中则返回 RAG 调用信号

    缓存策略（多级）：
        - L1: Redis 中的「原始问题 → 答案」映射（精确匹配，O(1)）
        - L2: 内存中 BM25 索引（模糊匹配，O(n) 全量打分）
        - L3: MySQL 持久化（兜底查询）
    """

    def __init__(
            self,
            mysql_client=MysqlClient(),
            redis_client=RedisClient()
    ):
        """
        初始化搜索引擎实例。

        参数：
            mysql_client (MysqlClient): MySQL 数据访问客户端，默认自动创建实例。
            redis_client (RedisClient): Redis 缓存客户端，默认自动创建实例。

        注意：
            默认参数使用实例化对象（非 None），这意味着在类定义时就会创建连接。
            若需要惰性初始化，可改为 None 并在方法内判断。
        """
        # 持有外部依赖引用，便于后续方法中调用
        self.mysql_client = mysql_client  # MySQL 客户端实例
        self.redis_client = redis_client  # Redis 客户端实例

        # ========== 内存中维护的语料数据结构 ==========
        # 原始问题列表：存储所有未分词的完整问题文本，用于最终返回匹配结果
        # 结构示例: ["什么是Python?", "Python的列表怎么排序?", ...]
        self.original_questions = None

        # 分词后的问题列表：每个问题被切分为词元（token）列表，作为 BM25 的语料输入
        # 结构示例: [["什么", "是", "python"], ["python", "的", "列表", "怎么", "排序"], ...]
        self.tokenized_questions = None

        # BM25 检索模型实例：基于 tokenized_questions 构建的倒排索引 + 打分器
        self.bm25 = None

        # TODO 加载数据：构造实例时立即执行数据加载，确保搜索功能就绪
        # 内部会依次尝试：Redis缓存 → MySQL读取 → 分词 → 构建BM25 → 回写Redis
        self._load_data()

    def _load_data(self):
        """
        加载问答语料并构建 BM25 索引（核心初始化流程）。

        整体流程（决策树）：
        ┌─────────────────────────────────────────────────────────┐
        │ 1. 尝试从 Redis 读取「问题列表」和「分词列表」两个 key     │
        │ 2. 任一 key 为空 → 从 MySQL 全量读取问题                   │
        │    └─ MySQL 也为空 → 终止（报错退出）                     │
        │ 3. 分词列表为空 → 对原始问题执行分词，构造 tokenized 列表   │
        │ 4. 将问题列表 + 分词列表回写 Redis（下次启动加速）         │
        │ 5. 基于 tokenized_questions 构建 BM25Okapi 索引对象        │
        └─────────────────────────────────────────────────────────┘

        性能说明：
            - 首次启动：需要全量读取 + 分词 + 建索引（耗时较长）
            - 后续启动：直接从 Redis 加载缓存（秒级完成）
        """

        # ===== Redis 中存储问题语料的两个 key 名称 =====
        # key1: 存储所有原始问题文本的列表 [问题1, 问题2, ...]
        original_key = 'qa_original_questions'
        # key2: 存储所有问题分词结果的嵌套列表 [[词1,词2,...], [词1,词2,...], ...]
        tokenized_key = 'qa_tokenized_questions'

        # ----- Step 1: 尝试从 Redis 缓存加载（热路径）-----
        # 读取原始问题列表（可能为 None 表示缓存未命中）
        self.original_questions = self.redis_client.get_data(original_key)
        # print("original_questions--->", self.original_questions)

        # 读取分词后的问题列表（可能为 None 表示缓存未命中）
        self.tokenized_questions = self.redis_client.get_data(tokenized_key)
        # print("tokenized_questions--->", self.tokenized_questions)

        # ----- Step 2: 缓存未命中时，从 MySQL 全量加载 -----
        # 判断逻辑：两个 key 只要有一个为空（None 或空列表），就需要回源
        if not self.original_questions or not self.tokenized_questions:
            # fetch_all_questions() 返回格式: [(问题字符串,), (问题字符串,), ...]
            # 使用列表推导 + 元组解包，提取每个元组中的第一个元素
            # 最终得到: ["问题1str", "问题2str", ...]
            self.original_questions = [question_str for (question_str,) in self.mysql_client.fetch_all_questions()]
            # 💡调试：查看从 MySQL 加载的问题列表规模和首条数据
            # print(len(self.original_questions), self.original_questions[0])

            # ----- Step 3: 数据完整性校验（致命错误检查）-----
            # 如果经过 Redis → MySQL 两级加载后仍无数据，说明数据库为空
            # 此时无法构建索引，直接终止并输出错误日志
            if not self.original_questions:
                logger.error(f"❌️ 没有原始问题数据，请先插入数据！")
                return  # 提前退出，self.bm25 将保持 None

            # ----- Step 4: 分词处理（仅在分词列表缺失时执行）-----
            # 场景：从 MySQL 拿到了原始问题，但 Redis 中没有对应的分词结果
            # preprocess_text(q, is_generator=False) 执行：
            #   - 中文分词（jieba）
            #   - 去除停用词、标点
            #   - 转为小写
            #   - 返回 List[str] 词元列表
            if not self.tokenized_questions:
                # 👉构造问题分词列表 [[词1，词2...], [词1, 词2...]...]
                self.tokenized_questions = [preprocess_text(q, is_generator=False) for q in self.original_questions]
                # print("tokenized_questions--->", len(self.tokenized_questions), self.tokenized_questions[0])

            # ----- Step 5: 回写 Redis 缓存（下次启动加速）-----
            # 将完整的问题列表和分词列表序列化存入 Redis
            # 这样下次服务重启时，Step 1 即可命中缓存，跳过 MySQL 读取和分词计算
            self.redis_client.set_data(original_key, self.original_questions)
            self.redis_client.set_data(tokenized_key, self.tokenized_questions)
            logger.info(f"✅ 缓存问题数据成功：{len(self.original_questions)}")

        # ----- Step 6: 构建 BM25 倒排索引 -----
        # BM25Okapi(corpus) 接收分词后的文档列表，内部：
        #   - 计算每个词在每个文档中的词频 (TF)
        #   - 计算每个词的逆文档频率 (IDF)
        #   - 构建文档长度归一化表
        # 后续调用 bm25.get_scores(query_tokens) 即可对所有文档打分
        self.bm25 = BM25Okapi(self.tokenized_questions)
        logger.info(f"✅ 构造BM25模型成功")

    @staticmethod
    def _test_LOAD_DATA(question):
        """
        【测试函数】验证 _load_data 的数据加载链路是否正常。

        检查项：
            1. Redis 中能否通过精确 key 查到答案
            2. MySQL 中能否通过原始 SQL 查到答案
            3. 内存中 original_questions[0] 是否为有效问题文本
            4. 内存中 tokenized_questions[0] 是否为对应的分词列表

        参数：
            question (str): 用于测试 Redis/MySQL 精确查询的问题字符串。
        """
        # 实例化搜索对象（触发 _load_data 完整流程）
        bm25search_obj = Bm25SoftmaxSearch()
        print("🔍数据查询功能 检查开始")
        print("query:", question)
        # 检查 Redis 精确匹配：key=question → value=answer
        print("redis:", bm25search_obj.redis_client.get_answer(question))
        # 检查 MySQL 精确查询：SELECT answer FROM qa_table WHERE question = %s
        print("mysql:", bm25search_obj.mysql_client.fetch_answer(question))
        print("🔍数据查询功能 检查结束")

        # 检查语料列表首条数据的完整性
        print("🔍检查 问题列表 和 问题分词列表 中的第一条数据")
        print(bm25search_obj.original_questions[0])
        print('分词：', bm25search_obj.tokenized_questions[0])

    # todo softmax
    def _softmax(self, scores):
        """
        对 BM25 原始得分数组执行 Softmax 归一化，转换为概率分布。

        数学原理：
            P(i) = exp(s_i - max_s) / Σ_j exp(s_j - max_s)

            减去 max_s 是数值稳定性技巧（log-sum-exp trick），
            防止 exp(大数) 溢出为 inf。

        为什么需要 Softmax：
            - BM25 原始得分范围不确定（取决于语料规模、词频分布）
            - Softmax 将得分映射到 [0, 1] 区间，总和为 1
            - 使得「最高概率」可以直接与固定阈值（如 0.85）比较

        参数：
            scores (np.ndarray): BM25 计算的所有文档相关性得分数组。

        返回：
            np.ndarray: 归一化后的概率数组，sum = 1.0。
        """
        # Step A: 减去最大值，防止 np.exp() 对大数产生浮点溢出（inf）
        # 例: scores=[1000, 1001, 1002] → shifted=[-2, -1, 0]
        exp_scores = np.exp(scores - np.max(scores))

        # Step B: 归一化为概率分布（每个值 ∈ [0,1]，总和 = 1）
        return exp_scores / np.sum(exp_scores)

    @staticmethod  # softmax演示函数
    def _test_SOFTMAX(scores):
        """
        【演示函数】逐步拆解 Softmax 的计算过程，便于理解原理。

        以输入 [-2, -1, 0] 为例：
            原始分数:      [-2, -1,  0]
            减去最大值:    [-2, -1,  0]  (max=0, 无变化)
            取指数:        [0.135, 0.368, 1.0]
            指数总和:      1.503
            最终概率:      [0.090, 0.245, 0.665]

        参数：
            scores (list/np.ndarray): 待演示的分数数组。

        返回：
            np.ndarray: softmax 后的概率数组。
        """
        # todo 步骤拆解：SOFTMAX的原理
        print('演示➡️ softmax的过程')
        print("原始分数 scores：", scores)

        # 第1步：找到数组中的最大值（用于后续平移，避免溢出）
        max_score = np.max(scores)
        print("最大值 np.max：", max_score)

        # 第2步：所有元素减去最大值（数值稳定化）
        # 效果：最大值变为 0，其余变为负数；exp(0)=1, exp(负数)∈(0,1)
        scores_shifted = scores - max_score
        print("减去最大值后：", scores_shifted)

        # 第3步：对平移后的值取自然指数 e^x
        # 结果范围：(0, 1]，最大值对应 1.0
        exp_scores = np.exp(scores_shifted)  # e的多少次方
        print("指数 np.exp 后：", exp_scores)

        # 第4步：求所有指数值的总和（作为归一化分母）
        sum_exp = np.sum(exp_scores)
        print("指数总和：", sum_exp)

        # 第5步：每个指数值除以总和 → 得到概率分布
        # 验证：所有概率之和 = 1.0
        result = exp_scores / sum_exp
        print("最终 softmax 概率：", result)
        print("概率总和：", np.sum(result))
        return result

    @staticmethod  # 演示函数
    def _test_SCORES_MAX(scores=[1000, 1001, 1002]):
        """
        【演示函数】展示不做数值稳定化时，大数取指数导致的浮点溢出。

        问题说明：
            np.exp([1000, 1001, 1002]) 会直接返回 [inf, inf, inf]
            因为 float64 的最大表示范围约为 1.8×10^308，而 e^1000 ≈ 10^434

        解决方案（已在 _softmax 中实现）：
            先减去最大值，使输入变为 [-2, -1, 0]，再取指数就不会溢出。

        参数：
            scores (list): 模拟的大数值分数列表。
        """
        # todo 计算爆炸的演示
        # （减去最大值的作用：防止计算爆炸）
        # 计算 e^1000, e^1001, e^1002 ==> [inf inf inf]
        print('演示➡️ 计算爆炸的结果')
        print(np.exp(scores))

    # todo 检索
    def search(self, query, threshold=0.85):
        """
        核心检索方法：接收用户问题，返回匹配答案及是否需调用 RAG 的信号。

        完整决策流程：
            用户query
              │
              ├─ 输入校验（空值/非字符串）→ 返回 (None, False) 终止
              │
              ├─ Redis 精确匹配（key=query）→ 命中则直接返回答案
              │
              └─ 未命中 → BM25 模糊检索：
                    分词 → 打分 → Softmax → 最高分 vs 阈值(0.85)
                      │
                      ├─ ≥ 阈值 → 获取标准答案 → 缓存 → 返回 (answer, False)
                      │
                      └─ < 阈值 → 返回 (None, True) → 触发下游 RAG 流程

        参数：
            query (str): 用户的原始提问文本。
            threshold (float): Softmax 归一化后的相似度阈值。
                - 默认 0.85：要求最高概率 ≥ 85% 才判定命中
                - 语料越少，单个文档的 softmax 概率天然越高
                - 语料越多（如上万条），阈值可能需要下调

        返回：
            tuple(answer, need_rag):
                - answer: 匹配到的标准答案字符串，未命中时为 None
                - need_rag: bool，True 表示需调用 RAG 模块生成答案；False 表示已有明确答案
        """

        # ========== 输入合法性校验 ==========
        # 拒绝空字符串、None、非字符串类型等无效输入
        if not query or not isinstance(query, str):
            logger.error(f"❌️ 请输入有效的问题！")
            return None, False  # False 是后续不调用RAG的信号

        # ========== L1 缓存快速命中：Redis 精确查询 ==========
        # 直接用用户原始 query 作为 key 查 Redis
        # 适用场景：完全相同的问题被重复提问（精确匹配）
        cached_answer = self.redis_client.get_answer(query)
        # print("cached_answer--->", cached_answer)

        if cached_answer:
            # 命中缓存，跳过所有计算，直接返回
            logger.info(f"✅ 获取问题答案成功：{cached_answer}")
            return cached_answer, False  # 有答案，不需要调用 RAG

        # ========== L2 BM25 模糊检索（核心逻辑） ==========
        # 缓存未命中时，在内存中使用 BM25 进行相似度计算
        try:
            # --- 1. 用户问题分词 ---
            # 与语料构建时使用相同的预处理管线，保证分词一致性
            # 例: "什么是Python列表" → ["什么", "是", "python", "列表"]
            query_tokens = preprocess_text(query, is_generator=False)
            # print("query_tokens--->", query_tokens)

            # --- 2. BM25 相关性打分 ---
            # 计算 query 与语料库中每个文档的 BM25 分数
            # 返回 np.ndarray, shape=(N,), N为语料总数
            # 分数范围：[0, +∞)，越高越相关
            scores = self.bm25.get_scores(query_tokens)
            # print("scores--->", len(scores), scores[:20])

            # --- 3. Softmax 归一化 ---
            # 将 BM25 原始得分转换为概率分布 [0, 1]，总和为 1
            # 使得最高分文档获得最大概率，可直观与阈值比较
            softmax_scores = self._softmax(scores)
            # print("softmax_scores--->", len(softmax_scores), softmax_scores[:20])

            # --- 4. 提取最佳匹配 ---
            # argmax(): 返回概率数组中最大值的索引位置
            # 该索引直接对应 original_questions 中的同一位置
            best_idx = softmax_scores.argmax()  # 数组→最大值的索引
            # print("best_idx--->", best_idx)
            best_score = softmax_scores[best_idx]  # 最高概率值 ∈ (0, 1]
            # print("best_score--->", best_score)
            logger.info(f"✅ 问题: {query}, 最高分：{best_score}")

            # --- 5. 阈值判定：是否足够相似 ---
            if best_score >= threshold:
                # 相似度达标，进入答案获取流程

                # 5.1. 通过索引反查原始问题文本
                #      （BM25 返回的是 tokenized 列表的索引，需要映射回完整问题）
                original_question = self.original_questions[best_idx]
                # print("original_question--->", original_question)

                # 5.2. 用原始问题文本去 Redis 查对应答案
                #      （之前可能已有其他用户问过该问题并缓存了答案）
                redis_result = self.redis_client.get_answer(original_question)
                # print("redis_result--->", redis_result)

                # 5.3. 分支：Redis 有缓存答案 vs 无缓存答案
                if redis_result:
                    # 直接复用缓存
                    answer = redis_result  # 答案
                    logger.info(f"✅ 从redis中查询成功，答案长度：{len(answer)}")
                else:
                    # 5.4. Redis 无答案 → 回源 MySQL 查询
                    #      SELECT answer FROM qa_table WHERE question = original_question
                    answer = self.mysql_client.fetch_answer(original_question)
                    logger.info(f"✅ 从mysql中查询成功，答案长度：{len(answer)}")

                # 5.5. 答案有效则写入 Redis 缓存（双写策略）
                #      缓存两个 key：原始问题→答案（服务内部复用）、用户query→答案（外部加速）
                if answer:  # 确保有答案才缓存
                    # 原始问题和答案的映射 存入缓存
                    self.redis_client.set_answer(original_question, answer)
                    # 用户提问和答案的映射 存入缓存（下次相同query直接L1命中）
                    self.redis_client.set_answer(query, answer)
                    logger.info(f"✅ 缓存答案成功：{original_question}")

                # 命中：返回答案 + need_rag=False（无需调用大模型）
                return answer, False

            # --- 6. 相似度不足：判定为无可靠答案 ---
            # 触发下游 RAG 流程（向量检索 + LLM 生成）
            logger.info(f"💡 没有可靠答案，softmax相似度最高分：{best_score:.3f}")
            return None, True  # 无答案，True表示后续调用RAG

        except Exception as e:
            # 兜底异常处理：任何未预期的错误都不应导致服务崩溃
            # 记录完整堆栈信息用于排查，返回 RAG 调用信号保证用户体验
            logger.exception(f"❌ 获取答案失败")
            return None, True  # 失败，True表示后续调用RAG


if __name__ == '__main__':
    """
    模块自测入口：验证各组件功能是否正常。
    运行方式：在项目根目录下执行 `python mysql_qa/core_search.py`
    """
    import random  # 用于随机选取测试问题，模拟真实场景

    # ========== 测试1：数据加载链路 ==========
    # print('测试➡️ _load_data 加载数据')
    # q_list = [
    #     '关联子查询的执行顺序是什么', '归一化算法问题',
    #     'os.path.dirname() 方法有什么作用？',
    #     '函数和类区别', '什么是张量'
    # ]
    # q = random.choice(q_list)
    # print("q--->\n", q)
    # Bm25SoftmaxSearch._test_LOAD_DATA(q)
    #
    # 演示➡️ softmax的过程
    # Bm25SoftmaxSearch._test_SOFTMAX([-2, -1, 0])
    # 演示➡️ 计算爆炸的结果
    # Bm25SoftmaxSearch._test_SCORES_MAX([1000, 1001, 1002])

    # ========== 测试2：search 核心检索逻辑 ==========
    # 模拟用户提问（问题与库中标准问题相近但不完全一致，触发 BM25 模糊匹配）
    print('测试➡️ search核心逻辑')
    q_list = [
        '子查询的执行顺序是什么',   # 库中: "关联子查询的执行顺序是什么"
        '算法问题：归一化',         # 库中: "归一化算法问题"
        'os.path.dirname()',       # 库中: "os.path.dirname() 方法有什么作用？"
        '类和函数区别',             # 库中: "函数和类区别"
        '张量是什么'               # 库中: "什么是张量"
    ]
    # 随机选取一个问题进行测试
    q = random.choice(q_list)
    print("q--->", q)
    # 实例化搜索器并执行检索（构造时会自动 _load_data）
    result = Bm25SoftmaxSearch().search(q)
    # 输出结果: (answer, need_rag)
    #   命中: ("xxx标准答案...", False)
    #   未命中: (None, True) → 需调用RAG
    print('result--->', result)
