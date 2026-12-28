import os
import time

# ============================================================================
# 项目根路径处理：将整个项目目录添加到 Python 的模块搜索路径（sys.path）
# ----------------------------------------------------------------------------
# 目的：无论当前工作目录（cwd）在哪里，只要程序启动，所有模块导入都不会报错。
# 原理：Python 默认只在当前工作目录和 sys.path 列出的目录中查找模块，
#       将项目根目录追加到 sys.path 后，项目内任意子包均可被正常导入。
# 注意：此操作必须在程序入口文件（main.py）的最开头执行，
#       且必须在所有项目内部模块的 import 语句之前完成。
# ============================================================================
import sys

current_file = os.path.abspath(__file__)  # 当前 main.py 文件的绝对路径，如 F:\...\CompanyPolicyRAG\main.py
current_dir = os.path.dirname(current_file)  # 当前文件所在目录，即 CompanyPolicyRAG\
project_root = os.path.dirname(current_dir)  # 工程根目录（上一级），即 CompanyPolicyRAG 的父目录
sys.path.append(project_root)  # 将工程根目录追加到模块搜索路径末尾，确保跨目录导包成功

# ============================================================================
# 核心模块导入（必须在 sys.path 调整之后执行）
# ============================================================================

# 文档加载与分割模块：负责读取文件、按规则切分为父/子文档块
from rag_qa.core.process_documents import process_documents

# 向量存储模块：封装 Milvus 向量数据库的连接、写入、检索等操作
from rag_qa.core.vector_store import VectorStore

# RAG 核心系统模块：整合检索（Retrieval）+ 生成（Generation）的完整问答链路
from rag_qa.core.rag_system import RAGSystem

# 基础配置与工具模块：Config 读取 .env/配置文件，logger 日志，get_abs_path 路径转换
from base import Config, logger, get_abs_path

# MySQL 问答系统模块：基于 BM25 算法 + Softmax 置信度判断，从 FAQ 库中检索精确答案
# TODO 后续可扩展为独立的 FAQ 服务
from mysql_qa.core_search import Bm25SoftmaxSearch


def main(query_mode=True, data_path=Config.DATA_DIR):
    """
    企业制度智能问答系统主入口函数，支持两种运行模式。

    模式一（数据处理模式，query_mode=False）：
        离线批处理流程：文档加载 → 文本分割（父/子块）→ 向量化 → 存入 Milvus 向量库
        用于首次部署或增量更新知识库时调用。

    模式二（交互式查询模式，query_mode=True，默认）：
        在线服务流程：接收用户问题 → 优先查 FAQ（mysql_qa）→ 未命中则走 RAG 检索增强生成
        以 while True 循环持续响应用户输入，输入 'exit' 退出。

    Args:
        query_mode (bool): 运行模式标识。True → 交互式查询；False → 离线数据处理。
        data_path (str): 数据处理模式下的文档根目录路径（相对于项目根目录）。
                         默认值来自 Config.DATA_DIR，如 'rag_qa/data'。

    Returns:
        None

    Raises:
        无显式抛出异常，内部通过 try-except 捕获并记录日志。
    """

    # ====================================================================
    # 模式一：数据处理模式（RAG 离线流程）
    # --------------------------------------------------------------------
    # 当 query_mode 为 False 时进入此分支。
    # 职责：遍历各制度类别数据目录，加载文档 → 分割 → 向量化 → 写入 Milvus。
    # 执行时机：通常在项目首次启动或文档更新后手动/定时触发。
    # ====================================================================
    if not query_mode:
        logger.info('进入数据处理模式（RAG的离线流程）')

        # ----------------------------------------------------------------
        # Step 1：初始化向量存储对象（仅使用写入/存储功能）
        # ----------------------------------------------------------------
        # VectorStore 内部会连接 Milvus 服务，若 Milvus 未启动则此处抛异常。
        try:
            vector_store = VectorStore()
        except Exception:
            logger.exception('向量存储检索对象初始化失败')
            return  # 初始化失败则直接退出，避免后续无效操作
            # raise '向量存储检索对象初始化失败，检查milvus！'

        # ----------------------------------------------------------------
        # Step 2：按制度类别逐个处理数据目录
        # ----------------------------------------------------------------
        # 计数器：记录本次处理成功写入向量库的文档块总数
        total_chunks_added = 0  # [Document] 文档块计数器

        # Config.VALID_SOURCES 示例值 → ["ai", "java", "test", "ops", "bigdata"]
        # 每个制度类别对应一个子目录，目录名为 {source}_data
        for sourse in Config.VALID_SOURCES:

            # ----------------------------------------------------------
            # Step 2.1：构建当前制度类别的文档目录绝对路径
            # ----------------------------------------------------------
            # 拼接逻辑：{data_path}/{source}_data → 如 'rag_qa/data/expense_data'
            # get_abs_path() 将其转换为项目根目录下的绝对路径
            # 最终结果示例：D:\software\res\EduRAGCode\CompanyPolicyRAG\rag_qa\data\expense_data
            data_abs_path = get_abs_path(f'{data_path}/{sourse}_data')
            logger.info(f'数据处理模式，正在处理目录 {data_abs_path}')

            # ----------------------------------------------------------
            # Step 2.2：路径有效性校验
            # ----------------------------------------------------------
            # 校验两个条件：
            #   1) os.path.isabs() - 确认路径为绝对路径（防御性检查）
            #   2) os.path.exists() - 确认目录在文件系统中真实存在
            # 任一条件不满足 → 记录警告并跳过当前制度类别
            if not os.path.isabs(
                    data_abs_path) or not os.path.exists(data_abs_path):
                logger.warning(f'{data_abs_path} 不是绝对路径 或 路径不存在')
                # continue  # 注：原代码未写 continue，else 分支已覆盖正常流程
            else:

                # ----------------------------------------------------------
                # Step 2.3：文档加载与分割（父/子块）
                # ----------------------------------------------------------
                # process_documents() 内部流程：
                #   a. 遍历目录，加载所有支持格式的文档（PDF/DOCX/MD/TXT 等）
                #   b. 按 parent_chunk_size 切分为父块（用于上下文关联）
                #   c. 按 child_chunk_size + chunk_overlap 切分为子块（用于向量检索）
                # 返回值：List[Document] 子块文档对象列表
                try:
                    chunks = process_documents(
                        data_abs_path,  # 文档所在目录的绝对路径
                        parent_chunk_size=Config.PARENT_CHUNK_SIZE,  # 父块字符数，如 1000
                        child_chunk_size=Config.CHILD_CHUNK_SIZE,  # 子块字符数，如 200
                        chunk_overlap=Config.CHUNK_OVERLAP  # 子块间重叠字符数，如 50
                    )

                    # 判断返回结果是否为空（目录存在但无有效文档）
                    if not chunks:
                        logger.warn(f"目录{data_abs_path}未发现有效文档或处理结果为空")

                    # ----------------------------------------------------------
                    # Step 2.4：向量化并写入 Milvus 向量库
                    # ----------------------------------------------------------
                    # vector_store.add_documents() 内部：
                    #   a. 调用 Embedding 模型将每个 Document 的 page_content 转为向量
                    #   b. 将向量 + 元数据批量插入 Milvus Collection
                    #   c. 刷新（flush）确保数据持久化
                    else:
                        vector_store.add_documents(chunks)
                        total_chunks_added += len(chunks)  # 累加本制度类别成功写入的块数
                        logger.info(f"成功处理目录 {data_abs_path}，"
                                    f"添加了 {len(chunks)} 个文档块")

                except Exception:
                    # 单个制度类别处理失败不影响其他制度类别，记录异常后继续循环
                    logger.exception(f'目录 {data_abs_path} 处理异常')

        # 所有制度类别处理完毕，输出汇总统计
        logger.info(f'数据处理完成，共添加 {total_chunks_added} 个文档块')

    # ====================================================================
    # 模式二：交互式查询模式（RAG 在线流程，默认模式）
    # --------------------------------------------------------------------
    # 当 query_mode 为 True 时进入此分支（默认行为）。
    # 职责：循环接收用户问题，先查 FAQ 精确匹配，未命中则走 RAG 检索生成。
    # ====================================================================
    else:
        logger.info('进入交互式查询模式（MySQL+RAG的在线流程）')

        # ----------------------------------------------------------------
        # Step 1：初始化在线服务所需的核心组件
        # ----------------------------------------------------------------
        try:
            # 1.1 RAG 系统对象：封装了 Embedding、向量检索、LLM 生成等完整链路
            rag_system = RAGSystem()

            # 1.2 MySQL FAQ 系统对象：基于 BM25 算法从 FAQ 表检索最匹配的问答对
            #     返回 (answer, need_rag)，need_rag=False 表示 FAQ 已精确命中无需走 RAG
            bm25_search = Bm25SoftmaxSearch()
        except Exception:
            logger.exception('RAG or FQA系统对象初始化失败')
            print("错误：无法初始化 RAG or FQA系统，无法进入查询模式。")
            return  # 初始化失败，直接退出整个查询模式

        # ----------------------------------------------------------------
        # Step 2：进入交互式问答循环
        # ----------------------------------------------------------------
        # 获取所有有效制度类别标识，用于过滤检索范围
        # Config.VALID_SOURCES 示例 → ["handbook", "expense", "attendance", "it_spec"]
        valid_sources = Config.VALID_SOURCES
        print("\n欢迎使用企业制度智能问答系统！")

        # while True 实现持续交互式问答，直到用户输入 'exit'
        while True:

            # ----------------------------------------------------------
            # 接收用户问题输入
            # ----------------------------------------------------------
            query = input("\n请输入您的问题（或输入 'exit' 退出系统）：")

            # ----------------------------------------------------------
            # 系统退出逻辑：用户输入 'exit'（不区分大小写）则终止循环
            # ----------------------------------------------------------
            if query.lower() == 'exit':
                print("感谢使用企业制度智能问答系统！")
                return  # 退出 while 循环，结束查询模式

            # ----------------------------------------------------------
            # Step 3：获取用户选择的制度类别（可选过滤条件）
            # ----------------------------------------------------------
            # 用户可指定制度类别以缩小检索范围，直接回车则不过滤（跨所有制度类别检索）
            # .strip() 去除首尾空格，.lower() 统一为小写便于比较
            source_filter_input = input(
                f"请输入制度类别{valid_sources}，直接回车默认全部：").strip().lower()

            source_filter = None  # 默认值为 None → 不限制制度类别，全局检索
            if source_filter_input in valid_sources:
                # 输入合法，设置过滤条件为对应制度类别标识
                source_filter = source_filter_input
            else:
                # 输入不合法，记录警告并提示用户使用默认值（None = 不过滤）
                logger.warn(f'无效的制度类别 {source_filter_input}')
                print(f"输入的制度类别 {source_filter_input} 无效，将使用默认值。")

            # ----------------------------------------------------------
            # 记录本次问答的起始时间，用于计算端到端响应耗时
            # ----------------------------------------------------------
            start_time = time.time()

            # ----------------------------------------------------------
            # Step 4（优先）：调用 MySQL FAQ 系统（BM25 + Softmax）尝试精确匹配
            # ----------------------------------------------------------
            # 设计思路：FAQ 中存储了人工审核的标准问答对，命中则直接返回，
            #           避免不必要的 LLM 调用，降低延迟和成本。
            # bm25_search.search() 返回：
            #   - answer: 匹配到的标准答案文本
            #   - need_rag: True 表示 FAQ 未命中或置信度不足，需走 RAG；False 表示已精确命中
            try:
                print('正在调用mysql_qa系统生成答案...')
                answer, need_rag = bm25_search.search(query)

                # FAQ 精确命中（need_rag=False）→ 直接输出答案，跳过 RAG 流程
                if not need_rag:
                    print("-" * 30)  # 分隔线，视觉区分每次问答结果
                    print(f"问题: {query}")
                    print(f'制度类别: {source_filter}')  # None 表示全部制度类别
                    print(f"回答: {answer}")
                    print(f"耗时: {time.time() - start_time}秒")
                    print("-" * 30)
                    continue  # 跳过本轮 RAG 调用，直接进入下一次用户输入循环

            except Exception:
                # FAQ 查询异常不阻断主流程，降级走 RAG 检索生成
                logger.exception(f'问题 {query} '
                                 f'mysql_qa系统处理异常')

            # ----------------------------------------------------------
            # Step 5（兜底）：调用 RAG 系统检索增强生成答案
            # ----------------------------------------------------------
            # rag_system.generate_answer() 内部流程：
            #   a. 将用户问题向量化 → 在 Milvus 中检索 Top-K 相似文档块
            #   b. 根据 source_filter 过滤对应制度类别的结果
            #   c. 组装 Prompt（System + Context + Query）
            #   d. 调用 LLM（如通义千问/GPT）生成最终回答
            try:
                answer = rag_system.generate_answer(query, source_filter)
                # 缓存答案：RAG系统没有缓存的功能，所以这里将答案缓存到Redis中
                bm25_search.redis_client.set_answer(query, answer)
                print("-" * 30)
                print(f"问题: {query}")
                print(f'制度类别: {source_filter}')
                print(f"回答: {answer}")
                print(f"耗时: {time.time() - start_time}秒")
                print("-" * 30)

            except Exception:
                # RAG 系统异常（如 LLM 超时、向量库不可用等）→ 友好提示用户
                logger.exception(f'问题 {query} RAG系统处理异常')
                print(f"抱歉，处理您的问题时遇到了错误，请稍后重试或联系管理员"
                      f"{Config.CUSTOMER_SERVICE_PHONE}。\n")


# ============================================================================
# 命令行模式入口函数
# ---------------------------------------------------------------------------
# 通过 argparse 解析命令行参数，将参数映射到 main() 函数的入参。
# 使用方式示例：
#   python main.py              → 进入交互式查询模式（默认）
#   python main.py --data       → 进入数据处理模式，使用默认数据目录
#   python main.py --data --dir ./my_docs  → 进入数据处理模式，指定目录
#   python main.py --help       → 查看帮助信息
# ============================================================================


def cmd_run():
    """命令行参数解析与模式分发函数。"""
    import argparse
    print('➡️ 企业制度问答 命令行模式：')

    # ----------------------------------------------------------------
    # 自定义帮助信息：description 显示在 -h/--help 的正文区域
    # ----------------------------------------------------------------
    description = """企业制度智能问答系统 v1.0 启动说明：
    1. 默认进入RAG问答模式：
        python ./main.py
    2. 查看命令菜单
        python ./main.py --h
        python ./main.py --help 
    3. 进入RAG数据处理模式，对默认目录中的数据文件进行处理 
        python ./main.py --data
    4. 进入RAG数据处理模式，对指定目录中的数据文件进行处理 
        python ./main.py --data --dir 数据文件的相对或绝对路径
    """

    # epilog：显示在帮助信息最底部的额外说明
    epilog = f'感谢使用企业制度智能问答系统！如有问题请联系管理员: {Config.CUSTOMER_SERVICE_PHONE}'

    # ----------------------------------------------------------------
    # 创建 ArgumentParser 实例并配置显示格式
    # ----------------------------------------------------------------
    # formatter_class=RawDescriptionHelpFormatter：保持 description 中的换行和缩进
    parser = argparse.ArgumentParser(
        description=description,  # 帮助信息正文
        epilog=epilog,  # 帮助信息底部附加说明
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # ----------------------------------------------------------------
    # 注册 --data 参数：控制是否进入数据处理（离线）模式
    # ----------------------------------------------------------------
    # action='store_true' 语义：
    #   - 命令行中出现 --data → args.data = True
    #   - 命令行中未出现 --data → args.data = False（默认值）
    # 因此 main() 中 query_mode = (not args.data)，即：
    #   --data 存在 → query_mode=False → 离线数据处理
    #   --data 不存在 → query_mode=True → 在线查询
    parser.add_argument(
        '--data',
        action='store_true',
        help='进入RAG数据处理模式(离线模式)'
    )

    # ----------------------------------------------------------------
    # 注册 --dir 参数：指定数据处理模式下的文档根目录路径
    # ----------------------------------------------------------------
    # type 参数使用 lambda 实现自定义类型转换：
    #   1. os.path.expanduser(p)：将 '~' 展开为用户家目录绝对路径（Linux 场景）
    #   2. os.path.abspath(...)：将相对路径转为绝对路径
    #      - 若 p 已是绝对路径 → 原样返回
    #      - 若 p 是相对路径 → 基于 os.getcwd() 拼接为绝对路径
    # default=Config.DATA_DIR：未指定 --dir 时使用配置文件中的默认数据目录
    parser.add_argument(
        '--dir',
        type=lambda p: os.path.abspath(os.path.expanduser(p)),
        default=Config.DATA_DIR,
        help='在--data模式下 输入数据目录的路径 进行数据处理'
    )

    # ----------------------------------------------------------------
    # 解析命令行参数并输出调试信息
    # ----------------------------------------------------------------
    args = parser.parse_args()
    print(args.data, args.dir)  # 调试输出：确认参数解析结果

    # ----------------------------------------------------------------
    # 根据解析结果调用 main() 函数，分发到对应模式
    # ----------------------------------------------------------------
    main(
        query_mode=(not args.data),  # args.data=True → query_mode=False（离线模式）
        data_path=args.dir  # 将命令行指定的目录路径传入数据处理逻辑
    )


# ============================================================================
# 程序入口：当 main.py 作为脚本直接运行时执行
# ---------------------------------------------------------------------------
# 三种启动方式（注释切换）：
#   1. 直接调用 main(query_mode=False) → 硬编码离线数据处理
#   2. 直接调用 main(query_mode=True)  → 硬编码在线查询
#   3. 调用 cmd_run()                  → 通过命令行参数灵活控制（推荐）
# ============================================================================
if __name__ == '__main__':
    '''数据处理模式（已注释，需要时取消注释）'''
    # 前置条件：Milvus 服务必须已启动，且数据库中已创建对应 collection
    # 库名配置：database_name = policy_rag_db（在 Config 或 .env 中设置）
    # print('➡️ 企业制度问答 数据处理模式：')
    # main(query_mode=False)

    '''运行查询模式（已注释，需要时取消注释）'''
    # FAQ_eg: 用上下文管理器实现函数运行时间的计算?
    # RAG_eg: 请你详细的给我介绍一下差旅费报销制度
    # print('➡️ 企业制度问答查询模式：')
    # main(query_mode=True)

    '''
    命令行模式（当前默认）：通过 argparse 参数控制运行模式
    python main.py                        → 进入交互式查询模式（默认）
    python main.py --data                 → 进入数据处理模式
    python main.py --data --dir ./data    → 指定数据目录进入数据处理模式
    '''

    # print('➡️ 企业制度问答 命令行模式：')
    cmd_run()
