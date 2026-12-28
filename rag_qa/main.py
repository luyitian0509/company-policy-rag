import os

# =============================================================================
# 第一部分：项目导包路径初始化
# =============================================================================
# 将项目根目录添加到 Python 模块搜索路径 sys.path 中
# 目的：无论当前工作目录（CWD）是什么，只要程序启动就能正确导入项目内的模块
# 注意事项：此段代码必须放在程序入口 .py 文件的最顶部，先于所有业务模块导入
# =============================================================================
import sys

current_file = os.path.abspath(__file__)  # 获取当前文件 main.py 的绝对路径
current_dir = os.path.dirname(current_file)  # 获取当前文件所在目录: .../rag_qa/
project_root = os.path.dirname(current_dir)  # 获取工程根目录: .../CompanyPolicyRAG/
sys.path.append(project_root)  # 将工程根目录追加到模块搜索路径列表末尾

# =============================================================================
# 第二部分：业务模块导入
# =============================================================================
# process_documents: 文档加载与分割工具函数（父块-子块两级切分策略）
# VectorStore:       Milvus 向量数据库的封装类（负责向量的增删查）
# RAGSystem:         RAG 检索增强生成系统主类（串联 检索→拼接Prompt→LLM生成）
# Config:            全局配置单例（路径、模型参数、制度类别列表等）
# logger:            统一日志记录器
# get_abs_path:      将相对项目根目录的路径转换为绝对路径的工具函数
# =============================================================================
from rag_qa.core.process_documents import process_documents
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
from base import Config, logger, get_abs_path


# =============================================================================
# 第三部分：主入口函数 main()
# =============================================================================
def main(query_mode=True, data_path=Config.DATA_DIR):
    '''企业制度智能问答系统主入口函数，支持两种运行模式：

    模式一（数据处理模式, query_mode=False）：
        RAG 离线流程 —— 文档加载 → 两级分割(父/子块) → 向量化 → 存入 Milvus 向量库
        遍历 Config.VALID_SOURCES 中的每个制度类别目录，逐一处理其中的文档文件。

    模式二（交互式查询模式, query_mode=True, 默认）：
        RAG 在线流程 —— 接收用户输入问题 → 向量检索相关文档片段 → 拼接 Prompt
        → 调用 LLM 生成最终答案 → 在终端打印结果，循环直至用户输入 'exit' 退出。

    :param query_mode: 运行模式标识
        - True  (默认): 进入交互式查询模式（在线 RAG 问答）
        - False:        进入数据处理模式（离线文档入库）
    :param data_path:  数据处理模式下，文档存放的根目录路径（相对于项目根目录）
        默认值: Config.DATA_DIR，例如 "rag_qa/data"
    :return: None（函数执行完毕后自然返回）
    '''

    # ---------------------------------------------------------------------
    # 一、数据处理模式 (query_mode=False) —— RAG 离线文档入库流程
    # 核心步骤：初始化向量库 → 遍历制度类别目录 → 加载/分割文档 → 向量化 → 存储
    # ---------------------------------------------------------------------
    if not query_mode:
        logger.info('进入数据处理模式（RAG的离线流程）')

        # ---- 步骤 1：初始化向量存储对象 ----
        # VectorStore() 内部会连接 Milvus 数据库，创建集合（Collection）
        # 此处仅使用其「写入/添加文档」功能，不使用检索功能
        try:
            vector_store = VectorStore()
        except Exception:
            # 初始化失败通常原因：Milvus 服务未启动、数据库不存在、连接配置错误
            logger.exception('向量存储检索对象初始化失败')
            return  # 向量库不可用时，整个数据处理流程无法继续，提前退出
            # raise Exception('向量存储检索对象初始化失败，检查milvus！')

        # ---- 步骤 2：遍历各制度类别数据目录，逐一处理文档 ----
        # 初始化文档块计数器，用于最终统计入库总量
        total_chunks_added = 0  # 累计存入向量库的子块(Document)总数
        # Config.VALID_SOURCES 示例值: ["ai", "java", "test", "ops", "bigdata"]
        for sourse in Config.VALID_SOURCES:

            # ---- 2.1 拼接当前制度类别的文档数据目录绝对路径 ----
            # 最终路径示例: D:\software\res\EduRAGCode\CompanyPolicyRAG\rag_qa\data\expense_data
            # 将 data_path（如 "rag_qa/data"）与制度类别名（如 "expense"）拼接为 "{sourse}_data"
            data_abs_path = get_abs_path(f'{data_path}/{sourse}_data')
            logger.info(f'数据处理模式，正在处理目录 {data_abs_path}')

            # ---- 2.2 校验路径合法性 ----
            # 双重检查：必须是绝对路径 且 该目录在文件系统中实际存在
            # 若校验失败则跳过该制度类别，避免后续 process_documents 报错
            if not os.path.isabs(data_abs_path) or not os.path.exists(data_abs_path):
                logger.warning(f'{data_abs_path} 不是绝对路径 或 路径不存在')
                # 注：此处未使用 continue，而是用 else 分支包裹处理逻辑
            else:
                # ---- 2.3 加载并分割文档 ----
                # process_documents() 内部流程：
                #   a) 遍历目录下所有文件（支持 pdf/docx/txt/md 等格式）
                #   b) 使用对应 Loader 提取文本内容
                #   c) 两级切分：父块(PARENT_CHUNK_SIZE) → 子块(CHILD_CHUNK_SIZE)
                #   d) 子块间保留 CHUNK_OVERLAP 字符的重叠，保障语义连贯性
                #   e) 返回所有子块 [Document] 列表（每个 Document 含 page_content + metadata）
                try:
                    chunks = process_documents(
                        data_abs_path,  # 待处理的文档目录路径
                        parent_chunk_size=Config.PARENT_CHUNK_SIZE,  # 父块大小（如 2000 字符）
                        child_chunk_size=Config.CHILD_CHUNK_SIZE,  # 子块大小（如 500 字符）
                        chunk_overlap=Config.CHUNK_OVERLAP  # 子块间重叠大小（如 50 字符）
                    )

                    # 如果目录下无有效文档或解析结果为空列表，记录警告并跳过
                    if not chunks:
                        logger.warn(f"目录{data_abs_path}未发现有效文档或处理结果为空")
                    else:
                        # ---- 2.4 向量化并存入 Milvus 向量库 ----
                        # add_documents() 内部流程：
                        #   a) 调用 Embedding 模型将每个 Document.page_content 转为向量
                        #   b) 将 向量 + metadata（制度类别、父块ID、文件名等）写入 Milvus Collection
                        vector_store.add_documents(chunks)
                        total_chunks_added += len(chunks)  # 累加本次成功入库的文档块数
                        logger.info(f"成功处理目录 {data_abs_path}，"
                                    f"添加了 {len(chunks)} 个文档块")
                except Exception:
                    # 单个制度类别目录处理异常不影响其他制度类别，仅记录错误日志后继续循环
                    logger.exception(f'目录 {data_abs_path} 处理异常')

        # 所有制度类别处理完毕，输出总计信息
        logger.info(f'数据处理完成，共添加 {total_chunks_added} 个文档块')

    # ---------------------------------------------------------------------
    # 二、交互式查询模式 (query_mode=True, 默认) —— RAG 在线问答流程
    # 核心步骤：初始化 RAGSystem → 循环接收问题 → 检索+生成 → 打印答案
    # ---------------------------------------------------------------------
    else:
        logger.info('进入交互式查询模式（RAG的在线流程）')

        # ---- 步骤 1：创建 RAG 系统对象 ----
        # RAGSystem() 初始化时会：
        #   a) 加载 LLM（大语言模型）连接配置
        #   b) 初始化 Embedding 模型
        #   c) 连接 Milvus 向量库（检索功能）
        #   d) 准备 Prompt 模板（检索结果 + 用户问题 → 最终 Prompt）
        try:
            rag_system = RAGSystem()
        except Exception:
            logger.exception('RAG系统对象初始化失败')
            # 初始化失败时无法进行任何问答，打印错误提示后退出函数
            print("错误：无法初始化 RAG 系统，无法进入查询模式。")
            return

        # ---- 步骤 2：进入交互式问答循环 ----
        # valid_sources: 支持的制度类别过滤列表，如 ["ai", "java", "test", "ops", "bigdata"]
        valid_sources = Config.VALID_SOURCES
        print("\n欢迎使用 企业制度智能问答 交互式查询系统！")

        # while True 无限循环：持续接收用户输入，直到输入 'exit' 主动退出
        while True:
            # ---- 获取用户问题 ----
            query = input("\n请输入您的问题（或输入 'exit' 退出系统）：")

            # ---- 系统退出判断 ----
            # 用户输入 'exit'（不区分大小写）时，打印感谢语并 return 退出整个查询循环
            if query.lower() == 'exit':
                print("感谢使用 企业制度智能问答 交互式查询系统！")
                return  # 退出 main() 函数，程序正常结束

            # ---- 步骤 3：获取用户选择的制度类别过滤类别 ----
            # 用户可指定单一制度类别（如 "ai"），也可直接回车跳过（默认全部制度类别检索）
            # strip().lower(): 去除首尾空格并转为小写，统一匹配标准
            source_filter_input = input(
                f"请输入制度类别{valid_sources}，直接回车默认全部：").strip().lower()

            source_filter = None  # 默认值 None 表示不按制度类别过滤，检索全部制度类别
            if source_filter_input in valid_sources:
                # 用户输入了有效制度类别名 → 设置过滤条件
                source_filter = source_filter_input
            else:
                # 输入无效（拼写错误、回车为空等）→ 记录警告，保持 None 不过滤
                if source_filter_input:  # 非空才警告（回车为空视为正常默认行为）
                    logger.warn(f'无效的制度类别 {source_filter_input}')
                    print(f"输入的制度类别 {source_filter_input} 无效，将使用默认值。")

            # ---- 步骤 4：调用 RAG 系统生成答案 ----
            # rag_system.generate_answer(query, source_filter) 内部流程：
            #   a) 将 query 向量化（Embedding）
            #   b) 在 Milvus 中检索 Top-K 最相似文档子块（可按 source 过滤制度类别）
            #   c) 获取子块对应的父块，拼接完整上下文
            #   d) 用 Prompt 模板整合：系统指令 + 检索上下文 + 用户问题
            #   e) 调用 LLM 生成最终回答文本
            try:
                answer = rag_system.generate_answer(query, source_filter)
                # 格式化打印问答结果
                print("-" * 30)  # 分隔线，增强可读性
                print(f"问题: {query}")  # 用户原始问题
                print(f'制度类别: {source_filter}')  # 过滤制度类别（None 表示全部）
                print(f"回答: {answer}")  # LLM 生成的最终答案
                print("-" * 30)  # 结束分隔线
            except Exception:
                # RAG 流程中任何环节出错（LLM 超时、向量库断连等）
                # 捕获异常避免整个查询循环崩溃，给用户友好提示
                logger.exception(f'问题 {query} RAG系统处理异常')
                print(f"抱歉，处理您的问题时遇到了错误，请稍后重试或联系管理员"
                      f"{Config.CUSTOMER_SERVICE_PHONE}。\n")


# =============================================================================
# 第四部分：命令行参数解析入口 cmd_run()
# =============================================================================
'''命令行模式：通过 argparse 解析命令行参数，控制程序以不同模式启动
使用示例：
    python main.py                          → 默认进入交互式查询模式
    python main.py --data                   → 进入数据处理模式（默认数据目录）
    python main.py --data --dir ./my_docs   → 进入数据处理模式（指定目录）
    python main.py --help                   → 查看完整帮助信息
'''


def cmd_run():
    import argparse  # Python 标准库，用于解析命令行参数
    print('➡️ 企业制度问答 命令行模式：')

    # ---- 步骤 1：定义程序描述文本（出现在 --help 输出的顶部） ----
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
    # epilog: 出现在 --help 输出的底部（帮助信息的结尾附加说明）
    epilog = f'感谢使用企业制度智能问答系统！如有问题请联系管理员: {Config.CUSTOMER_SERVICE_PHONE}'

    # ---- 步骤 2：创建 ArgumentParser 实例 ----
    # formatter_class=RawDescriptionHelpFormatter: 保留 description 中的缩进和换行格式
    parser = argparse.ArgumentParser(
        description=description,  # 帮助信息的描述段落
        epilog=epilog,  # 帮助信息的结尾段落
        formatter_class=argparse.RawDescriptionHelpFormatter  # 不自动折叠多行文本
    )

    # ---- 步骤 3：注册 --data 布尔标志参数 ----
    # 用户输入 --data 时，args.data = True；未输入时，args.data = False
    # 用于切换「数据处理模式」与「查询模式」
    parser.add_argument(
        '--data',  # 命令行参数名，使用时写作 --data
        action='store_true',  # 布尔开关：出现即为 True，未出现即为 False
        help='进入RAG数据处理模式(离线模式)'  # --help 中显示的参数说明
    )
    '''action='store_true' 的行为说明：
    1. 当命令行中出现 --data  → 自动将 args.data 设为 True
    2. 当命令行中未出现 --data → 自动将 args.data 设为 False（默认值）
    '''

    # ---- 步骤 4：注册 --dir 路径参数（仅在 --data 模式下有意义） ----
    # type 使用 lambda 表达式实现：同时支持相对路径和绝对路径的自动转换
    # default 为 Config.DATA_DIR，用户不指定时自动使用配置中的默认数据目录
    parser.add_argument(
        '--dir',  # 命令行参数名
        type=lambda p: os.path.abspath(os.path.expanduser(p)),  # 路径规范化转换函数
        default=Config.DATA_DIR,  # 默认数据目录的绝对路径
        help='在--data模式下 输入数据目录的路径 进行数据处理'
    )
    '''type 中 lambda 的两步路径处理逻辑：
    1. os.path.expanduser(p)
       → 将路径中的 '~' 替换为当前用户家目录（Linux: /home/user, Windows: C:\\Users\\user）
       → 例如 "~/Documents/data" → "/home/user/Documents/data"
    2. os.path.abspath(...)
       → 内部先调用 os.path.isabs() 判断是否已为绝对路径
       → 若已是绝对路径则原样返回；若为相对路径则基于 os.getcwd() 拼接为绝对路径
       → 确保后续代码拿到的永远是绝对路径，避免工作目录不同导致的路径错误
    '''

    # ---- 步骤 5：执行参数解析，获取 Namespace 对象 ----
    # parser.parse_args() 会解析 sys.argv[1:] 中的命令行参数
    # 若参数不合法或用户输入了 --help/--h，argparse 会自动打印帮助并 sys.exit(0)
    args = parser.parse_args()
    print('args.data--->\n', args.data, '\nargs.dir--->\n', args.dir)  # 调试输出：查看解析后的参数值

    # ---- 步骤 6：根据解析结果调用主函数 main() ----
    # query_mode=(not args.data):
    #   - 未指定 --data → args.data=False → query_mode=True → 进入查询模式
    #   - 指定了 --data → args.data=True  → query_mode=False → 进入数据处理模式
    # data_path=args.dir: 将用户指定的数据目录路径传递给 main()
    main(
        query_mode=(not args.data),  # 布尔取反：有 --data 参数时关闭查询模式
        data_path=args.dir  # 传递（可能经用户指定的）数据目录绝对路径
    )


# =============================================================================
# 第五部分：程序入口
# =============================================================================
if __name__ == '__main__':
    '''程序启动入口
    当前采用「命令行模式」cmd_run()，通过 argparse 参数决定运行哪种模式。
    
    以下为被注释掉的历史启动方式（开发调试用），按需取消注释即可：
    '''

    # 【方式一】数据处理模式（硬编码调用）
    # 前置条件：Milvus 数据库必须已启动，且目标 database（如 "policy_rag_db"）已提前创建
    # 配置文件中 database_name = policy_rag_db
    # print('➡️ 企业制度问答 数据处理模式：')
    # main(query_mode=False)

    # 【方式二】交互式查询模式（硬编码调用）
    # 直接运行进入问答循环，无需命令行参数
    # rag_eg: 请你详细的给我介绍一下差旅费报销制度
    # print('➡️ 企业制度问答 QA查询模式：')
    # main(query_mode=True)

    # 【方式三】命令行模式（当前使用）
    # 通过 --data / --dir 等参数灵活控制运行模式和数据路径
    cmd_run()
