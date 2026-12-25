"""
MySQL QA 系统主模块
该模块实现了基于 BM25 + Softmax 相似度计算的 MySQL 问答系统，
支持交互式输入查询问题并返回对应的答案。
"""

# 导入 BM25 搜索核心类，用于执行文本匹配和相似度计算
from mysql_qa.core_search import Bm25SoftmaxSearch
# 导入数据库初始化函数（用于首次建表/插入测试数据）
from mysql_qa.utils.mysql_client import database_init
# 导入项目统一日志记录器
from base import logger
# 导入 time 模块，用于记录搜索耗时
import time


class MySQLQaSystem:
    """
    MySQL QA 系统主类
    封装了 BM25 搜索引擎的初始化和交互式问答流程，
    提供搜索接口和命令行交互入口。
    """

    def __init__(self):
        """
        初始化 MySQL QA 系统
        创建 Bm25SoftmaxSearch 搜索引擎实例，内部会建立数据库连接
        """
        # 实例化 BM25+Softmax 搜索引擎，该对象内部持有 MySQL 客户端连接
        self.core_search = Bm25SoftmaxSearch()

    def search(self, query: str):
        """
        执行单次问答搜索

        Args:
            query (str): 用户输入的问题文本

        Returns:
            str: 匹配到的答案文本；若未找到匹配结果，返回默认提示语

        处理流程：
            1. 记录搜索开始时间
            2. 调用 BM25 搜索引擎进行相似度匹配
            3. 判断是否命中结果并记录日志
            4. 计算并记录搜索耗时
        """
        # 记录搜索开始时间戳，用于后续耗时统计
        start_time = time.time()
        logger.info(f"开始搜索：{query}")

        # 执行 BM25 搜索匹配
        # 返回元组 (answer, score)，其中 score 为相似度得分，此处用 _ 忽略
        answer, _ = self.core_search.search(query)
        # print('answer--->\n', answer)
        # print('_--->\n', _)

        # 判断搜索结果是否有效
        if answer:
            # 搜索命中，记录答案长度便于监控
            logger.info(f"搜索成功，答案长度：{len(answer)}")
        else:
            # 搜索未命中任何匹配项，记录失败日志并返回兜底提示
            logger.info(f"搜索失败")
            answer = '【SQL QA系统】未找到答案'

        # 计算本次搜索的总耗时（秒）
        process_time = time.time() - start_time
        logger.info(f"搜索结束，耗时：{process_time:.3f}s")

        return answer

    def main(self):
        """
        程序启动入口 - 交互式命令行循环
        持续接收用户输入的问题，调用 search() 获取答案并打印输出。
        输入 'exit' 可退出程序；发生异常时记录日志并安全关闭数据库连接。
        """
        try:
            # 打印欢迎信息和退出提示
            print('\n【欢迎使用MySQL QA系统！（exit退出程序）】')

            # 进入交互式无限循环，直到用户主动输入 exit 退出
            while True:
                # 打印分隔线，提升命令行可读性
                print('\n', '=' * 20)
                # 接收用户输入并去除首尾空白字符
                query = input("请输入问题：").strip()

                # 判断退出条件：用户输入 'exit' 时终止循环
                if query == 'exit':
                    print("程序已退出")
                    break

                # 调用搜索方法获取答案
                answer = self.search(query)
                # 将答案输出到控制台
                print('答案：', answer)

        except Exception as e:
            # 捕获未预期的异常，记录完整堆栈信息到日志
            logger.exception(f"【SQL QA系统】程序异常")
            # 向用户提示异常，避免暴露敏感信息
            print("程序异常，请检查日志")

        finally:
            # 无论正常退出还是异常，都确保关闭数据库连接，防止资源泄漏
            # 关闭数据库连接
            self.core_search.mysql_client.close()


# ==================== 脚本直接执行入口 ====================
if __name__ == '__main__':
    # 【可选】初始化数据库：建表并插入种子数据（仅首次部署或测试时取消注释执行）
    # database_init()

    # 预定义的测试问题列表，可用于批量验证搜索效果（当前未使用，保留备用）
    q_list = [
        '关联子查询的执行顺序是什么', '归一化算法问题',
        'os.path.dirname() 方法有什么作用？',
        '函数和类区别', '什么是张量',
        '特殊符号如何切割'
    ]

    # 实例化 MySQL QA 系统并启动交互式主循环
    MySQLQaSystem().main()  # 程序入口
