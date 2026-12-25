"""
基于 mysql FQA系统的 mysql操作模块

面试重点:
1. 为什么选择mysql存储FAQ数据? ->  标准FAQ，结构固定，数据量少 BM25计算量少（延迟不会太大）
2. 能否用其他的数据库存储FAQ数据？ -》 可以 PostgreSQL Elasticsearch Redis MongoDB
3. 架构设计：Milvus 只当搜索引擎，不当数据仓库 。文本存数据库，Milvus 只存向量和 id。
4. 如何更新mysql中的FAQ数据？ -》 全量（不推荐，删除之前的，重新插入最新的数据）  增量（推荐，只插入或更新最新的数据）  手动更新或定时脚本更新
5. 如何定义高频问答对？ -》 1.业务方直接给的高频问答对  2.绝对命中次数 `hit_count > 100` 算高频  3.相对排名 Top 10% 算高频 4.时间窗口内频率 最近 7 天命中 > 20 次算高频
6. mysql查询效率低，为什么还选择mysql &　并发？ -》 数据量少　异步mysql(aiomysql)  FastAPI天然异步，搭配 aiomysql是最常见的组合。
如果QPS不高（<100），同步 PyMySQL 完全够用，没必要上异步。异步的价值在高并发场景才体现。
QPS: Questions Per Second 每秒查询数，衡量系统处理能力的核心指标——一秒钟能处理多少个请求
你项目里FAQ模块如果 QPS=50，意味着每秒有 50 个用户同时在提问。

RT: Response Time 响应时间（毫秒）

并发数: Concurrency  同时在线的请求数

最大吞吐量: Maximum Throughput 系统在单位时间内能处理的最大数据量或请求数 ——衡量系统的"极限承压能力"。
吞吐量 = 系统在一段时间内 总共处理了多少 最大吞吐量 = 系统在不崩溃的前提下 最多能处理多少
高速公路:
高速公路有 4 个车道（并发数=4）
每辆车通过耗时 2 秒（响应时间=2s）

QPS = 4 / 2 = 2 辆/秒
1小时吞吐量 = 2 × 3600 = 7,200 辆

如果加到 8 个车道：
QPS = 8 / 2 = 4 辆/秒
最大吞吐量翻倍
"""
import pymysql
import pandas as pd
from base import Config, logger, get_abs_path


# pd.set_option('display.max_rows', None)
# pd.set_option('display.max_columns', None)


class MysqlClient:
    def __init__(self, use_db: bool = True):
        """
        :param use_db: 是否使用数据库
        """
        try:
            # 连接对象
            self.conn = pymysql.connect(
                host=Config.MYSQL_HOST,
                port=Config.MYSQL_PORT,
                user=Config.MYSQL_USER,
                password=Config.MYSQL_PASSWORD,
                charset='utf8mb4',
            )
            self.cur = self.conn.cursor()  # 游标对象
            self.table_name = Config.MYSQL_TABLE  # 表名
            self.db_name = Config.MYSQL_DB
            # 正常业务场景才切库；初始化建库前先不切
            if use_db:
                self.conn.select_db(Config.MYSQL_DB)
            else:
                # 创建数据库
                create_db_sql = f"""create database 
                        if not exists {self.db_name}"""
                self.cur.execute(create_db_sql)
                self.conn.commit()
                # 建好库后再切到该库
                self.conn.select_db(Config.MYSQL_DB)
            logger.info(
                f"✅ 连接数据库成功："
                f"{Config.MYSQL_HOST}:{Config.MYSQL_PORT}/{Config.MYSQL_DB}，"
                f"username:{Config.MYSQL_USER}")
        except Exception as e:
            logger.exception(f"❌ 连接数据库失败")
            raise e

    def create_table(self):
        """先删、再建表"""
        try:
            self.cur.execute(
                f"DROP TABLE IF EXISTS `{self.table_name}` ")

            create_sql = f"""
                CREATE TABLE `{self.table_name}` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    subject_name VARCHAR(20),
                    question VARCHAR(1000),
                    answer VARCHAR(1000)
                ) ENGINE=InnoDB;
            """
            self.cur.execute(create_sql)
            self.conn.commit()  # 提交
            logger.info(f"✅ 创建表成功：{self.table_name}")
        except Exception as e:
            logger.exception(f"❌ 创建表失败")
            raise e

    def check_and_reconnect(self):
        """mysql连接会断开（网络波动、超时）
        检查并重连"""
        try:
            self.conn.ping()
        except:
            self.close()
            self.__init__()  # 重新初始化进行连接

    def insert_data(self, csv_path):
        """插入csv文件测试数据"""
        self.check_and_reconnect()  # 重连
        try:
            # 读取数据
            df = pd.read_csv(csv_path)
            # print('df.head()--->\n', df.head())
            data = df.values.tolist()  # [[一条数据], [], ...]
            # print('data--->\n', type(data), data[:5])

            # 插入数据
            insert_sql = (f"INSERT INTO `{self.table_name}` "
                          f"(subject_name, question, answer) "
                          f"VALUES (%s, %s, %s)")
            # 批量插入
            self.cur.executemany(insert_sql, data)
            self.conn.commit()
            logger.info(f"✅ 插入数据成功：{csv_path}")
        except Exception as e:
            logger.exception(f"❌ 插入数据失败")
            raise e

    def fetch_all_questions(self, table_name=Config.MYSQL_TABLE):
        """获取所有问题, 便于和query进行相似度计算"""
        self.check_and_reconnect()  # 重连
        try:
            sql = f"SELECT question FROM `{table_name}`"
            self.cur.execute(sql)
            results = self.cur.fetchall()  # ((问题1str), (问题2str), ...)
            logger.info(f"✅ 获取所有问题成功：{len(results)}")
            return results
        except Exception as e:
            logger.exception(f"❌ 获取所有问题失败")
            raise e

    def fetch_answer(self, question: str):
        """根据一个问题字符串，获取对应的答案"""
        self.check_and_reconnect()  # 重连
        try:
            '''
            表名没有参数化
            sql = f"""SELECT answer 
            FROM `{Config.MYSQL_TABLE}` 
            WHERE question = %s"""
            self.cur.execute(sql, (question,)) # sql参数化
            '''
            # TODO 表名参数化
            safe_table = self.conn.escape_string(Config.MYSQL_TABLE)
            # print('safe_table--->\n', safe_table)
            sql = f"""SELECT answer 
            FROM `{safe_table}` 
            WHERE question = %s"""

            self.cur.execute(sql, (question,))  # TODO 参数化
            result = self.cur.fetchone()  # (答案,)
            logger.info(f"✅ 获取答案成功：{question}")
            return result[0] if result else None
        except Exception as e:
            logger.exception(f"❌ 获取答案失败")
            raise e

    def close(self):
        """关闭连接"""
        self.cur.close()
        self.conn.close()

    def __del__(self):
        """对象回收时自动触发、静默处理"""
        try:
            self.close()
        except:
            pass


# 数据库初始化：建库、建表、插入测试数据
def database_init(
        csv_file_path='mysql_qa/data/policy_faq.csv'
):
    # 先只连接服务器（此时 company_policy 可能还不存在）
    client = MysqlClient(use_db=False)

    # 创建表
    client.create_table()

    # 插入数据
    file_abs_path = get_abs_path(csv_file_path)
    client.insert_data(file_abs_path)


if __name__ == '__main__':
    # TODO 项目数据库初始化
    database_init()

    # # 拓展： \U会报错，需要添加r就不报错了
    # #   让\就是自己这个反斜杠，而不是转义
    # pd.read_csv(r'mysql_qa/data/policy_faq.csv')

    # 测试
    client = MysqlClient()
    all_questions = client.fetch_all_questions()
    print('all_questions--->\n', len(all_questions), all_questions[:2])

    print('=' * 80)
    one_answer = client.fetch_answer(question='用上下文管理器实现函数运行时间的计算?')
    print('one_answer--->\n', one_answer)
