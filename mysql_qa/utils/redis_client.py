"""
面试可能问到的问题?
redis概念, 作用, 数据类型, 在你的项目中如何使用redis



Redis 客户端封装模块

职责：
    为企业制度智能问答项目提供统一的 Redis 缓存操作接口，包括：
    - 通用数据的序列化存取（set_data / get_data）
    - 问答结果的专用存取（set_answer / get_answer）
    - 缓存清理（clear_all_data）

设计说明：
    1. 连接配置从 base.Config 中读取，避免硬编码敏感信息。
    2. decode_responses=True 让 Redis 返回 str 而非 bytes，简化上层调用。
    3. set_data/get_data 使用 json 序列化，支持存储复杂 Python 对象（dict、list 等）。
    4. set_answer/get_answer 存储纯字符串答案，无需 json 序列化，key 带 'answer:' 前缀隔离命名空间。
    5. 所有写操作均设置 TTL（过期时间），防止缓存无限增长。
"""

import redis
import json
# 从项目基础配置模块导入配置项和日志器
# Config: 包含 REDIS_HOST / REDIS_PORT / REDIS_PASSWORD / REDIS_DB / REDIS_TTL 等属性
# logger: 统一的项目日志记录器（带文件输出 + 控制台输出）
from base import Config, logger


class RedisClient:
    """
    Redis 客户端类 —— 单例风格的轻量封装

    使用方式：
        client = RedisClient()
        client.set_data("cache_key", {"foo": "bar"})
        value = client.get_data("cache_key")
        client.set_answer("什么是RAG", "RAG是检索增强生成...")

    注意事项：
        - 每次实例化都会尝试建立新的 TCP 连接（非连接池）。
        - 对象销毁时自动关闭连接（__del__ 钩子）。
        - 所有操作失败时抛出异常，由调用方决定如何处理。
    """

    def __init__(self):
        """
        初始化 Redis 连接

        参数：
            无（所有连接参数从 Config 中读取）

        配置项说明：
            REDIS_HOST     : Redis 服务器地址，如 '127.0.0.1' 或 'redis'（Docker 网络名）
            REDIS_PORT     : Redis 服务端口，默认 6379
            REDIS_PASSWORD : 连接密码，无密码时为空字符串 ''
            REDIS_DB       : 使用的数据库编号（0~15），默认 0
            decode_responses=True :
                关键配置！
                默认 False 时返回 bytes，需要手动 .decode()
                设为 True 后，get 操作直接返回 str 类型
                注意：若存储非 UTF-8 安全数据（如 pickle 二进制），不要开启此项

        异常：
            redis.exceptions.ConnectionError : 网络不通、服务未启动
            redis.exceptions.AuthenticationError : 密码错误
            redis.exceptions.RedisError : 其他 Redis 协议错误
        """
        try:
            # 创建 Redis 客户端实例（此时才真正发起 TCP 连接）
            # self.属性名 = 属性值 = 类名()
            self.client = redis.Redis(
                host=Config.REDIS_HOST,  # 服务器主机地址
                port=Config.REDIS_PORT,  # 服务器端口
                password=Config.REDIS_PASSWORD,  # 认证密码
                db=Config.REDIS_DB,  # 数据库索引
                decode_responses=True  # 返回 str 而非 bytes
            )
            # 连接成功记录日志（包含主机和端口便于排查问题）
            logger.info(f"✅ Redis连接成功："
                        f"{Config.REDIS_HOST}:"
                        f"{Config.REDIS_PORT}")
        except Exception as e:
            # 连接失败：记录完整异常堆栈，然后向上抛出
            # 使用 exception 而非 error 是因为它会自动附带 traceback
            logger.exception(f"❌ Redis连接失败")
            raise e  # 保留原始异常，让调用方感知到连接不可用

    def set_data(self, key: str, value):
        """
        通用数据存储方法 —— 将任意可 JSON 序列化的 Python 对象写入 Redis

        为什么需要 json.dumps？
            Redis 只能存储字符串（或二进制），不能直接存 Python 的 dict/list/tuple 等。
            因此必须先序列化为 JSON 字符串再写入。

        json.dumps 支持的 Python → JSON 类型映射：
            ┌─────────────────────┬──────────────────────────┐
            │ Python 类型         │ JSON 类型                │
            ├─────────────────────┼──────────────────────────┤
            │ dict                │ 对象 {}                  │
            │ list / tuple        │ 数组 []                  │
            │ str                 │ 字符串 "..."             │
            │ int / float         │ 数字（支持负数、小数）    │
            │ True / False        │ true / false（小写）     │
            │ None                │ null                     │
            └─────────────────────┴──────────────────────────┘

        ensure_ascii=False 的作用：
            默认 True 时，非 ASCII 字符（如中文）会被转义为 \\uXXXX：
                json.dumps({"name": "张三"})
                → '{"name": "\\u5f20\\u4e09"}'

            设为 False 后，中文直接输出：
                json.dumps({"name": "张三"}, ensure_ascii=False)
                → '{"name": "张三"}'

            好处：可读性强、存储体积更小（不膨胀 6 倍）。

        参数：
            key   (str): Redis 中的键名，建议用 '业务:标识' 格式，如 'qa:1001'
            value      : 任意可 json.dumps 的 Python 对象（dict/list/str/int/float/bool/None）

        返回值：
            None（成功时静默，失败时抛异常）

        异常：
            TypeError : value 中包含不可序列化的对象（如 datetime、自定义类实例）
            redis.RedisError : Redis 写入失败（连接断开、内存溢出等）

        注意：
            读取时用 get_data()，它会自动 json.loads 还原为 Python 对象。
        """
        try:
            # 将 Python 对象序列化为 JSON 字符串后写入 Redis
            # ex 参数设置键的过期时间（秒），由 Config.REDIS_TTL 统一管理
            self.client.set(
                name=key,  # 键名
                value=json.dumps(value, ensure_ascii=False),  # JSON 序列化，保留中文
                ex=Config.REDIS_TTL  # TTL 过期时间（秒），如 3600=1小时
            )
            logger.info(f"✅ 存储数据成功：{key}")
        except Exception as e:
            logger.exception(f"❌ 存储数据失败")
            raise e

    def get_data(self, key: str):
        """
        通用数据读取方法 —— 从 Redis 读取并反序列化回 Python 对象

        工作流程：
            1. self.client.get(key) → 从 Redis 取出 JSON 字符串（str）或 None
            2. json.loads(...) → 将 JSON 字符串还原为 Python 对象

        参数：
            key (str): 要查询的 Redis 键名

        返回值：
            任意 Python 对象（与 set_data 存入的类型一致），或 None（键不存在/已过期）

        异常：
            json.JSONDecodeError : 存储的值不是合法 JSON（可能被其他程序篡改）
            redis.RedisError     : Redis 读取失败

        注意：
            - key 不存在时 Redis 返回 None，此时直接返回 None，不会触发 json.loads
            - 若之前用 set_answer 存储的纯文本，不能用此方法读取（它不是 JSON 格式）
        """
        try:
            # 从 Redis 获取值（decode_responses=True，所以返回 str 或 None）
            value = self.client.get(key)
            if value:
                # 值存在 → JSON 反序列化为 Python 对象
                logger.info(f"✅ 获取数据成功：{key}")
                return json.loads(value)
            else:
                # 值不存在（key 未写入或已过期）→ 返回 None，让调用方决定降级策略
                logger.info(f"❌ 获取数据失败（key不存在或已过期）：{key}")
                return None
        except Exception as e:
            logger.exception(f"❌ 获取数据失败（key={key}）")
            raise e

    def set_answer(self, query: str, answer: str):
        """
        专用方法 —— 存储问答对的答案

        与 set_data 的区别：
            1. answer 是纯文本字符串（大模型生成的自然语言），无需 json 序列化。
               直接用 self.client.set(name, value=str) 即可存储。
            2. key 自动添加 'answer:' 前缀，形成命名空间隔离：
               - 通用缓存数据：'qa:1001'、'embedding:xxx' 等
               - 问答结果缓存：'answer:什么是RAG'
               这样 clear 或监控时可以按前缀区分。
            3. query 作为 key 的一部分 → 相同问题天然命中缓存（幂等设计）。

        参数：
            query  (str): 用户的问题原文，将作为 key 的一部分
            answer (str): 大模型生成的回答文本

        返回值：
            None

        异常：
            redis.RedisError : Redis 写入失败

        注意：
            - query 中若包含特殊字符（空格、中文、标点），Redis key 均支持，无需额外编码。
            - 若 query 超长，Redis key 没有硬性长度限制，但过长的 key 影响性能，建议截断。
        """
        try:
            # 纯字符串直接存入，不经过 json.dumps（因为 answer 本身就是 str）
            # key 格式：'answer:{原始问题}'，实现问答结果的缓存命中
            self.client.set(
                name=f'answer:{query}',  # 带命名空间前缀的键
                value=answer,  # 纯文本答案，直接存储
                ex=Config.REDIS_TTL  # 过期时间（秒），防止缓存膨胀
            )
            logger.info(f"✅ 存储答案成功：{query[:50]}")  # 日志中截断，避免超长问题刷屏
        except Exception as e:
            logger.exception(f"❌ 存储答案失败")
            raise e

    def get_answer(self, query: str):
        """
        专用方法 —— 获取问答对的答案缓存

        工作流程：
            1. 拼接 key = f'answer:{query}'
            2. 从 Redis 查询该 key
            3. 命中 → 直接返回答案字符串（因为存入时就是 str，无需反序列化）
            4. 未命中 → 返回 None，调用方应继续走大模型推理流程

        参数：
            query (str): 用户的问题原文（必须与存储时完全一致，包括空格和标点）

        返回值：
            str  : 缓存命中的答案文本
            None : 缓存未命中（key 不存在或已过期）

        异常：
            redis.RedisError : Redis 读取失败

        典型调用模式（在业务层）：
            cached_answer = redis_client.get_answer(question)
            if cached_answer:
                return cached_answer  # 缓存命中，跳过 LLM 调用，节省 Token 和耗时
            else:
                answer = llm.generate(question)  # 缓存未命中，走大模型
                redis_client.set_answer(question, answer)  # 回填缓存
                return answer
        """
        try:
            # 按 'answer:{query}' 格式查询缓存
            answer = self.client.get(f'answer:{query}')
            if answer:
                # 命中缓存：answer 是 str（decode_responses=True 保证）
                logger.info(f"✅ 获取答案成功：{query[:50]}")
                return answer
            else:
                # 未命中：key 不存在或已过期，需要调用方降级处理
                logger.info(f"❌ 获取答案失败（未命中缓存）：{query[:50]}")
                return None
        except Exception as e:
            logger.exception(f"❌ 获取答案失败")
            raise e

    def clear_all_data(self):
        """
        清空当前数据库中的所有键值对

        使用场景：
            - 开发/测试环境重置缓存
            - 系统升级后需要清除旧格式的缓存数据
            - 内存不足时紧急释放

        警告：
            flushdb() 会删除当前 db 编号下的所有数据，不可撤销！
            生产环境慎用，建议改用 scan + delete 按前缀清理。

        参数：
            无

        返回值：
            None

        异常：
            redis.RedisError : Redis 命令执行失败
        """
        try:
            # 清空当前选中的数据库（仅 REDIS_DB 编号对应的库，不影响其他 db）
            self.client.flushdb()
            logger.info(f"✅ 清空当前数据库（db={Config.REDIS_DB}）所有缓存数据成功")
        except Exception as e:
            logger.exception(f"❌ 清空缓存数据失败")
            raise e

    def __del__(self):
        """
        析构函数 —— 对象销毁时自动关闭 Redis 连接

        触发时机：
            - 局部作用域中 client 变量超出作用域
            - 程序结束时解释器回收对象
            - 显式 del client

        注意：
            - __del__ 不是确定性的（Python 不保证何时调用），不要依赖它做业务逻辑。
            - 用 try/except 包裹是因为：
                1. 如果 __init__ 失败（self.client 未创建），这里会报 AttributeError
                2. 程序异常退出时，底层 socket 可能已关闭，close() 会报错
            - 生产环境更推荐使用连接池（redis.ConnectionPool）+ 显式管理生命周期。
        """
        try:
            self.client.close()  # 释放 TCP 连接和底层 socket 资源
        except Exception:
            # 静默忽略：对象销毁阶段不应抛出异常（会导致解释器打印警告）
            pass


# ==================== 模块自测入口 ====================
# 直接运行此文件时执行测试逻辑，验证 Redis 连接和各方法是否正常工作
if __name__ == '__main__':
    # 测试 1：清空数据库（重置环境）
    # RedisClient().clear_all_data()

    # 测试 2：通用数据的存取（JSON 序列化路径）
    # RedisClient().set_data('1+1', '2')
    # print(RedisClient().get_data('1+1'))  # 预期输出: 2

    # 测试 3：存储复杂对象（dict/list）
    # RedisClient().set_data('meta', {"id": 1, "tags": ["RAG", "NLP"]})
    # print(RedisClient().get_data('meta'))   # 预期输出: {'id': 1, 'tags': ['RAG', 'NLP']}

    # 测试 4：问答缓存的存取（纯字符串路径）
    RedisClient().set_answer('1+1', '2')
    print(RedisClient().get_answer('1+1'))  # 预期输出: 2
