"""
向量存储与检索核心模块 (vector_store.py)

本模块实现了基于 Milvus 向量数据库的文档存储、混合检索和重排序功能。
核心流程：
  1. 使用 BGE-M3 模型将文本转化为稠密向量（语义检索）和稀疏向量（关键词检索）
  2. 将向量和元数据存入 Milvus 集合
  3. 检索时执行混合检索（稠密+稀疏），通过加权排序器融合结果（粗排）
  4. 使用 BGE-Reranker 交叉编码器对候选文档进行精排（重排序）
  5. 返回最相关的父文档列表供下游 RAG 问答使用
"""

# 导入 sys 和 torch：sys 用于路径操作，torch 用于检测设备（CPU/GPU）
import sys, torch
import numpy as np
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值（MD5 32位十六进制字符串）
import hashlib
# 导入 Milvus 相关类：
#   MilvusClient - Milvus 数据库的客户端连接对象
#   DataType - 字段数据类型枚举（VARCHAR、FLOAT_VECTOR、SPARSE_FLOAT_VECTOR 等）
#   AnnSearchRequest - 近似最近邻(ANN)搜索请求对象，用于构建单路检索
#   WeightedRanker - 加权排序器，用于融合多路检索结果
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类（来自 LangChain），用于创建标准化的文档对象（包含 page_content 和 metadata）
from langchain_core.documents import Document
# 导入 BGE-M3 模型嵌入函数，该函数可同时生成：
#   - 稠密向量（dense embedding）：捕捉语义信息，用于相似度检索
#   - 稀疏向量（sparse embedding）：捕捉关键词信息，用于精确匹配
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 CrossEncoder（交叉编码器），用于接入 BGE-Reranker 重排序模型
#   该模型将 query 和 doc 拼接后输入，输出相关性分数
from sentence_transformers import CrossEncoder

# 导入项目基础配置、日志工具、绝对路径获取函数
from base import Config, logger, get_abs_path
# 导入 process_documents 函数：负责从指定目录加载文档文件并进行文本分割（分块）
from rag_qa.core.process_documents import process_documents


class VectorStore:
    """
    向量存储与检索的核心类。

    职责：
      - 连接 Milvus 向量数据库
      - 管理集合（Collection）的创建、加载和结构定义
      - 将文档（子块）向量化后入库
      - 执行混合检索（稠密向量 + 稀疏向量）+ 重排序（精排）
      - 返回最终相关的父文档列表

    依赖模型：
      - BGE-M3：多语言、多粒度嵌入模型，同时输出稠密和稀疏向量
      - BGE-Reranker-Large：交叉编码器重排序模型，用于精排
    """

    def __init__(self,
                 host=Config.MILVUS_HOST,
                 port=Config.MILVUS_PORT,
                 database=Config.MILVUS_DATABASE,
                 collection=Config.MILVUS_COLLECTION,
                 ):
        """
        初始化 VectorStore 实例。

        :param host: Milvus 服务的主机地址（默认从配置文件读取）
        :param port: Milvus 服务的端口号
        :param database: Milvus 中的数据库名称
        :param collection: Milvus 中向量集合（表）的名称

        初始化步骤：
          1. 创建 Milvus 客户端连接
          2. 检测设备类型（GPU/CPU）
          3. 加载 BGE-M3 嵌入模型
          4. 加载 BGE-Reranker 重排序模型
          5. 获取稠密向量维度
          6. 创建或加载向量集合
        """

        # 步骤1：创建 Milvus 客户端
        # 配了 milvus.uri（本地 .db 文件）时走 milvus-lite，无需 Docker；
        # 否则连接 http://host:port 上的 Milvus 服务，并指定 db_name
        self.is_lite = bool(Config.MILVUS_LITE_PATH)
        if self.is_lite:
            logger.info(f'使用 milvus-lite 本地文件库: {Config.MILVUS_LITE_PATH}')
            self.client = MilvusClient(uri=Config.MILVUS_LITE_PATH)
        else:
            # uri 格式为 'http://host:port'，db_name 指定要操作的数据库
            self.client = MilvusClient(
                uri=f'http://{host}:{port}',
                db_name=database
            )
        # 保存当前操作的集合名称，后续所有 CRUD 操作都基于此名称
        self.collection_name = collection  # milvus集合名称

        # 步骤2：自动检测是否有可用的 GPU（CUDA）
        # 如果有 GPU 则使用 'cuda'，否则回退到 'cpu'
        # GPU 可以显著加速模型推理（嵌入生成、重排序计算）
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"  # windows
        # self.device = "mps" if torch.mps.is_available() else "cpu"  # mac M芯片
        self.device = Config.DEVICE  # 备选：从配置文件强制指定设备
        logger.info(f"Using device: {self.device}")

        # 步骤3：初始化 BGE-M3 嵌入模型
        # BGEM3EmbeddingFunction 封装了模型加载和向量化逻辑
        # use_fp16: 在 GPU 上使用 FP16（半精度）可节省显存、加速推理，精度损失可忽略
        self.embedding_function = BGEM3EmbeddingFunction(
            Config.EMBEDDING_MODEL_PATH,  # 模型本地文件路径
            device=self.device,  # 运行设备：cpu 或 cuda
            # 如果使用gpu 就使用16位半精度稠密向量 默认fp32（单精度）
            use_fp16=(self.device == "cuda")
        )

        # 步骤4：初始化 BGE-Reranker 重排序模型（交叉编码器）
        # CrossEncoder 接收 [query, document] 配对输入，输出相关性得分
        # max_length 控制输入截断长度，bge-reranker-large 支持 8192 tokens
        self.reranker = CrossEncoder(
            Config.RERANK_MODEL_PATH,  # 重排序模型本地文件路径
            device=self.device,  # 运行设备：cpu 或 cuda
            # max_length=512, # 最大长度 bge-reranker-large支持8192
        )

        # 步骤5：获取 BGE-M3 稠密向量的维度（如 1024 维）
        # 该维度必须与 Milvus 集合中 dense_vector 字段的 dim 一致

        self.dense_dim = self.embedding_function.dim['dense']

        # 步骤6：创建或加载向量库集合（表），确保集合存在且已加载到内存
        self._create_or_load_collection()

    def _test_INIT(self):
        """
        测试方法：验证初始化是否成功。
        检查项：集合列表、设备类型、稠密向量维度。
        """
        print("测试 ➡️ 初始化功能")
        # 列出当前数据库中的所有集合，确认连接正常
        print(self.client.list_collections())
        # 打印当前使用的计算设备
        print(self.device)
        # VectorStore._test_BGE_M3()
        # VectorStore._test_BGE_RERANKER_LARGE()

        print(type(self.embedding_function.dim), self.embedding_function.dim)
        # 打印稠密向量维度，确认与模型配置一致
        print(self.dense_dim)

    def _test_BGE_M3(self):
        """
        测试方法：验证 BGE-M3 模型能否正确批量生成稠密和稀疏向量。
        输出包括：向量结构、维度、COO/CSR 稀疏矩阵格式细节。
        """
        print("测试 ➡️ BGE-M3模型批量产生向量")
        # 准备测试文本（3条不同主题的短文本）
        texts = [
            "需要劳动合同、医疗诊断证明、工伤认定申请表",
            "需要身份证、户口本、结婚证",
            "需要租房合同、房东身份证"
        ]
        # 调用嵌入函数，返回字典：{'dense': [list], 'sparse': [CSR_matrix]}
        embeddings = self.embedding_function(texts)
        print('-' * 20, '输出的向量的细节➡️ ：')
        print('0. embeddings:', embeddings)
        print('1. embeddings.keys:', embeddings.keys())
        print('2. 稠密向量数量:', len(embeddings['dense']))
        print('3. 一个稠密向量:', len(embeddings['dense'][0]), embeddings['dense'][0])
        print('4. 稀疏向量矩阵:', embeddings['sparse'])
        # COO格式: Coordinate，坐标格式  (行号, 列号, 值)  单条向量时，行号全是 0，可以省略，退化为(索引, 值)对
        print('5. 第一个稀疏向量的COO格式:', embeddings['sparse'][0])
        # CSR格式: Compressed Sparse Row，压缩稀疏行  COO 里每个元素都存行号很浪费（同一行的元素行号重复）。CSR 把行号 压缩成一个行指针数组
        print('6. 第一个稀疏向量的CSR格式:', embeddings['sparse'][0].tocsr())
        # print('6. 第一个稀疏向量的CSR格式:', embeddings['sparse'][[0]])
        # print('7. 第1个稀疏向量的列号列表:', embeddings["sparse"][[0]].indices)
        print('7. 第1个稀疏向量的列号列表:', embeddings["sparse"][0].tocsr().indices)
        # print('8. 第1个稀疏向量的权重列表:', embeddings["sparse"][[0]].data)
        print('8. 第1个稀疏向量的权重列表:', embeddings["sparse"][0].tocsr().data)
        print('-' * 20)

    def _test_BGE_RERANKER_LARGE(self):
        """
        测试方法：验证 BGE-Reranker 交叉编码器能否正确计算 query-doc 相关性分数并排序。
        逻辑：将 query 与每个候选 doc 拼接 → 模型输出分数 → 按分数降序排列。
        """
        print("测试 ➡️ BGE-RERANKER-LARGE模型")
        # 你的问题（查询文本）
        query = "工伤认定需要什么材料？"
        # 候选文档列表（模拟检索返回的文档）
        docs = [
            "需要劳动合同、医疗诊断证明、工伤认定申请表",
            "需要身份证、户口本、结婚证",
            "需要租房合同、房东身份证"
        ]
        # 构造嵌套列表，每个元素是一个 [query, doc] 配对，作为 CrossEncoder 的输入格式
        inputs = [[query, doc] for doc in docs]
        print("输入的配对列表：", inputs)
        # 调用 reranker.predict() 批量计算每对 (query, doc) 的相关性分数
        scores = self.reranker.predict(inputs)
        print("相关性分数：", scores)
        # 按分数从高到低排序（分数越高表示越相关）
        reranked = sorted(
            zip(docs, scores),  # 将文档和对应分数配对成元组列表
            key=lambda x: x[1],  # 排序依据：元组中第二个元素（即分数）
            reverse=True  # 降序排列（最相关的排第一）
        )
        # 输出重排序结果
        print("重排序结果：")
        for doc, score in reranked:
            print(f"分数：{score:.2f} | 内容：{doc}")

    def _create_or_load_collection(self):
        """
        创建或加载 Milvus 向量集合（类似数据库中的表）。

        集合字段结构（Schema）：
          ┌─────────────┬─────────────────────────┬──────────────────────────┐
          │ 字段名       │ 数据类型                 │ 说明                     │
          ├─────────────┼─────────────────────────┼──────────────────────────┤
          │ id          │ VARCHAR(100) [主键]     │ MD5哈希生成的唯一ID        │
          │ text        │ VARCHAR(65535)          │ 子块原文文本              │
          │ dense_vector│ FLOAT/FLOAT16_VECTOR    │ BGE-M3稠密向量（语义）     │
          │ sparse_vector│ SPARSE_FLOAT_VECTOR    │ BGE-M3稀疏向量（关键词）    │
          │ parent_id   │ VARCHAR(100)            │ 父文档ID（用于聚合）       │
          │ parent_content│ VARCHAR(65535)        │ 父文档完整文本            │
          │ source      │ VARCHAR(50)             │ 制度类别（用于过滤）       │
          │ timestamp   │ VARCHAR(50)             │ 创建时间戳                │
          └─────────────┴─────────────────────────┴──────────────────────────┘

        索引策略：
          - 稠密向量：IVF_FLAT 索引 + 内积(IP)度量 → 适合语义相似度计算
          - 稀疏向量：SPARSE_INVERTED_INDEX 倒排索引 + 内积(IP)度量 → 适合关键词匹配
        """
        # 判断集合是否已存在（has_collection 返回 bool）
        if not self.client.has_collection(self.collection_name):
            # ===== 集合不存在：创建新集合 =====
            # 创建 Schema（表结构定义）对象
            # auto_id=False: 手动指定主键ID（使用 MD5 哈希），不用自动递增
            # enable_dynamic_field=True: 允许动态添加未预定义的字段（灵活性）
            schema = self.client.create_schema(
                auto_id=False,  # 禁用自动ID生成
                enable_dynamic_field=True,  # 启用动态字段扩展
            )

            # --- 主键字段：id ---
            # 使用 VARCHAR 类型存储 MD5 哈希值（32位十六进制字符串）
            # is_primary=True 标记为主键，Milvus 以此字段作为唯一标识
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                max_length=100,  # 足够容纳 32 位 MD5 字符串
                is_primary=True,  # 设为主键
            )

            # --- 标量字段：text（子块原文）---
            # 存储每个分割后的文本块原始内容，用于检索结果展示
            schema.add_field(
                field_name='text',  # 文本字段名
                datatype=DataType.VARCHAR,
                max_length=65535,  # VARCHAR 最大长度，足够容纳长文本块
            )

            # --- 向量字段：dense_vector（稠密向量）---
            # 根据设备类型选择向量精度：
            #   GPU → FLOAT16_VECTOR（半精度，省显存、加速）
            #   CPU → FLOAT_VECTOR（单精度，兼容性好）
            # dim 必须与 BGE-M3 模型的稠密向量输出维度一致（如 1024）
            # milvus-lite 不支持 FLOAT16_VECTOR，本地文件库统一用 FLOAT_VECTOR
            if self.is_lite:
                dense_type = DataType.FLOAT_VECTOR
            else:
                dense_type = DataType.FLOAT16_VECTOR if self.device == 'cuda' else DataType.FLOAT_VECTOR
            schema.add_field(
                field_name='dense_vector',
                datatype=dense_type,
                dim=self.dense_dim,  # 向量的维度数，与嵌入模型输出一致
            )

            # --- 向量字段：sparse_vector（稀疏向量）---
            # 稀疏向量存储格式：{索引: 权重, ...}
            # 用于关键词级别的精确匹配，稀疏矩阵中大部分值为0
            schema.add_field(
                field_name='sparse_vector',
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )

            # --- 标量字段：parent_id（父文档ID）---
            # 一个父文档被分割成多个子块，子块通过 parent_id 关联回父文档
            # 用于检索后按父文档聚合去重
            schema.add_field(
                field_name='parent_id',
                datatype=DataType.VARCHAR,
                max_length=100,
            )

            # --- 标量字段：parent_content（父文档完整内容）---
            # 存储父文档的原始全文，检索命中子块后可直接获取完整上下文
            schema.add_field(
                field_name='parent_content',
                datatype=DataType.VARCHAR,
                max_length=65535,
            )

            # --- 标量字段：source（制度类别/来源类别）---
            # 用于按制度类别过滤检索，如只检索 "expense" 或 "handbook" 的文档
            schema.add_field(
                field_name='source',
                datatype=DataType.VARCHAR,
                max_length=50,
            )

            # --- 标量字段：timestamp（时间戳）---
            # 记录文档入库时间，可用于按时间过滤或排序
            schema.add_field(
                field_name='timestamp',
                datatype=DataType.VARCHAR,
                max_length=50,
            )

            # ===== 创建索引 =====
            # 索引对象用于定义各字段的搜索加速策略
            index_params = self.client.prepare_index_params()

            # --- 稠密向量索引：IVF_FLAT ---
            # IVF（Inverted File）：将向量空间划分为 nlist 个簇（Voronoi cells）
            # FLAT：每个簇内使用暴力精确搜索（保证召回率）
            # nlist=128：划分为 128 个簇，适合中小规模数据（<100万条）
            # metric_type='IP'：使用内积（Inner Product）作为相似度度量
            #   IP 等价于归一化向量的余弦相似度，适合语义检索
            # milvus-lite 不支持 IVF_FLAT，改用 FLAT 精确检索；服务端 Milvus 仍用 IVF_FLAT
            if self.is_lite:
                index_params.add_index(
                    field_name='dense_vector',
                    index_name='dense_index',
                    index_type='FLAT',
                    metric_type='IP'
                )
            else:
                index_params.add_index(
                    field_name='dense_vector',  # 稠密向量字段
                    index_name='dense_index',  # 索引名称
                    index_type='IVF_FLAT',  # 索引类型：倒排文件+暴力搜索
                    params={'nlist': 128},  # 聚类中心数量
                    metric_type='IP'  # 内积度量
                )

            # --- 稀疏向量索引：SPARSE_INVERTED_INDEX ---
            # 倒排索引：对非零元素建立 token_id → doc_id 的映射
            # metric_type='IP'：内积度量，用于稀疏向量相似度计算
            # drop_ratio_build：建索引时按比例丢弃低权重特征
            index_params.add_index(
                field_name='sparse_vector',  # 稀疏向量字段
                index_name='sparse_index',  # 索引名称
                index_type='SPARSE_INVERTED_INDEX',  # 倒排索引
                metric_type="IP",  # 内积
                params={"drop_ratio_build": 0.2}  # 丢弃20%的低权重的词
            )
            """
            参数 drop_ratio_build: 0.2 的含义详解：
            1. 背景：每篇文档的稀疏向量可能有 1000+ 个非零维度
               其中大部分是停用词、低权重词（如"的"、"是"、"和"）
            2. 建索引时，将权重最低的 20% 维度直接丢弃不索引
            3. 效果：
               - 减少索引体积 → 内存占用降低
               - 检索时少遍历维度 → 速度提升
               - 代价：【永久丢失】20%的尾部信息，召回精度略有下降
            4. 最佳实践：drop_ratio_build 通常设为 0.1~0.2
               0.2 是 Milvus 官方推荐的默认值，在精度和性能间取得平衡
            """

            # 使用定义好的 schema 和索引参数创建集合（物理建表）
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,  # 字段结构定义
                index_params=index_params  # 索引配置
            )
            logger.info(f'集合 {self.collection_name} 创建成功')

        else:  # 集合已存在，无需重复创建
            logger.info(f'集合 {self.collection_name} 已存在')

        # 将集合加载到 Milvus 内存中（查询前必须 load）
        # load 后集合的数据和索引常驻内存，才能执行搜索操作
        self.client.load_collection(self.collection_name)
        logger.info(f'集合 {self.collection_name} 加载成功')

    def _test_CREATE_OR_LOAD_COLLECTION(self):
        """
        测试方法：验证集合创建/加载功能，并打印集合的完整 Schema 和所有索引的详细配置。
        """
        print("测试 ➡️ 创建、加载向量库集合")
        # 执行创建或加载集合
        self._create_or_load_collection()
        # 查看集合的字段结构信息（字段名、类型、维度等）
        print(self.client.describe_collection(self.collection_name))

        # 列出集合中所有已创建的索引名称
        index_list = self.client.list_indexes(self.collection_name)
        print("集合中的索引名称列表：", index_list)
        # 遍历每个索引，打印其详细配置（索引类型、参数、度量方式等）
        for index in index_list:
            print('*' * 30)
            print("索引名称：", index)
            # 查看具体某个索引的详细配置
            index_detail = self.client.describe_index(
                collection_name=self.collection_name,
                index_name=index
            )
            print(f"\n【{index}】索引的详细配置：", index_detail)

    def add_documents(self, documents: [Document]):
        """
        将文档列表（子块）向量化后写入 Milvus 集合。

        处理流程：
          1. 提取所有子块的文本内容
          2. 批量调用 BGE-M3 生成稠密向量和稀疏向量
          3. 遍历每个文档，组装 Milvus 所需的字段字典
          4. 调用 upsert 批量写入（存在则更新，不存在则插入）
          5. 加载集合

        :param documents: LangChain Document 对象列表，每个 Document 包含：
            - page_content: 子块文本
            - metadata: 元数据（parent_id, parent_content, source, timestamp 等）
        """
        # print('子块文档数--->\n', len(documents), documents[:2])

        # 步骤1：提取所有子块的纯文本内容，组成字符串列表
        texts = [doc.page_content for doc in documents]
        # print("子块文本列表--->\n", len(texts), texts[:2])

        # 步骤2：批量生成向量（BGE-M3 模型一次处理所有文本，效率更高）
        # 输出格式: dict，包含:
        #   'dense': list[list[float]] — 每个文本对应一个稠密向量
        #   'sparse': list[COO_matrix] — 每个文本对应一个稀疏矩阵
        embeddings = self.embedding_function(texts)
        # print("向量结果--->\n", embeddings)

        # 步骤3：组装所有文档数据，准备批量写入
        # 定义存储全部文档字典的列表，每个元素是一条 Milvus 记录
        # data_list -> [{}, {}, ...]
        data_list = []
        # 遍历每个文档，逐条组装 Milvus 插入所需的完整数据
        for i, doc in enumerate(documents):
            # 基于文档内容的 MD5 哈希生成唯一 ID
            # 相同内容的子块会获得相同的 ID → 实现天然去重（upsert 时自动更新）
            text_hash = hashlib.md5(
                doc.page_content.encode('utf-8')).hexdigest()
            # print("文本内容的 MD5 哈希--->\n", text_hash)

            # 构造稀疏向量字典：Milvus 要求稀疏向量格式为 {int_idx: float_value, ...}
            sparse_vector = {}  # 当前文档的稀疏向量字典
            # 将 COO 格式（Coordinate Format，坐标格式）转换为 CSR 格式（Compressed Sparse Row，行压缩稀疏矩阵）
            # CSR 格式有 .indices（非零元素列号）和 .data（非零元素值）两个核心属性
            row = embeddings['sparse'][i].tocsr()  # 获取稀疏向量的CSR格式
            # print("稀疏向量的CSR格式--->\n", row)
            indices = row.indices  # 非零元素的列索引列表（即 token_id）
            # print("非零元素的列索引列表--->\n", indices)
            values = row.data  # 非零元素的权重值列表（即 类似于tf-idf 权重）
            # print("非零元素的权重值列表--->\n", values)

            # 组装稀疏向量：将并列的 indices 和 values 配对成字典
            # 遍历结束后，一个文档的稀疏向量构建成 ➡️ {token_id: weight, ...}
            # zip(indices, values) -> (4, 0.30859375) (6, 0.2364502) ...
            for idx, value in zip(indices, values):
                sparse_vector[idx] = value
            # print("稀疏向量--->\n", sparse_vector)
            # 组装单条文档的完整数据字典，键名与集合 Schema 字段一一对应
            data = {
                "id": text_hash,  # 主键：MD5哈希
                "text": doc.page_content,  # 子块原文
                # lite 模式的字段是 FLOAT_VECTOR，GPU 下模型输出 fp16，需统一成 float32
                "dense_vector": (np.asarray(embeddings['dense'][i], dtype=np.float32)
                                 if self.is_lite else embeddings['dense'][i]),  # 稠密向量（语义）
                "sparse_vector": sparse_vector,  # 稀疏向量（关键词）
                "parent_id": doc.metadata['parent_id'],  # 父文档ID
                "parent_content": doc.metadata['parent_content'],  # 父文档全文
                "source": doc.metadata.get("source", "unknown"),  # 制度类别
                "timestamp": doc.metadata.get("timestamp", "unknown")  # 时间戳
            }
            # print("单条文档数据--->\n", data)
            data_list.append(data)  # 添加单条数据到总列表
        # print("数据列表--->\n", len(data_list), data_list[:2])

        # 步骤4：批量写入 Milvus
        # 只有当列表非空时才执行数据库操作，避免空写入
        if data_list:
            # upsert = 存在则 update + 不存在则 insert
            # 相同 id（MD5）的数据会被覆盖更新，保证幂等性
            self.client.upsert(self.collection_name, data_list)
            logger.info(f"已插入 {len(data_list)} "
                        f"条数据到集合 {self.collection_name}")

        # 步骤5：加载集合
        self.client.load_collection(self.collection_name)
        logger.info(f"已加载集合 {self.collection_name}")

    def _test_ADD_DOCUMENTS(self):
        """
        测试方法：从磁盘加载文档 → 分割为子块 → 向量化 → 写入 Milvus。
        这是完整的文档入库流程测试。
        """
        print("测试 ➡️ 文档入库")
        # 加载并分割文档，获取所有子块构成的列表 [Document]
        # process_documents 会读取 DATA_DIR 目录下的所有文件并按规则分块
        documents = process_documents(
            directory_path=Config.DATA_DIR)
        print('子块文档数--->\n', len(documents))
        # 调用 add_documents 执行向量化和入库
        self.add_documents(documents)

    def hybrid_search_with_rerank(
            self,
            query,
            k=Config.RETRIEVAL_K,
            source_filter=None
    ):
        """
        执行混合检索（粗排）+ 重排序（精排）的完整检索流水线。

        检索策略（两阶段）：
          ┌─────────────────────────────────────────────────────────────────┐
          │  阶段1：混合检索（粗排）                                         │
          │  ┌───────────────────┐     ┌───────────────────┐               │
          │  │  稠密向量检索      │     │  稀疏向量检索      │               │
          │  │  (语义相似度)      │     │  (关键词匹配)      │               │
          │  │  捕捉同义/近义     │     │  捕捉精确term      │               │
          │  └────────┬──────────┘     └────────┬──────────┘               │
          │           │                          │                          │
          │           └──────────┬───────────────┘                          │
          │                      ▼                                          │
          │              WeightedRanker(1.0, 0.7) 融合                      │
          │              语义权重 : 关键词权重 = 1.0 : 0.7                   │
          └─────────────────────────────────────────────────────────────────┘
                                      ▼
          ┌─────────────────────────────────────────────────────────────────┐
          │  阶段2：子块 → 父文档 聚合 + 去重                               │
          │  通过 parent_id 去重，提取 parent_content 作为父文档全文         │
          └─────────────────────────────────────────────────────────────────┘
                                      ▼
          ┌─────────────────────────────────────────────────────────────────┐
          │  阶段3：重排序（精排）                                           │
          │  BGE-Reranker CrossEncoder 对 [query, parent_doc] 逐对打分     │
          │  按分数降序排列，取 Top-M                                        │
          └─────────────────────────────────────────────────────────────────┘

        :param query: 用户查询文本, 例如: "差旅住宿报销标准是什么?"
        :param k: 混合检索返回的Top-K子块数量, 默认从Config.RETRIEVAL_K读取（如10）
        :param source_filter: 制度类别过滤条件, 例如: "expense", 仅检索费用报销制度的文档; None表示不过滤
        :return: 重排序后的Top-M父文档列表 [Document]（M = Config.CANDIDATE_M）
        """

        # ===== 步骤1：生成查询向量 =====
        # 将用户 query 通过 BGE-M3 模型转化为稠密向量和稀疏向量
        # 返回值: {'dense': [向量], 'sparse': [COO矩阵]}
        query_embedding = self.embedding_function([query])
        # print("查询向量--->\n", query_embedding)

        # 提取稠密查询向量（一个 float 列表，长度=dense_dim）
        # 用于语义相似度检索：query 和 doc 的向量点积越大 → 语义越接近
        dense_query_vector = query_embedding['dense'][0]
        if self.is_lite:
            # 同上：lite 下查询向量也必须是 float32
            dense_query_vector = np.asarray(dense_query_vector, dtype=np.float32)
        # print("稠密查询向量--->\n", dense_query_vector)

        # 提取稀疏查询向量，转换为 Milvus 要求的字典格式 {token_id: weight}
        sparse_query_vector = {}
        # 将 COO 稀疏矩阵转为 CSR 格式，便于提取非零元素的索引和值
        row = query_embedding['sparse'][0].tocsr()
        # print("稀疏查询向量的CSR格式--->\n", row)
        # row.indices: 非零元素的列索引（token ID 列表）
        # row.data: 非零元素的权重值列表
        # print("稀疏查询向量的CSR格式--->\n", row)
        for idx, value in zip(row.indices, row.data):
            sparse_query_vector[idx] = value
        # print("稀疏查询向量--->\n", sparse_query_vector)

        # ===== 步骤2：构建过滤条件 =====
        # 如果指定了制度类别过滤，生成 Milvus 的 filter 表达式字符串
        # 例如: "source == 'ai'" → 只在 source='ai' 的文档中检索
        # 空字符串 "" 表示不过滤，检索所有制度类别
        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        # ===== 步骤3：构建稠密向量检索请求 =====
        # AnnSearchRequest 封装单路 ANN 检索的参数
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],  # 查询向量（列表格式，支持批量）
            anns_field='dense_vector',  # 目标向量字段名（Milvus集合中的字段）
            # nprobe=10: IVF_FLAT 索引查询时探查 10 个最近的簇
            #   nprobe 越大 → 越精确但越慢（10是精度和速度的平衡点）
            # metric_type="IP": 使用内积度量（归一化后等价于余弦相似度）
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,  # 此路检索返回的 Top-K 结果数量
            expr=filter_expr,  # 标量过滤条件（如按制度类别筛选）
        )

        # ===== 步骤4：构建稀疏向量检索请求 =====
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],  # 查询向量，是稀疏字典格式 {idx: val}
            anns_field='sparse_vector',  # Milvus集合中稀疏向量字段名
            # 稀疏向量使用 SPARSE_INVERTED_INDEX 索引
            # params 为空字典：稀疏倒排索引无需额外搜索参数
            param={"metric_type": "IP", "params": {}},
            limit=k,  # 此路检索返回的 Top-K 结果数量
            expr=filter_expr,  # 标量过滤条件（如按制度类别筛选）
        )

        # ===== 步骤5：执行混合检索（两路结果融合） =====
        # hybrid_search 同时执行两路 ANN 检索，然后用 ranker 融合排序
        # WeightedRanker(1.0, 0.7):
        #   第1个权重 1.0 → 对应 dense_request（语义检索）
        #   第2个权重 0.7 → 对应 sparse_request（关键词检索）
        #   融合分数 = 1.0 * dense_score + 0.7 * sparse_score
        # 语义检索权重更高，因为自然语言理解通常比关键词匹配更重要
        results = self.client.hybrid_search(
            collection_name=self.collection_name,  # 集合名
            reqs=[dense_request, sparse_request],  # 检索请求对象列表（两路）
            ranker=WeightedRanker(1.0, 0.7),  # 稠密向量权重:稀疏向量权重
            limit=k,  # 融合后最终返回的 Top-K 子块数量
            # 指定检索结果中需要返回的标量字段（不返回向量以节省带宽）
            output_fields=["text", 'parent_id', 'parent_content', 'source', 'timestamp']
        )
        # print("检索结果--->\n", results)

        # ===== 步骤6：结果格式转换 =====
        # 将 Milvus 原始返回结果转换为统一的 LangChain Document 对象列表
        # 目的：统一数据格式，方便后续的重排序处理
        # topK_documents: list[list[Document]]，外层是两路结果，内层是每路的文档
        topK_documents = [VectorStore._doc_from_hit(hit) for hit in results]
        # print("检索结果--->\n", len(topK_documents[0]), topK_documents[0][:2])

        # ===== 步骤7：子块 → 父文档 聚合 + 去重 =====
        # 多个子块可能属于同一个父文档（通过 parent_id 关联）
        # 提取所有不重复的父文档，构造父文档列表
        # parent_docs ==> [Document]，每个 Document 的 page_content 是父文档全文
        parent_docs = VectorStore._get_unique_parent_docs(topK_documents)
        # print("父文档列表--->\n", len(parent_docs))

        # ===== 步骤8：判断是否需要重排序 =====
        # 如果去重后的父文档数量已经少于最终需要的 Top-M，则无需重排序，直接返回
        # 避免对少量文档进行不必要的模型推理
        if len(parent_docs) <= Config.CANDIDATE_M:
            return parent_docs

        # ===== 步骤9：重排序（精排阶段） =====
        # 构造 [query, parent_doc_content] 配对列表
        # CrossEncoder 模型接收这种配对格式，输出每对的相关性分数
        pairs = [[query, doc.page_content] for doc in parent_docs]
        # print("配对列表--->\n", len(pairs), pairs)

        # 使用 BGE-Reranker 模型批量计算分数
        # 返回值: np.array，每个元素是对应 (query, doc) 对的相关性得分
        scores = self.reranker.predict(pairs)
        # print("分数列表--->\n", scores)
        # 根据分数对父文档进行降序排序（分数越高越相关）
        ranked_parent_docs = [
            doc for _, doc in  # 解构排序后的元组，只取文档部分
            sorted(zip(scores, parent_docs), reverse=True)  # 按分数降序
        ]
        # print("重排序结果--->\n", ranked_parent_docs)
        # 最终只返回 Top-M 个最相关的父文档
        # Config.CANDIDATE_M 通常设为 3~5，作为 LLM 生成答案的上下文
        return ranked_parent_docs[:Config.CANDIDATE_M]

    @staticmethod
    def _doc_from_hit(hit):
        """
        将 Milvus 检索返回的一路命中结果转换为 LangChain Document 对象列表。

        Milvus hybrid_search 返回的 results 结构：
          results[0] = 第1路检索(稠密)的所有命中 → list of {entity: {...}}
          results[1] = 第2路检索(稀疏)的所有命中 → list of {entity: {...}}

        每个 hit 中的 entity 包含：
          - 'text': 子块原文
          - 'parent_id': 父文档ID
          - 'parent_content': 父文档全文
          - 'source': 制度类别来源
          - 'timestamp': 时间戳

        :param hit: 单路检索结果的列表（list of dict）
        :return: 转换后的 [Document] 列表
        """
        # print("命中结果--->\n", hit)
        doc_list = []  # 存储转换后的 Document 对象
        for ret in hit:
            # print("命中结果--->\n", ret)
            # 提取命中文档的 entity 数据（包含所有 output_fields）
            hit_entity = ret['entity']
            # print("命中结果的 entity 数据--->\n", hit_entity)

            # 构造 LangChain Document 对象
            # page_content: 子块文本（用于展示和调试）
            # metadata: 包含父文档信息和过滤字段
            doc = Document(
                page_content=hit_entity['text'],  # 子块文本内容
                metadata={
                    "parent_id": hit_entity['parent_id'],  # 父文档ID（用于去重聚合）
                    "parent_content": hit_entity['parent_content'],  # 父文档全文
                    "source": hit_entity['source'],  # 制度类别
                    "timestamp": hit_entity['timestamp']  # 时间戳
                }
            )
            doc_list.append(doc)
        return doc_list

    @staticmethod
    def _get_unique_parent_docs(topK_documents):
        """
        从子块列表中提取不重复的父文档，构造父文档 Document 列表。

        核心逻辑：
          - 多个子块可能来自同一个父文档（相同 parent_id）
          - 通过 parent_id 去重，只保留每个父文档的一份副本
          - 用 parent_content（父文档全文）作为 Document 的 page_content

        :param topK_documents: list[list[Document]]，检索命中的子块文档（按路分组）
        :return: [Document]，去重后的父文档列表（每个父文档只出现一次）
        """
        parent_ids = set()  # 已收集的父文档ID集合，用于 O(1) 去重判断
        unique_docs = []  # 去重后的父文档列表

        # print('topK_documents--->\n', topK_documents)
        # 外层遍历：每一路检索结果（稠密路、稀疏路）
        for docs in topK_documents:
            # print("路中文档数量--->\n", len(docs))
            # 内层遍历：该路中的所有子块文档
            for doc in docs:
                # print("子块文档--->\n", doc)
                # 获取当前子块的父文档ID
                parent_id = doc.metadata.get('parent_id', None)
                # print("父文档ID--->\n", parent_id)
                # 去重逻辑：如果 parent_id 存在且未出现在已收集集合中
                # 说明这是一个新的父文档，需要加入结果
                if parent_id and (parent_id not in parent_ids):
                    parent_ids.add(parent_id)  # 标记该父文档已收集
                    # 从子块元数据中获取父文档的完整文本内容
                    # 注意：这里 doc 仍然是子块文档，但其 metadata 中携带了父文档全文
                    parent_content = doc.metadata.get('parent_content')
                    # print("父文档内容--->\n", parent_content)
                    # 构造父文档对象：
                    #   page_content = 父文档全文（作为最终上下文送给 LLM）
                    #   metadata = 沿用子块的元数据（包含 source、timestamp 等）
                    parent_doc = Document(
                        page_content=parent_content,  # 父文档完整文本
                        metadata=doc.metadata  # 父文档直接使用子文档的元数据
                    )
                    unique_docs.append(parent_doc)
        # print("去重后的父文档ID集合--->\n", parent_ids)
        # 返回按首次出现顺序排列的去重父文档列表
        return unique_docs

    def _test_HYBRID_SEARCH_WITH_RERANK(self, query):
        """
        测试方法：执行完整的混合检索 + 重排序流程，打印返回的父文档结果。

        :param query: 测试用查询文本
        """
        print(f'测试 ➡️ 混合检索 + 重排序: {query}')
        # 调用主检索函数
        ret = self.hybrid_search_with_rerank(query)
        print(f'返回结果数量: {len(ret)}')
        # 遍历打印每个父文档的关键信息
        for doc in ret:
            print('-' * 20)
            # 打印 Document 对象的属性名（验证结构完整性）
            print(doc.__dict__.keys())
            # 打印 metadata 的字段名
            print(doc.metadata.keys())
            # 打印父文档内容前50个字符（预览）
            print(doc.page_content[:50])


if __name__ == '__main__':
    """
    主入口：用于开发阶段的逐功能测试。
    取消注释对应的测试方法即可运行验证。
    """
    # 测试初始化连接和设备检测
    # VectorStore()._test_INIT()
    # 测试 BGE-M3 向量化能力
    # VectorStore()._test_BGE_M3()
    # 测试 BGE-Reranker 重排序能力
    # VectorStore()._test_BGE_RERANKER_LARGE()
    # 测试集合创建和索引配置
    # VectorStore()._test_CREATE_OR_LOAD_COLLECTION()

    # 测试完整的文档入库流程（加载→分割→向量化→写入Milvus)
    vector_store = VectorStore()
    vector_store._test_ADD_DOCUMENTS()

    # 测试混合检索 + 重排序（需要先完成文档入库）
    # print('测试 ➡️ 混合检索')
    # vector_store = VectorStore()
    # 查询示例：搜索差旅报销相关制度条款
    # vector_store._test_HYBRID_SEARCH_WITH_RERANK('请介绍一下差旅费报销标准')
    # 查询示例：搜索考勤与请假相关制度条款
    # vector_store._test_HYBRID_SEARCH_WITH_RERANK('请介绍一下请假审批流程')

