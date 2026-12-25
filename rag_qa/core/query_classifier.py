"""
┌─────────────────────────────────────────────────────────────────┐
│                    QueryClassifier 函数调用关系                    │
└─────────────────────────────────────────────────────────────────┘

═══════════════ 初始化阶段 ═══════════════

  __init__()
     │
     └──► _load_model()
              │
              ├─ 有微调模型? ──► 加载 bert-query-classifier-500-copy
              └─ 没有?     ──► 加载 bert-base-chinese 预训练模型


═══════════════ 训练阶段（_train_model 是总指挥）═══════════════

  _train_model()
     │
     ├─① _get_train_data_split()     读JSON → 80/20划分
     │       输出: train_texts, val_texts, train_labels, val_labels
     │
     ├─② _preprocess_data() ×2       文本→tensor, 标签→[0,1]
     │       输出: encodings, labels
     │
     ├─③ _create_dataset() ×2        编码+标签 → Dataset对象
     │       输出: train_dataset, val_dataset
     │
     ├─④ _get_training_args()        构造训练超参数对象
     │       输出: training_args
     │
     ├─⑤ _get_trainer()              组装Trainer(模型+数据+参数)
     │       输出: trainer
     │
     ├─⑥ trainer.train()             开练！
     │
     ├─⑦ model.save_pretrained()     保存模型+分词器
     │
     └─⑧ _evaluate_model()           用验证集评估
              │
              ├─ tokenizer()          编码验证文本
              ├─ _create_dataset()    构造Dataset
              ├─ Trainer.predict()    预测
              └─ classification_report() + confusion_matrix()


═══════════════ 推理阶段（项目实际调用的）═══════════════

  predict_category(query)       ← rag_system.py 调用这个
     │
     ├─ tokenizer(query)        文本→tensor
     ├─ model(**encoding)       前向推理
     ├─ torch.argmax()          取最高分类别
     └─ return "通用知识"/"专业咨询"


═══════════════ 一句话总结 ═══════════════

  训练时：_train_model 按 ①→⑧ 顺序串起所有子函数
  推理时：只用 predict_category，跟训练流程完全独立
"""

# ======================== 模块导入 ========================
# 标准库：文件路径操作、JSON序列化
import os, json
# PyTorch核心：张量运算、模型推理、no_grad上下文管理
import torch
# NumPy：数组操作、argmax取最大值索引
import numpy as np

# Transformers库 - BERT相关组件:
#   BertTokenizer:        BERT分词器，负责将中文文本切分为子词token并转为数字ID
#   BertForSequenceClassification: 基于BERT的序列分类头(在[CLS]向量上接全连接层输出类别)
from transformers import BertTokenizer, BertForSequenceClassification

# Transformers库 - 训练框架组件:
# TrainingArguments: 负责定义训练的各种参数和配置
#   比如: 训练多久, 用多大批次, 保存到哪等
#   相当于: 训练任务的说明书. 它是Trainer的"操作指南"
# Trainer: 负责实际执行训练任务
#   用模型, 数据, TrainingArguments的配置 跑训练
#   内部自动处理: 前向传播、反向传播、梯度更新、评估循环、检查点保存
from transformers import Trainer, TrainingArguments

# Scikit-learn工具:
#   train_test_split: 将数据集按指定比例随机划分为训练集和验证集
from sklearn.model_selection import train_test_split
#   classification_report: 输出精确率/召回率/F1等分类评估报告
#   confusion_matrix: 输出混淆矩阵(真阳性/假阳性/真阴性/假阴性)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, \
    f1_score

# 项目内部模块:
#   logger: 统一日志记录器(同时输出到控制台和文件)
#   Config: 全局配置类(模型路径、数据路径、设备类型等)
from base import logger, Config


# ======================== 核心类定义 ========================
# QueryClassifier类：
#  封装BERT查询分类的完整生命周期，包括：
#  1. 加载预训练/微调模型（根据路径自动判断）
#  2. 数据预处理流水线：
#     - 获取训练集、验证集（80/20划分）
#     - 预处理：文本→token张量，标签字符串→[0,1]整数
#     - 组装PyTorch Dataset对象（供Trainer使用）
#  3. 构建训练超参数（epochs, batch_size, lr等）
#  4. 构建Trainer训练器对象
#  5. 执行微调训练（在BERT基础上用领域数据继续学习）
#  6. 保存微调后的模型权重和分词器
#  7. 评估模型（输出分类报告+混淆矩阵）
#  8. 推理API：对单条查询进行意图识别分类
#     → 输入: "什么是Transformer?" → 输出: "通用知识"
#     → 输入: "差旅住宿报销标准是多少?" → 输出: "专业咨询"
#     → 标签映射: {"通用知识": 0, "专业咨询": 1}


class QueryClassifier:
    """BERT查询意图分类器

    本类实现了一个完整的二分类系统，用于判断用户查询属于"通用知识"还是"专业咨询"。
    基于 bert-base-chinese 预训练模型，通过领域数据微调实现高精度分类。

    使用方式:
        # 训练（仅需执行一次）
        clf = QueryClassifier()
        clf._train_model()

        # 推理（项目运行时反复调用）
        clf = QueryClassifier()  # 自动加载已训练模型
        result = clf.predict_category("什么是Python?")  # → "通用知识"
    """

    def __init__(self,
                 new_model_path=Config.BERT_QUERY_PATH):
        """初始化分类器：配置环境、加载组件、选择模型

        执行顺序:
            1. 记录微调模型的保存路径（训练完成后模型写入此目录）
            2. 创建BERT中文分词器（全局共享，训练和推理都用同一个）
            3. 初始化模型和训练器为None（由后续方法填充）
            4. 从Config读取计算设备（GPU/CPU）
            5. 定义标签映射字典（文本类别 → 整数ID）
            6. 调用_load_model()加载模型（优先微调版，降级预训练版）

        :param new_model_path: 微调模型的保存/加载路径
            - 如果该路径存在 → 加载已训练好的微调模型（推理模式）
            - 如果该路径不存在 → 加载bert-base-chinese原始模型（训练模式）
            默认值: Config.BERT_QUERY_PATH (如 "./models/bert-query-classifier-500-copy")
        """
        # ---- 1. 配置微调模型的存储路径 ----
        # 训练结束后，model.save_pretrained() 和 tokenizer.save_pretrained()
        # 会将权重(.bin/.safetensors)、配置文件(config.json)、分词器文件写入此目录
        self.new_model_path = new_model_path

        # ---- 2. 创建BERT中文分词器 ----
        # bert-base-chinese的分词器采用字级切分（中文每个字作为一个token）
        # 词表大小约21128个中文字符+特殊标记([CLS],[SEP],[PAD],[UNK],[MASK])
        # 后续 _preprocess_data() 和 predict_category() 都依赖它
        self.tokenizer = BertTokenizer.from_pretrained(Config.BERT_PATH)

        # ---- 3. 模型对象占位 ----
        # 实际模型在 _load_model() 中创建并赋值
        # 类型: BertForSequenceClassification（包含BERT编码器 + 分类头）
        self.model = None

        # ---- 4. 训练器对象占位 ----
        # 实际Trainer在 _get_trainer() 中创建
        # Trainer封装了训练循环、评估循环、检查点管理、日志记录等
        self.trainer = None

        # ---- 5. 确定计算设备 ----
        # Config.DEVICE 通常配置为 "cuda"(GPU) 或 "cpu"
        # 模型和张量都需要 .to(device) 放到对应硬件上
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.device = Config.DEVICE

        # ---- 6. 定义标签映射（文本类别 → 模型输出的整数索引） ----
        # BERT分类头输出的是2维logits向量: [score_类别0, score_类别1]
        # argmax取最大值的索引 → 对应此处的0或1 → 反查得到类别名
        self.label_map = {"通用知识": 0, "专业咨询": 1}

        # ---- 7. 加载模型（智能选择：微调版 or 预训练版） ----
        # 这一步决定了当前实例是用于"训练"还是"推理"
        self._load_model()

    def _load_model(self):
        """加载模型：优先加载微调模型，不存在则加载预训练基座模型

        设计思路（懒加载策略）:
            - 第一次运行项目: 微调模型尚未训练 → 加载bert-base-chinese → 需要训练
            - 后续运行项目:   微调模型已保存   → 直接加载 → 可以立即推理

        加载的两种模型区别:
            微调模型: 在领域数据上训练过，分类头参数已适配 → 准确率高
            预训练模型: 仅做过通用MLM预训练，分类头是随机初始化 → 需要微调

        :return: 无返回值，直接设置 self.model 属性
        """
        # 判断微调模型目录是否存在（os.path.exists 检查文件/文件夹）
        # 注意：训练前此目录可能不存在，训练后 save_pretrained 会创建它
        if os.path.exists(self.new_model_path):
            # ===== 路径A：加载已微调的模型（推理场景） =====
            # from_pretrained 读取: config.json + model.safetensors + tokenizer文件
            # 此时分类头的权重已经过领域数据训练，2个输出神经元已学会区分两类
            self.model = BertForSequenceClassification.from_pretrained(
                self.new_model_path)
            # 将模型参数迁移到计算设备（GPU显存 or CPU内存）
            self.model.to(self.device)
            logger.info(f"已加载微调模型：{self.new_model_path}")
        else:
            # ===== 路径B：加载预训练基座模型（训练场景） =====
            # 加载bert-base-chinese的12层Transformer编码器权重
            # 但分类头(Linear 768→num_labels)是随机初始化的，需要微调
            # num_labels=2 → 分类头输出2维向量（对应"通用知识"和"专业咨询"）
            self.model = BertForSequenceClassification.from_pretrained(
                Config.BERT_PATH,  # 基座模型路径（bert-base-chinese）
                num_labels=len(self.label_map),  # 分类类别数 = 2
            )
            # 将模型参数迁移到计算设备
            self.model.to(self.device)
            logger.info(f'已加载预训练模型：{Config.BERT_PATH}')

    def _test_INIT(self):
        """测试：验证初始化是否正确完成（设备、路径、模型结构）"""
        print('测试 ➡️ 初始化功能：')
        print('使用训练的设备是：', self.device)  # 预期: cuda 或 cpu
        print('预训练模型路径:', Config.BERT_PATH)  # 预期: ./models/bert-base-chinese
        print('新模型保存路径:', self.new_model_path)  # 预期: ./models/bert-query-classifier-500-copy
        print('当前模型状态：', self.model)  # 打印模型结构
        # 在输出的最后能看到分类头:
        #   classifier: Linear(in_features=768, out_features=2)
        #   768是BERT隐藏层维度, 2是分类类别数

    # todo 1. --------数据预处理1. 获取 训练集、测试集--------
    def _get_train_data_split(
            self,
            data_file=Config.BERT_TRAIN_DATA):
        """从JSON文件加载数据，并划分为训练集(80%)和验证集(20%)

        数据文件格式（JSON Lines，每行一个JSON对象）:
            {"query": "什么是机器学习", "label": "通用知识"}
            {"query": "出差住宿标准是多少", "label": "专业咨询"}
            {"query": "Transformer原理", "label": "通用知识"}
            ...

        划分策略:
            - test_size=0.2 → 20%数据做验证集，监控过拟合
            - random_state=42 → 固定随机种子，保证可复现
            - 训练集用于模型参数更新，验证集仅用于评估不更新参数

        :param data_file: JSON数据文件的完整路径
        :return: (train_texts, val_texts, train_labels, val_labels)
            - train_texts:  训练集查询文本列表 [str]，如 ["什么是Python", ...]
            - val_texts:    验证集查询文本列表 [str]
            - train_labels: 训练集标签列表 [str]，如 ["通用知识", "专业咨询", ...]
            - val_labels:   验证集标签列表 [str]
        """
        # 前置校验：文件必须存在，否则后续操作全部无意义
        if not os.path.exists(data_file):
            logger.error(f'数据集文件不存在：{data_file}')
            # 抛出异常中断执行，避免用空数据训练出无意义模型
            raise FileNotFoundError(f'数据集文件不存在：{data_file}')

        # 逐行读取JSON Lines格式文件
        # f.readlines() 返回列表，每行是一个JSON字符串
        # json.loads() 将字符串转为Python字典
        with open(data_file, 'r', encoding='utf8') as f:
            # 遍历每一行json，json.loads()转成dict，放到列表中
            data = [json.loads(value) for value in f.readlines()]
        # print('data--->\n', len(data), data[:3])
        # data 结构示例: [{"query": "...", "label": "..."}, {"query": "...", "label": "..."}, ...]

        # 从字典列表中提取两个并列的字符串列表
        # texts[i] 和 labels[i] 一一对应，表示第i条样本
        texts = [item['query'] for item in data]  # 提取所有查询文本
        labels = [item['label'] for item in data]  # 提取所有标签（"通用知识"/"专业咨询"）
        # print('texts--->\n', len(texts), texts[:3])
        # print('labels--->\n', len(labels), labels[:3])

        """
        划分训练集、验证集
        sklearn.model_selection.train_test_split 的作用：
          将 texts 和 labels 两个等长列表，按同一索引配对后随机拆分为两组
          例如：texts[3] 和 labels[3] 一定落在同一个子集中（不会把第3条文本放训练集、标签放验证集）

        参数说明：
          test_size=0.2   → 20%数据作为验证集（用于监控过拟合），剩余80%作为训练集
          random_state=42 → 固定伪随机种子，保证每次运行划分结果完全一致（实验可复现）
                            如果去掉此参数，每次调用函数划分结果不同，训练出来的模型指标波动大

        返回值顺序（固定）：
          (train_texts, val_texts, train_labels, val_labels)
          即：先返回两个输入各自的训练部分，再返回两个输入各自的验证部分
        """
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42)
        # print('train_texts--->\n', len(train_texts))
        # print('val_texts--->\n', len(val_texts))
        # print('train_labels--->\n', len(train_labels))
        # print('val_labels--->\n', len(val_labels))

        # 将四个列表原样返回，供 _train_model() 主流程后续步骤使用
        # 调用方接收示例：
        #   train_texts, val_texts, train_labels, val_labels = self._get_train_data_split()
        return train_texts, val_texts, train_labels, val_labels

    def _test_GET_TRAIN_DATA_SPLIT(self):
        """测试 _get_train_data_split() 的返回值是否正确
        验证点：
            1. 训练集 + 验证集 数量之和 == 原始数据总量（无丢失）
            2. 训练集文本数量 == 训练集标签数量（一一对应）
            3. 前5条样本内容可肉眼核对（文本和标签是否匹配）
            4. 验证集比例约20%
        """
        print('测试 ➡️ 获取训练集、测试集：')
        # 调用被测试函数，获取划分结果
        train_texts, val_texts, train_labels, val_labels = (
            self._get_train_data_split()
        )
        # ---- 验证数量正确性 ----
        print('训练集文本数量：', len(train_texts))  # 预期: 总数据的80%，如500条→400
        print('训练集标签数量：', len(train_labels))  # 预期: 与文本数量相等（一一对应）
        print('验证集文本数量：', len(val_texts))  # 预期: 总数据的20%，如500条→100
        print('验证集标签数量：', len(val_labels))  # 预期: 与文本数量相等
        # ---- 抽样查看前5条内容，确认文本与标签对应关系 ----
        # 如果标签错位（如第1条文本配了第2条标签），此处打印会暴露问题
        print('训练集文本前5行：', train_texts[:5])
        print('训练集标签前5行：', train_labels[:5])
        print('验证集文本前5行：', val_texts[:5])
        print('验证集标签前5行：', val_labels[:5])

    # todo 2. --------数据预处理2. 返回 文本编码和标签--------
    def _preprocess_data(self, texts, labels):
        """数据预处理：文本列表[str]→tensor; 标签字典→[0, 1]

        这是BERT训练流水线中最关键的一步，将原始文本转化为模型可接受的张量格式。

        BERT中文分词器的编码过程（以 "什么是AI?" 为例）：
            1. [CLS] 什么是 a i ? [SEP] [PAD] [PAD] ... (填充到128长度)
            2. 每个字符/token 映射为词表中的整数ID
            3. 同时生成 attention_mask（真实token=1, PAD=0）和 token_type_ids（单句全=0）
            4. 最终输出三个形状为 [batch_size, 128] 的张量

        :param texts: 待处理的文本列表 [str]，如 ["什么是Python", "报销标准是多少", ...]
        :param labels: 文本对应的标签列表 [str]，如 ["通用知识", "专业咨询", ...]
        :return:
            encodings: BERT编码结果，是一个字典 {input_ids, attention_mask, token_type_ids}
                       每个value是 shape=[len(texts), 128] 的 PyTorch 张量
            labels: 转换后的整数标签列表 [int]，如 [0, 1, 0, ...]
        """
        # ========== 第一部分：文本 → 张量编码 ==========
        # 调用 BERT 中文分词器（字级切分：每个汉字/字母/标点都是一个独立token）
        # bert-base-chinese 词表: 21128个中文字符 + 5个特殊标记([CLS][SEP][PAD][UNK][MASK])
        encodings = self.tokenizer(
            texts,  # 待处理的文本列表，批量编码（比逐条调用tokenizer快得多）
            max_length=128,  # 序列最大长度：BERT原始支持512，但查询文本通常很短
            # 128足够覆盖绝大多数用户提问，且节省显存/加速训练
            # 128 = 1([CLS]) + 最多126个字符 + 1([SEP]) + PAD填充
            truncation=True,  # 超长截断：如果文本>128个token，丢弃尾部多余部分
            # 对于短查询场景几乎不会触发，但防止异常输入撑爆显存
            padding='max_length',  # 统一填充到128长度：短文本末尾补[SEQ]→[PAD]
            # 这样batch内所有样本shape一致，可以堆叠成矩形张量
            # 训练时每个batch的张量shape必须相同，padding保证这一点
            return_tensors='pt'  # 返回PyTorch张量格式（torch.Tensor）
            # 不加此参数 → 返回嵌套list（Python原生，无法直接喂给GPU）
            # 加了此参数 → 返回 BatchEncoding 对象，内部是张量
            #   encodings['input_ids'].shape == (batch_size, 128)
            #   可直接 .to(device) 迁移到GPU进行训练
        )
        # print('encodings--->\n', encodings)
        """
        encodings 结构示例（假设2条文本）：
        {
          'input_ids':      tensor([[101, 2345, 4638, ..., 0, 0],  # 第1条: token ID序列
                                    [101, 1234, 5678, ..., 0, 0]], # 第2条: token ID序列
                                   shape=(2, 128)),
          'attention_mask': tensor([[1, 1, 1, ..., 0, 0],  # 1=真实token 0=PAD(不计算注意力)
                                   [1, 1, 1, ..., 0, 0]],
                                   shape=(2, 128)),
          'token_type_ids': tensor([[0, 0, 0, ..., 0, 0],  # 单句分类任务，全部为0
                                   [0, 0, 0, ..., 0, 0]],  # (多句任务才用1区分数对)
                                   shape=(2, 128)),
        }
        """

        # ========== 第二部分：字符串标签 → 整数标签 ==========
        # BERT分类头输出 num_labels 维的 logits 向量，需要整数索引作为监督目标
        # self.label_map 定义在 __init__ 中: {"通用知识": 0, "专业咨询": 1}
        # 列表推导式：逐条查字典转换，O(1) 每条
        #   ["通用知识", "专业咨询", "通用知识"] → [0, 1, 0]
        labels = [self.label_map[label] for label in labels]
        # print('labels--->\n', labels)
        # 转换后 labels 是纯整数列表，供后续 DataSet.__getitem__ 中 torch.tensor() 包装

        # 返回编码和标签，供 _create_dataset() 组装成 PyTorch Dataset
        return encodings, labels

    def _test_PREPROCESS_DATA(self):
        """测试 _preprocess_data()：验证文本编码和标签转换是否正确
        验证点：
            1. 返回的 encodings 是字典，包含 input_ids/attention_mask/token_type_ids
            2. 每个张量的 shape 为 (样本数, 128)
            3. 标签从字符串正确转为 [0, 1] 整数列表
        """
        print('测试 ➡️ 数据预处理：')
        # 构造2条测试样本（1条通用知识 + 1条专业咨询）
        texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        labels = ["通用知识", "专业咨询"]
        # 调用被测试函数
        encodings, labels = self._preprocess_data(texts, labels)
        # 预期 encodings 是 BatchEncoding 对象（类似字典），含3个shape=(2,128)的张量
        print('文本编码：', encodings)  # dict
        # 预期 labels = [0, 1]（通用知识→0，专业咨询→1）
        print('标签：', labels)  # 标签： [0, 1]

    # todo 3. --------数据预处理3. 返回 Dataset类型的数据集--------
    def _create_dataset(self, encodings, labels):
        """将编码后的张量 + 整数标签 封装为 PyTorch Dataset 对象

        为什么需要 Dataset？
            transformers.Trainer 要求输入数据必须是 torch.utils.data.Dataset 子类实例。
            Dataset 协议定义了三个必须方法：__len__、__getitem__（以及可选的 __init__）。
            Trainer 内部通过 DataLoader 迭代 Dataset，每个 epoch 随机打乱样本顺序。

        设计选择：在方法内部定义类（而非模块顶层）
            - 优点：封装性好，DataSet 类不污染全局命名空间
            - 缺点：每次调用 _create_dataset 都会重新定义类对象（性能开销极小，可忽略）
            - 注意：不能把 DataSet 实例跨函数传递后重新创建（因为是局部类）

        :param encodings: _preprocess_data() 返回的编码字典（BatchEncoding）
        :param labels: 整数标签列表 [int]，如 [0, 1, 0, 1, ...]
        :return: DataSet 实例，可被 Trainer 的 DataLoader 迭代
        """

        # ---- 定义内联 Dataset 类 ----
        # 继承 PyTorch 标准 Dataset 基类
        # 基类来自: torch.utils.data.Dataset（抽象基类，定义 __getitem__ 和 __len__ 接口）
        class DataSet(torch.utils.data.Dataset):
            """将BERT编码张量与整数标签打包成可索引的样本集合

            核心接口：
                len(dataset)  → 返回样本总数（Trainer据此计算每个epoch的迭代步数）
                dataset[idx]  → 返回第idx条样本的字典（DataLoader据此组装batch）
            """

            def __init__(self, encodings, labels):
                """存储编码和标签为实例属性，供 __getitem__ 切片访问
                :param encodings: 批量编码字典，每个value是 shape=(N, 128) 的张量
                :param labels: 整数标签列表，长度=N
                """
                super().__init__()  # 调用父类 Dataset.__init__（虽然父类为空，但规范做法）
                self.encodings = encodings  # 保存张量：后续用 self.encodings['input_ids'][idx] 切片
                self.labels = labels  # 保存标签列表：后续用 self.labels[idx] 取整数

            def __len__(self):
                """返回数据集样本总数
                Trainer 用此值计算: iterations_per_epoch = ceil(len(dataset) / batch_size)
                例如: 400条训练数据 / batch_size=8 → 每epoch迭代50步
                """
                return len(self.labels)

            def __getitem__(self, idx):
                """获取第 idx 条样本，返回字典格式（Trainer/DataLoader 期望的格式）

                DataLoader 工作流程：
                    1. 根据 batch_size=8 采样8个随机idx
                    2. 对每个idx调用 __getitem__(idx) → 得到8个单样本字典
                    3. 默认 collate_fn 将8个字典按key合并：
                       8个 input_ids[128] → 堆叠为 tensor[8, 128]
                    4. 最终一个batch是 {"input_ids": [8,128], "labels": [8], ...}

                :param idx: 样本索引（0 ~ len-1）
                :return: 包含单条样本所有字段的字典，每个value为单样本张量
                """
                # print('idx--->\n', idx)
                '''提取第idx条数据，添加张量形式的标签，返回字典'''
                item = {
                    # input_ids: BERT的核心输入——token的数字ID序列
                    #   形状: [128]（单条样本，已填充到固定长度）
                    #   模型内部: 查 Embedding 矩阵 → [128, 768]（每个ID映射为768维向量）
                    'input_ids': self.encodings['input_ids'][idx],

                    # attention_mask: 告诉模型哪些位置是真实token、哪些是PAD
                    #   形状: [128]，真实token位置=1，PAD位置=0
                    #   作用: 自注意力计算时，PAD位置的注意力分数被设为-∞，softmax后≈0
                    #   如果不设mask，模型会把PAD当普通token计算，引入噪声
                    'attention_mask': self.encodings['attention_mask'][idx],

                    # token_type_ids: 区分句子A和句子B（BERT预训练NSP任务用）
                    #   形状: [128]，本任务是单句分类，全部为0
                    #   如果是句子对任务: 句A部分=0, 句B部分=1
                    #   保留此字段是为了兼容 BertForSequenceClassification 的 forward() 签名
                    'token_type_ids': self.encodings['token_type_ids'][idx],

                    # labels: 监督学习目标值，用于计算交叉熵损失
                    #   torch.tensor() 包装 → 标量张量 tensor(0) 或 tensor(1)
                    #   DataLoader collate 后变成 batch张量 tensor([0, 1, 0, ...])
                    #   模型内部: CrossEntropyLoss(logits, labels) → 标量loss → 反向传播
                    'labels': torch.tensor(self.labels[idx])
                    # 注意: 这里用 torch.tensor() 而非 torch.as_tensor()
                    #   因为 self.labels[idx] 是Python int，torch.tensor(int) 创建新张量
                    #   数据类型自动推断为 torch.int64（与CrossEntropyLoss要求的target类型一致）
                }
                return item

        # 实例化 DataSet，返回给调用方
        # 调用方示例（在 _train_model 中）：
        #   train_dataset = self._create_dataset(train_encodings, train_labels)
        #   然后传给 Trainer(train_dataset=train_dataset, ...)
        return DataSet(encodings, labels)

    def _test_CREATE_DATASET(self):
        """测试 _create_dataset()：验证Dataset对象是否正确封装编码和标签
        验证点：
            1. len(dataset) 返回正确的样本数量（=2）
            2. dataset[0] 返回字典，包含 input_ids/attention_mask/token_type_ids/labels
            3. 标签从字符串正确转为整数张量（"通用知识"→tensor(0)）
            4. 张量形状正确：input_ids shape=[128]（单条样本，填充后）
        核心原理：
            _create_dataset 内部定义了一个继承 torch.utils.data.Dataset 的局部类 DataSet，
            它实现了 __len__ 和 __getitem__ 协议，使 Trainer 内部的 DataLoader 可以按batch索引样本。
        """
        # 构造2条最小测试样本（1条通用知识 + 1条专业咨询），模拟真实训练数据的一个极小batch
        texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        labels = ["通用知识", "专业咨询"]
        # 第一步：将原始文本和字符串标签 → BERT编码张量 + 整数标签
        # 返回值：encodings(BatchEncoding字典), labels([0, 1] 整数列表)
        encodings, labels = self._preprocess_data(texts, labels)  # 文本编码和标签
        # 第二步：将编码张量 + 整数标签 → 封装为 DataSet 对象（PyTorch Dataset子类实例）
        # 这是 Trainer 能接收的标准数据格式
        dataset = self._create_dataset(encodings, labels)
        # ---- 验证点1：数据集长度（Trainer据此计算每epoch的迭代步数） ----
        print('数据集长度：', len(dataset))  # 预期输出: 2（2条样本）
        # ---- 验证点2：取第0条样本，触发 DataSet.__getitem__(0) ----
        print('数据集第一个样本：', dataset[1])
        # dataset[0] 调用的 DataSet.__getitem__ 函数
        # 返回的字典是单条样本的完整数据，DataLoader会按batch_size收集多条后collate成batch
        '''{
            'input_ids': tensor([101, 2345, ..., 102]), # 只有第0条的输入tokensID
            'attention_mask': tensor([1, 1, ..., 1]),  # 只有第0条的注意力掩码
            'token_type_ids': tensor([0, 0, ..., 0]), # 只有第0条的句子边界标记
            'labels': tensor(0) # 只有第0条的标签
        }'''

    # todo 4. --------定义并返回训练参数对象--------
    def _get_training_args(self):
        """构造并返回 TrainingArguments 对象（训练超参数配置）

        TrainingArguments 是 transformers.Trainer 的"配置说明书"，
        定义了训练过程的一切控制参数：学多久、每批多大、多久保存、用什么精度等。

        设计决策说明：
            - num_train_epochs=3: 500条小数据集，3轮足够收敛（数据少时轮数不宜过大）
            - batch_size=8: 平衡显存占用和梯度稳定性（8是BERT微调的经典选择）
            - eval每epoch一次: 500条数据100条验证，3epoch=3次评估，足够监控过拟合
            - save_total_limit=1: 磁盘空间有限，只保留最优模型即可
            - load_best_model_at_end=True: 防止最后一轮恰好过拟合导致部署劣质模型

        :return: TrainingArguments 实例，传给 Trainer(args=...) 使用
        """
        # 配置训练参数，返回训练参数对象
        # TrainingArguments 是 transformers 库的核心配置类
        # 它将训练过程的所有"旋钮"封装在一个对象中，Trainer 内部读取此对象执行训练循环
        training_args = TrainingArguments(
            output_dir=self.new_model_path,  # todo 检查点、日志、最终模型的保存路径
            # 如果目录不存在，Trainer 会自动创建
            # 训练中断后，可以通过指向该目录进行断点续训
            # 目录内会生成: checkpoint-100, checkpoint-200 等子目录 + trainer_state.json
            num_train_epochs=3,  # todo 训练轮数 2-4即可 过大容易导致过拟合
            # 3轮的含义：训练集400条 / batch_size=8 = 50步/epoch → 共150步梯度更新
            # 对于500条小数据集，3轮通常能收敛到90%+准确率
            per_device_train_batch_size=8,  # todo 每次训练迭代时，送入GPU/CPU的样本数量
            # 如果多显卡并行 每个设备的样本数量
            # 比如4张卡 全局Batch Size就是 8*4=32
            # 显存不足时请调小此值（如4或2），每多一个样本BERT需要额外约200MB显存
            # 8条 × 128长度 × 768隐藏维度 × 4字节(fp32) ≈ 每层激活约5MB × 12层 ≈ 60MB
            per_device_eval_batch_size=16,  # todo 验证(每个设备的)批次大小
            # 验证阶段不需要计算梯度，显存占用较小
            # 比训练时的batch size更大以加快评估速度
            # 因为eval不存中间激活值(backward不需要)，可以开更大batch
            warmup_steps=20,  # todo 学习率预热步数
            # 训练前20步 学习率从0线性增加到默认的初始学习率。
            # 防止初期破坏预权重分布，避免初始震荡
            # 20步 / 50步每epoch ≈ 前40%的epoch内逐步升温，给分类头随机初始化一个"缓冲期"
            # learning_rate=2e-5                # todo 默认学习率5e-5，即 0.00005
            # 通常在 1e-5 到 5e-5 之间调整
            # 过高会破坏预训练权重，过低则收敛太慢
            # 此处使用默认5e-5（因为BERT分类微调官方推荐值）
            weight_decay=0.01,  # todo 权重衰减系数（L2 正则化系数）
            # 限制模型参数变得过大，防止过拟合 通常都是0.01
            # 每步更新时额外惩罚: param = param - lr * weight_decay * param
            logging_steps=10,  # todo 每隔多少步保存一次日志
            # 每10步向 TensorBoard / 控制台 打印一次 loss、lr、grad_norm 等指标
            # 方便观察训练曲线是否健康（loss应单调下降，grad_norm不应爆炸）
            eval_strategy="epoch",  # todo 评估频率 每轮训练结束后进行验证评估.
            # 3个epoch → 触发3次完整验证集预测 → 3次accuracy/loss记录
            # "no" 不进行评估
            # "steps" 每隔n步评估一次(需要参数eval_steps=n)
            save_strategy="epoch",  # todo 保存频率 每轮训练结束后, 保存模型检查点.
            # 与eval_strategy一致 → 每epoch评估后，如果比之前好就保存checkpoint
            # 必须 save_strategy >= eval_strategy 频率，否则load_best_model_at_end无法生效
            load_best_model_at_end=True,  # todo 训练结束后加载验证集表现最好的模型.
            # 可以防止因为训练过度，保存频率>=评估频率才生效
            # eval_strategy必须设置为epoch或steps
            # 实际作用：训练结束不是用第3轮的模型，而是用loss最低那一轮的权重
            save_total_limit=1,  # todo 只保存一个检查点,即最优的模型,节省空间
            # 每个checkpoint约400MB（bert-base ~110M参数×4字节），只留1个节省磁盘
            metric_for_best_model="eval_loss",  # todo 以验证集的损失作为最优模型的评判标准
            # 默认情况下Loss越小越好
            # 如果用准确率Accuracy作为指标 需要额外设置
            #   greater_is_better=True
            # eval_loss 是交叉熵损失值，比accuracy更连续、更能反映模型置信度变化
            fp16=(True if self.device == 'cuda' else False),  # todo 是cuda就启用半精度训练
            # 显存占用减半 速度提升约2倍 通常不会损失精度
            # fp16: 将float32 → float16存储，矩阵乘法利用GPU的Tensor Core加速
            # CPU不支持fp16计算，所以仅在cuda设备启用
            # 注意：某些旧GPU(如GTX 10系列)不支持fp16，需要改用 fp32 或关闭
        )
        return training_args

    def _test_GET_TRAINING_ARGS(self):
        """测试 _get_training_args()：验证训练参数对象是否正确构建
        验证点：
            1. 返回的是 TrainingArguments 实例（而非None或普通字典）
            2. 打印出的参数值与代码配置一致（epochs=3, batch=8等）
            3. output_dir 正确指向微调模型保存路径
        """
        print('测试 ➡️ 查看完整的模型训练参数')
        training_args = self._get_training_args()
        # TrainingArguments 重写了 __repr__，print 时会格式化展示所有关键参数
        # 输出示例:
        #   TrainingArguments:
        #     output_dir=./models/bert-query-classifier-500-copy,
        #     num_train_epochs=3, per_device_train_batch_size=8, ...
        print('training_args--->\n', training_args)

    # todo 5. --------定义并返回训练对象--------
    def _get_trainer(self, train_dataset, val_dataset, training_args):
        """构建并返回配置好的Trainer对象（训练流程的执行引擎）

        Trainer 是 transformers 库提供的"开箱即用"训练循环封装器，
        内部自动处理：数据加载(DataLoader) → 前向传播 → 损失计算 → 反向传播 → 梯度更新 →
                      定期评估 → 检查点保存 → 日志记录 → 学习率调度

        你不需要手写 for epoch / for batch 循环，Trainer 全部代劳。

        :param train_dataset (torch.utils.data.Dataset): 用于模型微调的训练集
            - 必须是 _create_dataset() 返回的 DataSet 实例
            - Trainer 内部用 DataLoader 按 training_args.per_device_train_batch_size 取batch
        :param val_dataset (torch.utils.data.Dataset): 用于验证和监控模型过拟合情况的验证集
            - eval_strategy="epoch" → 每轮训练结束后，用整个val_dataset跑一次预测
        :param training_args (TrainingArguments): 训练超参数对象
            - 决定学多久、每批多大、保存策略、评估频率、精度(fp16)等
        :return: transformers.Trainer 模型训练器对象
            - 调用 trainer.train() 即可启动完整训练流程
        """

        # 自定义计算评估函数 返回准确率
        # eval_strategy="epoch" 时，Trainer 每轮训练结束会调用此函数计算验证指标
        # 如果不传此函数，Trainer 只报告 eval_loss（交叉熵），不报告 accuracy
        def compute_metrics(eval_pred):
            """计算评估指标（计算准确率）

            此函数由 Trainer 在评估阶段自动调用，签名固定为接收 EvalPrediction 对象。
            :param eval_pred: transformers.Trainer 传入的评估结果
                - eval_pred.predictions: np.ndarray shape=[N, num_labels]，模型输出的logits
                - eval_pred.label_ids:   np.ndarray shape=[N]，验证集的真实标签
            :return: dict，key是指标名，value是数值，会出现在训练日志中
            """
            # 接收模型输出的预测分数 和 真实标签
            # 元组解包：eval_pred 本质是 (predictions, label_ids) 的namedtuple
            logits, labels = eval_pred
            # 从分数里选出最高分的类别标签当做预测结果
            # np.argmax(logits, axis=-1): 沿最后一个维度(类别维度)取最大值的索引
            # axis=-1 表示最后一个维度，即类别维度
            # logits shape=[N, 2] → predictions shape=[N]，值域{0, 1}
            predictions = np.argmax(logits, axis=-1)
            # 对比预测结果和真实标签，计算准确率
            # (predictions == labels) 是逐元素比较 → 布尔数组 [True, False, True, ...]
            # .mean() 将True视为1、False视为0后求均值 → 即正确率
            accuracy = (predictions == labels).mean()
            print(f"accuracy: {accuracy:.4f}")
            '''举例：
            预测分数 logits = [
                [1.2, -0.5],   # 第1条样本：类别0分1.2，类别1分-0.5
                [0.3, 2.1],    # 第2条样本：类别0分0.3，类别1分2.1
                [-0.8, 0.6]    # 第3条样本：类别0分-0.8，类别1分0.6
            ]
            predictions = [0, 1, 1]  # argmax取每行最大值下标
            真实标签 labels = [0, 1, 0]
            np.argmax(logits, axis=-1) # 在每行（最后一维）取最大值下标
            predictions == labels # 逐一比对，返回[True, True, False] → [1, 1, 0]
            .mean() 求平均 (1+1+0)÷3≈0.667 # 66.7%
            最终返回 {"accuracy": 0.6667}
            '''
            # 返回字典格式：Trainer 会将此key-value对追加到评估日志中
            # 训练日志示例: "eval_accuracy": 0.95, "eval_loss": 0.12
            return {"accuracy": accuracy}

        # 构建并返回Trainer对象
        # Trainer 是 transformers 的训练/评估/预测统一接口
        # 传入的5个组件协同工作：
        #   model 提供网络结构 → args 控制训练节奏 → datasets 提供数据 → metrics 提供评估
        trainer = Trainer(
            model=self.model,  # 微调的模型 要被训练的基础模型（BertForSequenceClassification）
            # Trainer内部会: model.train() / model.eval() 切换模式, 自动处理多GPU(DataParallel)
            args=training_args,  # 训练参数（epochs/batch/lr/保存策略等全部由此控制）
            train_dataset=train_dataset,  # 训练集（每epoch遍历此数据集计算loss并更新参数）
            eval_dataset=val_dataset,  # 验证集（每epoch训练完后在此数据集上预测并计算accuracy）
            compute_metrics=compute_metrics  # 评估函数（在eval_dataset上计算自定义指标）
            # 不传此参数 → Trainer只报告loss；传了 → 额外报告accuracy到日志
        )

        return trainer  # 返回训练器对象

    def _test_GET_TRAINER(self):
        """测试 _get_trainer()：端到端验证数据→Dataset→Args→Trainer 的组装链路
        验证点：
            1. Trainer对象成功创建，内部各组件引用正确
            2. train_dataset 和 eval_dataset 被正确绑定
            3. compute_metrics 被正确注册（eval时会调用）
        注意：此测试不会真正训练（只创建对象），但会创建output_dir空目录
        """
        print('测试 ➡️ 创建模型训练对象')
        # 构造2条训练样本 + 2条验证样本（极小数据集，仅测试组装逻辑）
        train_texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        train_labels = ["通用知识", "专业咨询"]
        val_texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        val_labels = ["通用知识", "专业咨询"]
        # 文本编码和标签：原始文本+字符串标签 → BERT张量编码 + 整数标签列表
        train_encodings, train_labels = self._preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self._preprocess_data(val_texts, val_labels)
        # 获取训练集和验证集对象：编码张量+整数标签 → PyTorch Dataset实例
        train_dataset = self._create_dataset(train_encodings, train_labels)
        val_dataset = self._create_dataset(val_encodings, val_labels)
        # 获取训练参数对象：封装epochs/batch/lr/保存策略等超参数
        training_args = self._get_training_args()
        # 获取训练器对象：组装 model + datasets + args + metrics → 可执行的训练器
        trainer = self._get_trainer(train_dataset, val_dataset, training_args)
        print('trainer--->\n', trainer)
        # 输出示例: Trainer(tokenizer=None, model=BertForSequenceClassification, ...)
        # 注意：我们没给Trainer传tokenizer，所以显示None（不影响分类训练，生成式任务才需要）
        '''第一次运行测试函数会自动创建存放新微调模型的空目录，
        再次运行就会报错，因为文件夹里是空的——可以删除该空目录
        原因：TrainingArguments(output_dir=...) 在初始化时尝试校验路径，
        如果目录存在但缺少config.json/trainer_state.json等文件，会抛出异常。
        '''

    # todo 6. --------模型训练、评估--------
    def _train_model(self, data_file=Config.BERT_TRAIN_DATA):
        """模型训练主流程（总指挥）：串联所有子步骤，从原始数据到可部署模型

        完整执行链路（对应文件顶部的函数调用关系图）：
            ① _get_train_data_split()    → 读JSON，80/20划分
            ② _preprocess_data() ×2      → 文本→张量，标签→整数
            ③ _create_dataset() ×2       → 张量+标签→Dataset对象
            ④ _get_training_args()       → 构造超参数对象
            ⑤ _get_trainer()             → 组装Trainer(model+data+args+metrics)
            ⑥ trainer.train()            → 启动训练循环（前向→反向→更新）
            ⑦ model/tokenizer.save()     → 持久化到磁盘
            ⑧ _evaluate_model()          → 验证集最终评估

        此函数只需执行一次（训练阶段），训练完成后模型被保存，
        后续推理只需 QueryClassifier() + predict_category()，不再经过此函数。

        :param data_file: 训练数据的JSON文件路径（默认从Config读取）
            文件格式：每行一个JSON，如 {"query": "什么是Python", "label": "通用知识"}
        :return: None（训练结果通过日志输出，模型权重通过save_pretrained持久化）
        """
        # todo 1. 数据集：从JSON文件加载 → 文本列表 + 标签列表 → 80/20随机划分
        # 输入: JSON文件路径  输出: 4个列表(train/val × texts/labels)
        train_texts, val_texts, train_labels, val_labels = self._get_train_data_split(data_file)
        # todo 2. 文本转编码 标签转数字：字符串 → BERT张量（input_ids/attention_mask/token_type_ids）
        # 训练集和验证集分别编码（padding统一到128长度）
        train_encodings, train_labels = self._preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self._preprocess_data(val_texts, val_labels)
        # todo 3. 构建Dataset类型的训练集和测试集：编码张量 + 整数标签 → 可迭代的Dataset对象
        # Trainer 要求输入必须是 torch.utils.data.Dataset 实例
        train_dataset = self._create_dataset(train_encodings, train_labels)
        val_dataset = self._create_dataset(val_encodings, val_labels)
        logger.info(f'数据集加载完成，请稍候 ...')
        # 400条训练数据 → 后续 trainer.train() 内部按batch_size=8切分为50个mini-batch
        # todo 4. 创建训练参数对象：定义学习率、批次大小、epoch数、保存策略等
        training_args = self._get_training_args()
        # todo 5. 创建训练器对象：将模型+数据+参数+评估函数组装为可执行的训练引擎
        trainer = self._get_trainer(train_dataset, val_dataset, training_args)
        # todo 6. 模型训练：启动完整的 前向传播→损失计算→反向传播→参数更新 循环
        # 内部执行流程（每个step）：
        #   batch = dataloader.next()          # 取8条样本
        #   logits = model(**batch)            # 前向: BERT编码 + 分类头
        #   loss = CrossEntropy(logits, labels) # 计算损失
        #   loss.backward()                    # 反向传播: 计算所有参数的梯度
        #   optimizer.step()                   # 更新参数: param -= lr * gradient
        #   scheduler.step()                   # 更新学习率(warmup → 线性衰减)
        trainer.train()
        # todo 7. 保存模型：将训练好的权重 + 分词器 写入磁盘目录
        # save_pretrained 会保存: config.json + pytorch_model.bin(或safetensors) + special_tokens_map.json等
        # 下次 QueryClassifier() 初始化时，_load_model() 会检测到该路径存在，直接加载此模型
        self.model.save_pretrained(self.new_model_path)  # 保存模型权重(BERT编码器+分类头)
        self.tokenizer.save_pretrained(self.new_model_path)  # 保存分词器词表(与模型配套)
        logger.info(f'模型保存完成')
        # todo 8. 用验证集评估模型的准确率：输出classification_report + confusion_matrix
        # 这是最终指标报告，判断模型是否达到部署标准（通常要求accuracy>0.9）
        self._evaluate_model(val_texts, val_labels)

    def _evaluate_model(self, val_texts, val_labels):
        """用验证集评估模型性能（输出分类报告和混淆矩阵）

        此函数在两个场景被调用：
            1. _train_model() 的最后一步（训练刚结束，立即评估）
            2. _test_EVALUATE_MODEL() 测试函数（单独评估已训练的模型）

        评估流程：
            文本 → 分词编码 → Dataset → Trainer.predict() → 取argmax → 与真实标签对比 → 报告

        :param val_texts: 待评估的文本列表(需要预测的输入文本)
            类型: List[str]，如 ["什么是AI?", "报销标准是多少?", ...]
        :param val_labels: 文本对应的真实标签列表(已转为数字形式), 0:通用知识, 1:专业咨询
            类型: List[int]，如 [0, 1, 0, ...]
            注意：此处接收的是整数标签（在调用前已完成字符串→数字的转换）
        :return: 无,评估结果通过日志输出（classification_report + confusion_matrix）
        """
        # 1. 文本进行分词编码：原始文本字符串 → BERT的input_ids/attention_mask/token_type_ids张量
        # 与 _preprocess_data 中的编码逻辑一致，但此处不复用（因为不需要标签转换步骤）
        encodings = self.tokenizer(
            val_texts,  # 批量编码验证文本
            truncation=True,  # 超长截断到128
            padding='max_length',  # 短文本填充到128
            max_length=128,  # 固定序列长度，保证batch内shape一致
            return_tensors='pt'  # 返回张量
        )
        logger.info('开始评估模型性能')

        # 2. 将编码后的文本 和 真实标签封装为PyTorch的 DataSet对象.
        # Trainer.predict() 要求输入是 Dataset 实例（同train/eval一样）
        dataset = self._create_dataset(encodings, val_labels)
        # 3. 打印数据集信息: 验证数据集长度和第一个样本格式是否正确.
        # 调试用：确认编码和标签被正确绑定（如果标签错位，此处能看到）
        logger.info(f'输出数据集样本数量: {len(dataset)}')
        logger.info(f'输出第一个样本的格式(编码 + 标签): {dataset[0]}')

        # 4. 训练器对象 仅传入模型
        # predict() 模式只需要模型本身（不需要dataset/args/metrics）
        # Trainer 内部会: model.eval() → 禁用Dropout → 不计算梯度 → 逐batch前向推理
        trainer = Trainer(model=self.model)

        # 5. 执行预测：对整个验证集逐batch前向推理，收集所有logits
        # 返回 PredictionOutput 对象，包含: predictions(N×2的logits矩阵), label_ids, metrics
        predictions = trainer.predict(dataset)
        # print('predictions--->\n', predictions)

        # 6. 提示预测的标签：从logits矩阵中取每行最大值的索引 → 预测的类别(0或1)
        # predictions.predictions shape=[N, 2]（N条样本 × 2个类别的分数）
        # np.argmax(axis=-1) → shape=[N]，值域{0, 1}
        # print('predictions.predictions--->\n', predictions.predictions)
        pred_labels = np.argmax(predictions.predictions, axis=-1)
        # print('pred_labels--->\n', pred_labels)

        # 7. 输出分类结果报告：精确率(precision)/召回率(recall)/F1分数/支持数(support)
        # target_names 将数字标签映射为可读的中文类别名
        # 报告格式示例：
        #   类别      precision   recall   f1-score   support
        #   通用知识     0.95      0.92      0.94        48
        #   专业咨询     0.93      0.96      0.94        52
        #   accuracy     —         —        0.94        100
        report = classification_report(
            val_labels,  # 真实标签(ground truth)
            pred_labels,  # 模型预测标签
            # 把数字转成中文名称, 方便阅读.
            target_names=['通用知识', '专业咨询']
        )
        logger.info(f'输出分类结果报告: {report}')

        # 8. 输出混淆矩阵: 显示模型对每个类别的预测能力.
        # 混淆矩阵格式（2×2）：
        #   [[真通用→预测通用, 真通用→错误预测为专业],
        #    [真专业→错误预测为通用, 真专业→预测专业]]
        # 对角线越大越好（预测正确），非对角线越小越好（混淆越少）
        logger.info("输出混淆矩阵:")
        # sklearn.metrics.confusion_matrix
        logger.info(confusion_matrix(val_labels, pred_labels))

    # TODO 专门的评估模型的测试函数 和 self._evaluate_model函数效果一致
    # TODO 这个函数大概看看就行了 其实就是调用模型的过程
    def _test_EVALUATE_MODEL(self, random_state=42, test_size=0.2):
        """评估已训练模型的性能（使用划分的验证集）

        与 _evaluate_model() 的区别：
            _evaluate_model 只接收已准备好的 val_texts 和 val_labels（数字），执行评估
            此测试函数额外负责：加载原始数据 → 划分验证集 → 标签转数字 → 再调用 _evaluate_model

        为什么需要单独测试？
            训练完成后想重新评估（不重新训练），直接调用此函数即可。
            它用与训练时相同的 random_state 和 test_size，保证验证集划分完全一致。

        Args:
            random_state: 随机种子，默认为42，确保结果可复现（与训练时 _get_train_data_split 一致）
            test_size: 验证集比例，默认为0.2（20%），与训练时划分比例一致
        """
        print('评估 ➡️ 已训练模型的性能')
        # 加载测试数据：从原始JSON文件重新读取（不依赖训练时的内存数据）
        with open(Config.BERT_TRAIN_DATA, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f.readlines()]
        texts = [item['query'] for item in data]  # 提取所有查询文本
        labels = [item['label'] for item in data]  # 提取所有标签字符串

        # 划分训练集和验证集（与训练时保持一致）
        # random_state=42 + test_size=0.2 → 与 _get_train_data_split() 产生完全相同的划分
        # 前两个返回值(_)是train部分，我们不关心；后两个是val部分
        _, val_texts, _, val_labels = train_test_split(
            texts,  # 完整文本
            labels,  # 完整标签
            test_size=test_size,  # 验证集比例
            random_state=random_state  # 随机种子（与训练时相同→同一批数据做验证）
        )

        print(f"使用随机种子: {random_state}")
        print(f"验证集比例: {test_size}")
        print(f"验证集大小: {len(val_texts)} 条")

        # 将字符串标签转换为数字标签
        # self.label_map == {"通用知识": 0, "专业咨询": 1}
        # _evaluate_model 期望接收的是整数标签，所以需要此处转换
        val_labels_numeric = [self.label_map[label] for label in val_labels]

        # 评估验证集：调用核心评估函数，输出classification_report + confusion_matrix
        self._evaluate_model(val_texts, val_labels_numeric)

    # todo 7. --------意图识别API--------
    def predict_category(self, query):
        """用训练好的模型对单个查询进行分类, 判断它是"通用知识", 还是"专业咨询"

        这是整个 QueryClassifier 类对外暴露的唯一推理接口，
        被 rag_system.py 在每次用户提问时调用。

        推理流程（与训练完全独立，不需要Dataset/Trainer）：
            文本 → tokenizer编码 → model前向推理 → argmax取类别 → 返回中文标签

        调用示例：
            clf = QueryClassifier()  # 自动加载已微调模型
            clf.predict_category("什么是Transformer?")  → "通用知识"
            clf.predict_category("年假有多少天?")       → "专业咨询"

        :param query: 用户输入的查询文本, 例如: 什么是AI?  我的报销单被拒了怎么办?
            类型: str
        :return: 意图识别的分类结果, 要么是"通用知识", 否则是"专业咨询"
            类型: str
            如果模型未加载，降级返回"通用知识"（让后续大模型直接回答）
        """
        # 检查已训练好的模型是否加载
        # 防御性编程：如果_init_中_load_model失败（如文件损坏），model仍为None
        # 此时不崩溃，而是降级为"通用知识"（让RAG系统跳过分类，直接走大模型回答路径）
        if self.model is None:
            logger.error("模型未加载")
            return '通用知识'  # 后续直接调用大模型回答query

        # 对输入查询的文本进行编码：单条文本 → BERT张量（与训练时的预处理一致）
        # tokenizer是全局共享的（在__init__中创建），保证编码规则与训练时完全相同
        encoding = self.tokenizer(
            query,  # 用户提问文本（单条字符串，tokenizer也支持）
            truncation=True,  # 超长截断到128
            padding='max_length',  # 填充到128（保证模型输入shape一致）
            max_length=128,  # BERT位置编码最大支持512，但查询文本极短，128足够
            return_tensors='pt'  # 返回PyTorch张量（可直接送入GPU推理）
        )
        # print('encoding--->\n', encoding)
        # 将编码移到指定设备（GPU显存 or CPU内存）
        # tokenizer返回的张量默认在CPU上，GPU推理需要先转移到CUDA
        # 字典推导式：遍历所有key，对value调用 .to(device)
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        # print('encoding--->\n', encoding)
        '''{
            'input_ids': tensor([[101, 2769, 4638,  ...]], device='cuda:0'),  # 文本的数字ID
            'attention_mask': tensor([[1, 1, 1, ...]], device='cuda:0')       # 注意力掩码
            'token_type_ids': tensor([[0, 0, 0, ...]], device='cuda:0')       # 句子标记
        }'''

        # 模型进行预测
        # torch.no_grad(): 关闭梯度计算，节省显存、加速推理
        # 训练时需要梯度(反向传播)，推理时只需要前向输出(不需要梯度)，所以用此上下文管理器
        with torch.no_grad():  # 直接调用模型 不计算梯度
            # 进行分类预测并输出
            # **encoding 解包字典 → model(input_ids=..., attention_mask=..., token_type_ids=...)
            # BERT前向流程:
            #   input_ids → Embedding查找 → [1, 128, 768]
            #   → 12层Transformer编码 → [1, 128, 768]
            #   → 取[CLS]位置的向量 → [1, 768]
            #   → 分类头(Linear 768→2 + Dropout) → [1, 2] logits
            outputs = self.model(**encoding)
            # print('outputs--->\n', outputs)
            # 提取预测结果 outputs.logits是预测分数 shape=[1, 2]
            #   logits[0][0] = 类别0("通用知识")的分数
            #   logits[0][1] = 类别1("专业咨询")的分数
            # torch.argmax(logits, dim=-1): 在类别维度取最大值的索引 → tensor([0]) 或 tensor([1])
            # .item(): 将单元素张量转为Python int（0或1）
            prediction = torch.argmax(outputs.logits, dim=-1).item()
            # print('prediction--->', prediction)

        # 根据预测结果返回类别：整数 → 中文标签字符串
        # 反转 label_map: {"通用知识": 0, "专业咨询": 1} → {0: "通用知识", 1: "专业咨询"}
        # 这是推理阶段的"解码"步骤，与训练阶段的"编码"(标签字符串→整数)互为逆操作
        reverse_label_map = {v: k for k, v in self.label_map.items()}
        # print('reverse_label_map--->', reverse_label_map)
        # {"通用知识": 0, "专业咨询": 1} → {0: '通用知识', 1: '专业咨询'}
        # {0: '通用知识', 1: '专业咨询'}[0] → 通用知识
        # {0: '通用知识', 1: '专业咨询'}[1] → 专业咨询
        return reverse_label_map[prediction]

    def _test_PREDICT_CATEGORY(self):
        """测试 predict_category()：验证意图识别API对典型查询的分类准确性
        验证点：
            1. 通用知识类查询（数学、概念）→ 返回"通用知识"
            2. 专业咨询类查询（报销、考勤、IT规范）→ 返回"专业咨询"
            3. 模型已正确加载（_load_model走路径A加载微调模型）
        预期结果（模型训练好后）：4条查询全部分类正确
        注意：如果模型尚未训练（走路径B加载预训练模型），分类结果可能不准确
        """
        print('测试➡️ 查询问题的意图识别')
        # 测试分类：覆盖两类意图的典型表达
        queries = [
            "768除以12是多少？",  # 通用知识（数学计算，与公司制度无关）
            "出差住宿费每天能报多少？",  # 专业咨询（报销标准，涉及公司制度）
            "什么是机器学习？",  # 通用知识（概念定义，公开知识）
            "如何申请IT系统权限？",  # 专业咨询（申请流程，涉及公司制度）
            "晚饭吃什么呢？"  # 通用知识（个人生活，与公司制度无关）
        ]
        # 创建分类器实例：__init__ → _load_model() → 检测到微调模型路径存在 → 加载
        # 如果微调模型不存在，此处会加载bert-base-chinese（未训练），分类结果不可靠
        query_classify = QueryClassifier()
        for q in queries:
            # 核心推理：文本 → 编码 → 前向 → argmax → 中文标签
            result = query_classify.predict_category(q)
            print(f"查询: {q}")
            print(f"分类: {result}\n")


if __name__ == '__main__':
    query_classify = QueryClassifier()
    print('测试开始 ... ')

    '''初始化'''
    # query_classify._test_INIT()

    '''训练集 验证集'''
    # query_classify._test_GET_TRAIN_DATA_SPLIT()

    # '''文本编码成数字(列号)'''
    # query_classify._test_PREPROCESS_DATA()

    # '''构建数据集'''
    # query_classify._test_CREATE_DATASET()

    # '''模型训练参数'''
    # query_classify._test_GET_TRAINING_ARGS()

    # '''模型训练对象'''
    # query_classify._test_GET_TRAINER()

    '''模型训练、评估'''
    # query_classify._train_model()

    '''意图识别：预测问题类别'''
    query_classify._test_PREDICT_CATEGORY()
