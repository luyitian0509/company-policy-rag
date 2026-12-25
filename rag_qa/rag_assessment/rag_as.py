"""
=============================================================================
RAGAS 评估脚本 (rag_as.py)
=============================================================================
【功能说明】
本脚本使用 RAGAS（Retrieval-Augmented Generation Assessment）框架，对 RAG（检索增强生成）
系统的输出质量进行量化评估。通过四个核心指标（忠实度、答案相关性、上下文精确率、上下文召回率）
全面衡量 RAG 系统在回答准确性、上下文利用率等方面的表现。

【前置条件】
- 已安装 ragas、datasets、langchain_ollama（或 langchain_community）等依赖
- 已准备好评估数据文件 rag_evaluate_data.json
- 若使用本地模型：确保 Ollama 服务已启动，且已拉取 qwen2.5:7b 和 mxbai-embed-large 模型
- 若使用云端模型：确保环境变量 AliApiKey 已正确配置

【输出】
- 控制台打印评估结果
- 保存为 CSV 文件 rag_as.csv
=============================================================================
"""

# ======================== 标准库导入 ========================
import json  # 用于读取 JSON 格式的评估数据文件
import os  # 用于读取环境变量（如 API Key），当前主要用于云端模型配置

# ======================== Todo 1: 核心导包 ========================
# 导入 ragas 评估框架的核心 API 和预定义指标
from ragas import evaluate  # ragas 的主评估函数，接收数据集和指标列表，返回各指标的评分结果
from ragas.run_config import RunConfig  # 运行配置类，用于控制并发数、超时时间、重试策略等

# 导入 ragas 的四大核心评估指标（每个指标独立评估 RAG 系统的不同维度）
from ragas.metrics import (
    faithfulness,  # 【忠实度】衡量生成的答案是否完全基于检索到的上下文内容。
    #   原理：将答案拆解为多个 claims，逐一验证是否有上下文支撑。
    #   得分低 → 存在"幻觉"（模型编造了上下文中不存在的信息）
    #   范围：0（完全不忠实）~ 1（完全忠实）

    answer_relevancy,  # 【答案相关性】衡量生成的答案与用户问题之间的语义相关程度。
    #   原理：将答案反向生成若干"模拟问题"，计算与原问题的向量相似度均值。
    #   得分低 → 答案答非所问、冗余信息过多或偏离主题
    #   范围：0（完全不相关）~ 1（高度相关）

    context_precision,  # 【上下文精确率】衡量检索到的上下文段落中，有效信息的排序质量。
    #   原理：判断上下文列表中，真正包含答案的片段是否排在前面。
    #   得分低 → 检索结果噪音多、排序不合理（无关内容排在前面）
    #   范围：0（完全不精确）~ 1（排序完美）

    context_recall  # 【上下文召回率】衡量检索到的上下文是否覆盖了回答所需的全部信息。
    #   原理：将标准答案拆解为 claims，逐一验证是否能从上下文中找到依据。
    #   得分低 → 检索遗漏了关键信息（该召回的内容没召回来）
    #   范围：0（完全未召回）~ 1（全部召回）
)

# 导入 HuggingFace Datasets 库的 Dataset 类
# RAGAS 要求输入数据必须为 Dataset 对象（底层基于 PyArrow 列式存储，支持批量处理）
from datasets import Dataset

# ======================== Todo 2: 模型及相应配置 ========================
# 本步骤选择用于评估的两种模型：
#   ① LLM（大语言模型）：用于评判答案的忠实度、相关性等语义指标（需要强大的推理能力）
#   ② Embeddings（嵌入模型）：用于计算文本向量相似度（answer_relevancy 等指标依赖）
''' ⚠️ 重要提示：无论使用云上模型还是本地模型，RAGAS 评估都很慢！
     原因：每条样本的每个指标都需要调用 LLM 做多次推理，总请求量 = 样本数 × 指标数 × 子步骤数。
     建议：先用少量样本（3~5条）测试流程是否跑通，再扩展全量评估。'''

# ---------- 方案 A（当前启用）：使用 Ollama 本地模型 ----------
# 优点：免费、隐私安全、无网络依赖；缺点：需要本地 GPU、速度较慢
from langchain_ollama import ChatOllama, OllamaEmbeddings

# 配置大语言模型：qwen2.5:7b（用于指标计算中的语义判断）
# llm = ChatOllama(
#     model="qwen2.5:7b",              # Ollama 中已拉取的模型名称
#     base_url="http://localhost:11434", # Ollama 本地服务默认地址
#     # --- 以下为可选的性能优化参数（取消注释即可生效）---
#     # temperature=0,              # 评估场景下固定为0，消除随机性 → 结果可复现 + 减少token生成 → 提速
#     # num_ctx=1024,               # 限制上下文窗口为1024 tokens，大幅降低显存占用（适合小显存GPU）
#     # num_predict=512,            # 限制最大输出长度为512 tokens，评估无需长文本生成
#     # request_timeout=600,        # 单次请求超时设为10分钟，防止本地推理慢导致连接中断
#     # extra_body={
#     #     "format": "json"        # 强制模型输出严格 JSON 格式，减少解析失败重试
#     # }
# )

# 配置向量嵌入模型：mxbai-embed-large（用于计算文本语义相似度）
# 注意：嵌入模型必须与 LLM 是同一 Ollama 服务下可用的模型
# embeddings = OllamaEmbeddings(
#     model="mxbai-embed-large:latest",  # 本地嵌入模型名称（需提前 ollama pull）
#     base_url="http://localhost:11434"  # Ollama 服务地址
# )

# 配置 RAGAS 评估的运行参数（控制并发、超时、重试）
# run_config = RunConfig(
#     # timeout=600,      # 【可选】单次 LLM 请求超时时间（秒），本地推理慢时可适当加大
#     max_workers=1,      # 【关键】本地 Ollama 必须设为 1（串行）！
#                         #   原因：Ollama 单进程加载模型到 GPU，并发请求会导致 OOM 或排队超时
#     max_retries=2       # 单次请求失败后最多重试 2 次，应对偶发的网络/推理异常
# )

# ---------- 方案 B（已注释）：使用阿里云百炼 API 模型 ----------
# 优点：速度快、无需本地GPU；缺点：需要API Key、按token计费、需联网
from langchain_community.chat_models import ChatTongyi
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings

# 配置大语言模型：通义千问（用于语义评判）
llm = ChatOpenAI(
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    model="qwen3.7-flash-2026-07-15",
    temperature=0,  # 评估场景固定为0，结果可复现且提速
    extra_body={"enable_thinking": False},  # 修改点2：关闭思考模式，允许 n>1 批量调用
    api_key=os.getenv('AliApiKey')  # 从系统环境变量读取 API Key，避免硬编码
)

# 配置向量嵌入模型：通义 text-embedding（用于相似度计算）
embeddings = DashScopeEmbeddings(
    model="qwen3.7-text-embedding-flash",
    dashscope_api_key=os.getenv('AliApiKey')
)
# 配置并发数、超时时间（云端 API 支持并发，可大幅提速）
run_config = RunConfig(
    # timeout=120,      # 云端响应快，超时设为 120 秒即可
    max_workers=4,  # 并发请求数，根据 API 限流调整（一般 4~16，过高会触发限流报错）
    max_retries=2  # 失败重试次数
)

# ======================== Todo 3: 加载评估数据集 ========================
# 评估数据文件 rag_evaluate_data.json 的结构示例：
# [
#   {
#     "question": "用户提出的原始问题",
#     "answer": "RAG系统生成的答案",
#     "context": ["检索到的上下文片段1", "上下文片段2", ...],
#     "ground_truth": "人工标注的标准答案（参考答案）"
#   },
#   ...
# ]
# 说明：ground_truth 是 RAGAS 评估的"金标准"，没有它则 context_recall 等指标无法计算

# 以 UTF-8 编码打开 JSON 文件，读取全部评估样本
with open('rag_evaluate_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)  # json.load 直接解析文件对象 → 返回 Python list/dict
    # 对比：json.loads(json_string) 用于解析字符串；json.load(file_object) 用于解析文件

# 打印加载信息，方便确认数据是否正确读取
print(f'加载的评估样本数量: {len(data)}')
if data:  # 非空检查，防止后续处理空列表报错
    print('data--->', type(data))  # [{}, {}, ...]
    print(f'查看第一条评估样本: {data[0]}')

# ======================== Todo 4: 转换数据格式 ========================
# RAGAS 要求数据以"列式字典"格式传入 Dataset.from_dict()，即：
#   key = 字段名, value = 该字段所有样本的值组成的列表
# 将原始的"行式"JSON（每条记录一个dict）转换为"列式"结构

eval_data = {
    # 'question': 用户原始问题列表 → RAGAS 内部字段名固定为 question
    'question': [item['question'] for item in data],

    # 'answer': RAG 系统实际生成的答案列表 → 评估忠实度和相关性的对象
    'answer': [item['answer'] for item in data],

    # 'contexts': 检索到的上下文列表（注意字段名为复数 contexts）
    #   每个元素本身是一个 list[str]（可能有多段上下文），因此是 list of list
    'contexts': [item['context'] for item in data],

    # 'ground_truth': 人工标注的标准答案列表 → 用于计算 context_recall 的参照
    'ground_truth': [item['ground_truth'] for item in data]
}
# print('eval_data--->', eval_data)
# 将列式字典转换为 HuggingFace Dataset 对象（RAGAS evaluate 函数要求此类型）
dataset = Dataset.from_dict(eval_data)
print(f'转换后的数据集: {dataset}')


# ======================== Todo 5: 执行 RAGAS 评估 ========================
# evaluate() 是 RAGAS 的核心函数，内部流程：
#   1. 遍历每条样本（或按 metric 并行）
#   2. 对每个指标，调用 llm 进行多轮语义判断/推理
#   3. 调用 embeddings 计算向量相似度（answer_relevancy 用到）
#   4. 汇总所有得分，返回 EvaluationResult 对象
result = evaluate(
    dataset=dataset,  # 转换好的评估数据集
    metrics=[  # 指定要计算的指标列表（可按需增减）
        faithfulness,  # 忠实度
        answer_relevancy,  # 答案相关性
        context_precision,  # 上下文精确率
        context_recall  # 上下文召回率
    ],
    llm=llm,  # 用于语义评判的大语言模型
    embeddings=embeddings,  # 用于相似度计算的嵌入模型
    run_config=run_config  # 并发/超时/重试等运行配置
)

# ======================== Todo 6: 输出并保存评估结果 ========================
# 在控制台打印完整的评估结果（包含各指标的均值、各样本的明细得分）
print(f'RAGAS评估结果: {result}')

# 将结果转换为 Pandas DataFrame 并保存为 CSV 文件，便于后续用 Excel/可视化分析
# encoding='utf-8-sig'：添加 BOM 头，确保 Windows Excel 打开 CSV 时中文不乱码
result.to_pandas().to_csv('rag_as.csv', index=False, encoding='utf-8-sig')
print("✅ 评估结果已保存至 rag_as.csv")
