import re
import torch
from typing import List
from transformers import AutoTokenizer, AutoModelForTokenClassification
from langchain_text_splitters import CharacterTextSplitter

# 本地模型路径
model_path = '../models/nlp_bert_document-segmentation_chinese-base'


class AliTextSplitter(CharacterTextSplitter):
    """
    基于BERT模型的中文文本段落分割器。

    工作流程：
        1. 预处理：根据是否为PDF文本进行格式清洗。
        2. 句子级切分：利用中文标点符号将整段文本切分为独立句子。
        3. 段落级分割：使用 nlp_bert_document-segmentation_chinese-base 模型
           对每个句子进行逐句推理，判断其是否为"新段落的起始边界"，
           再依据概率阈值将句子重新聚合为段落。
        4. 后处理：清理输出文本中多余的空白字符。

    继承关系：
        继承自 langchain_text_splitters 的 CharacterTextSplitter，
        但完全重写了 split_text 方法，使用语义模型替代了简单的字符截断策略。

    Attributes:
        pdf (bool): 是否针对PDF提取的文本进行预处理（去除多余换行和空格）。
        device (str): 模型推理设备，"cpu" 或 "cuda"。
        tokenizer: HuggingFace AutoTokenizer，用于将文本编码为模型输入张量。
        model: HuggingFace AutoModelForTokenClassification，段落边界分类模型。
    """

    def __init__(self, pdf: bool = False, device: str = "cpu", **kwargs):
        """
        初始化分割器，加载BERT模型和分词器。

        Args:
            pdf (bool): 是否为PDF来源文本，True时会进行额外的空白清理预处理。
            device (str): 推理设备标识，如 "cpu"、"cuda"、"cuda:0" 等。
            **kwargs: 透传给父类 CharacterTextSplitter 的关键字参数，
                      例如 separator、chunk_size、chunk_overlap 等（本类中未实际使用，
                      仅保留接口兼容性）。
        """
        # 调用父类 CharacterTextSplitter 的 __init__，传入透传参数
        super().__init__(**kwargs)
        # 记录当前是否为PDF文本模式
        self.pdf = pdf
        # 记录目标推理设备（CPU / GPU）
        self.device = device

        # ==================== 模型加载（仅执行一次） ====================
        # 从本地路径加载分词器（BERT tokenizer）
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # 从本地路径加载段落边界分类模型（Token Classification 架构）
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)

        # 将模型参数和缓冲区移动到指定设备（CPU 或 GPU）
        self.model.to(self.device)
        # 切换为评估模式：关闭 Dropout、BatchNorm 等训练专用层的行为
        self.model.eval()

    # ------------------------------------------------------------------
    #  内部方法
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> List[str]:
        """
        按中文标点符号将连续文本切分为独立句子列表。

        切分规则：
            - 以 "。！？；：…" 这6种中文句末/句中标点作为分隔依据。
            - 使用 re.split 配合捕获组，使标点本身保留在结果中，
              再通过两两配对（句子 + 标点）还原为完整句子。
            - 若整段文本不含任何上述标点，则将整段作为一个句子返回。

        Args:
            text (str): 待切分的原始文本。

        Returns:
            List[str]: 切分后的句子列表，每个句子末尾保留其对应的标点符号。
        """
        # 定义用于句子分割的中文标点符号集合
        sentence_delimiters = ['。', '！', '？', '；', '：', '…']

        # 构建正则表达式：用捕获组 () 将标点单独捕获为独立的 split 结果片段
        # re.escape 确保特殊字符（如 "…" 可能被解析为量词）不被误读, 把字符串中所有对正则表达式有特殊含义的字符，转义成普通字符（字面量），
        pattern = '([' + ''.join(re.escape(d) for d in sentence_delimiters) + '])'
        # print(f"Pattern: {type(pattern)}, {pattern}")

        # 执行正则分割：
        #   输入:  "句子A。句子B！"
        #   输出:  ["句子A", "。", "句子B", "！"]  （标点被单独拆出）
        parts = re.split(pattern, text)
        # print("parts--->\n", len(parts), parts)

        # ---------- 重组：将"内容片段"与其后的"标点"拼回完整句子 ----------
        # parts 列表结构为 [内容0, 标点0, 内容1, 标点1, ...]
        # 因此以步长2遍历，每次取 parts[i] + parts[i+1]
        sentences = []
        # （保留变量，实际未使用，仅用于可读性）
        current_sentence = ""
        for i in range(0, len(parts), 2):
            if i + 1 < len(parts):
                # 正常情况：内容 + 紧跟其后的标点 → 完整句子
                sentence = parts[i] + parts[i + 1]
            else:
                # 边界情况：最后一段没有后续标点（文本末尾无标点）
                sentence = parts[i]

            # 过滤掉纯空白片段，并去除首尾多余空白后保留
            if sentence.strip():
                sentences.append(sentence.strip())

        # 兜底处理：若文本中不含任何已知标点，则整段视为一个"句子"
        if not sentences and text.strip():
            sentences = [text.strip()]

        return sentences

    def _segment_with_model(self, sentences: List[str], threshold: float = 0.5) -> List[str]:
        """
        利用 BERT 段落分割模型对句子列表进行语义级别的段落划分。

        算法思路：
            1. 对每个句子单独编码并通过模型推理，得到该句子第一个token
               属于"新段落起始"类别（label=1）的概率。
            2. 逐句扫描：如果下一个句子的边界概率 >= threshold，
               则在当前位置断开，开启新段落。
            3. 最后将未闭合的段落补充到结果列表中。

        Args:
            sentences (List[str]): _split_sentences 输出的句子列表。
            threshold (float): 段落边界判定阈值，范围 (0, 1)。
                - 值较小（如 0.3）→ 更容易触发分割 → 段落更多更短。
                - 值较大（如 0.8）→ 更难触发分割 → 段落更少更长。

        Returns:
            List[str]: 划分后的段落列表。每个元素是若干句子拼接后的段落文本。
        """
        # ---------- 边界 / 空输入处理 ----------
        # 句子列表为空 → 无内容可分割
        if not sentences:
            return []

        # 仅有一个句子 → 无法构成"段落边界"，直接原样返回
        if len(sentences) == 1:
            return [sentences[0]]

        # ---------- 第一阶段：逐句推理，收集边界概率 ----------
        boundary_probs: List[float] = []  # 存储每个句子作为"新段落起点"的概率

        # 使用 torch.no_grad() 关闭梯度计算，节省显存/内存并加速推理
        with torch.no_grad():
            for i, sentence in enumerate(sentences):
                # 将句子文本编码为模型输入张量
                inputs = self.tokenizer(
                    sentence,
                    return_tensors='pt',  # 返回 PyTorch 张量
                    truncation=True,  # 超长句子截断
                    max_length=512,  # 最大序列长度
                    padding='max_length'  # 不足最大长度的部分填充 [PAD]
                )
                # print('inputs1--->\n', inputs)

                # 确保输入张量与模型处于同一设备（CPU / GPU）
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                # print('inputs2--->\n', inputs)

                # 模型前向推理：输出每个token在各类别上的 logits
                #   outputs.logits 形状: [batch_size, seq_len, num_classes]
                #   num_classes 通常为 2（0=非边界, 1=段落起始边界）
                outputs = self.model(**inputs)
                # print('outputs.logits--->\n', outputs.logits.shape, outputs.logits)

                # 将 logits 转换为概率分布（softmax 归一化）
                probs = torch.softmax(outputs.logits, dim=-1)
                # print('probs--->\n', probs)

                # 取 [CLS] 位置（序列第0个token）的类别概率，
                # 其中 label=1 代表"当前token是新段落起始"
                # 形状说明：probs[0, 0, 1] → batch=0, token=0(CLS), class=1
                sentence_prob = probs[0, 0, 1].item()
                boundary_probs.append(sentence_prob)

        # print("boundary_probs--->\n", len(boundary_probs), boundary_probs)

        # ---------- 第二阶段：根据概率阈值聚合为段落 ----------
        paragraphs: List[str] = []       # 最终段落列表
        current_paragraph: List[str] = []  # 当前正在构建的段落（句子缓冲区）

        for i, sentence in enumerate(sentences):
            # 将当前句子加入正在构建的段落
            current_paragraph.append(sentence)

            # 关键判断：查看"下一个句子"的边界概率是否超过阈值
            #   - i < len(sentences) - 1：确保不是最后一个句子（无"下一个"）
            #   - boundary_probs[i + 1] >= threshold：下一个句子大概率是新段落起点
            if i < len(sentences) - 1 and boundary_probs[i + 1] >= threshold:
                # 闭合当前段落，将句子列表拼接为字符串
                paragraphs.append(''.join(current_paragraph))
                # 重置缓冲区，开始构建新段落
                current_paragraph = []

        # 将循环结束后剩余的句子（最后一个未闭合段落）加入结果
        if current_paragraph:
            paragraphs.append(''.join(current_paragraph))

        return paragraphs

    # ------------------------------------------------------------------
    #  公开方法
    # ------------------------------------------------------------------

    def split_text(self, text: str, threshold: float = 0.5) -> List[str]:
        """
        文本分割主入口：将原始文本按语义切分为段落列表。

        完整流程：
            1. 预处理（可选，PDF模式）→ 清理多余空白/换行
            2. 句子级切分 → _split_sentences
            3. 模型语义分割 → _segment_with_model（句子数 > 1 时）
            4. 后处理 → 去除多余换行、过滤空段落

        Args:
            text (str): 输入的原始文本（可以是整篇文档或任意长度的段落）。
            threshold (float): 段落边界判定阈值，默认 0.5。
                传递给 _segment_with_model，值越大段落越少越长。

        Returns:
            List[str]: 分割后的段落列表。若输入为空或仅含空白，返回空列表。
        """
        # ---------- Step 1: PDF 文本预处理 ----------
        # PDF 提取的文本常带有大量多余换行、制表符和连续空行，需要清洗
        if self.pdf:
            # 将连续3个及以上的换行合并为单个换行
            text = re.sub(r"\n{3,}", r"\n", text)
            # 将任意空白字符（空格、制表符等）统一替换为单个空格
            text = re.sub(r'\s', " ", text)
            # 移除连续两个换行（空行）
            text = re.sub(r"\n\n", "", text)

        # ---------- Step 2: 按标点切分为句子 ----------
        sentences = self._split_sentences(text)
        # print("sentences--->\n", len(sentences), sentences[:5])

        # ---------- Step 3: 模型语义段落分割 ----------
        if len(sentences) > 1:
            # 句子数量 >= 2，有足够上下文让模型判断段落边界
            paragraphs = self._segment_with_model(sentences, threshold)
        else:
            # 句子太少（0或1个），无法进行语义分割，直接返回原文
            paragraphs = [text] if text.strip() else []

        # ---------- Step 4: 后处理 / 格式清理 ----------
        cleaned_paragraphs: List[str] = []
        for para in paragraphs:
            # 将段落内连续的多个换行压缩为单个换行，并去除首尾空白
            cleaned = re.sub(r'\n+', '\n', para.strip())
            # 过滤掉清理后变为空字符串的段落
            if cleaned:
                cleaned_paragraphs.append(cleaned)

        return cleaned_paragraphs


# ======================================================================
#  简化包装类
# ======================================================================
class SimpleAliTextSplitter:
    """
    AliTextSplitter 的轻量级包装器。

    设计目的：
        - 提供一个不直接继承 langchain CharacterTextSplitter 的独立接口，
          方便在没有 langchain 依赖的场景下使用。
        - 隐藏 threshold 等内部参数，暴露极简的 split_text(text) 接口。

    内部实现：
        组合了一个 AliTextSplitter 实例，所有分割逻辑委托给它完成。
        同时自身也加载了一份模型（与内部 splitter 各持一份），
        如需节省显存/内存，建议直接使用 AliTextSplitter。

    Usage:
        splitter = SimpleAliTextSplitter(device="cpu")
        paragraphs = splitter.split_text("需要分割的长文本...")
    """

    def __init__(self, pdf: bool = False, device: str = "cpu"):
        """
        初始化简化分割器。

        Args:
            pdf (bool): 是否启用PDF文本预处理模式。
            device (str): 推理设备，"cpu" 或 "cuda"。
        """
        self.pdf = pdf
        self.device = device

        # ---------- 自身加载一份模型（可用于独立推理，当前未直接调用） ----------
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        # ---------- 创建真正的分割器实例（委托执行所有分割逻辑） ----------
        # 注意：这里会再加载一次模型到内存/显存中。
        # 如果需要避免重复加载，可直接使用 AliTextSplitter 类。
        self.splitter = AliTextSplitter(pdf=pdf, device=device)

    def split_text(self, text: str) -> List[str]:
        """
        将输入文本分割为段落列表（简化接口）。

        Args:
            text (str): 待分割的原始文本。

        Returns:
            List[str]: 分割后的段落列表，使用默认阈值 0.5。
        """
        # 委托给内部 AliTextSplitter 执行完整的分割流程
        return self.splitter.split_text(text)


if __name__ == '__main__':
    # 测试文本
    test_text = '''移动端语音唤醒模型，检测关键词为“小云小云”。模型主体为4层FSMN结构，使用CTC训练准则，参数量750K，适用于移动端设备运行。模型输入为Fbank特征，输出为基于char建模的中文全集token预测，测试工具根据每一帧的预测数据进行后处理得到输入音频的实时检测结果。模型训练采用“basetrain + finetune”的模式，basetrain过程使用大量内部移动端数据，在此基础上，使用1万条设备端录制安静场景“小云小云”数据进行微调，得到最终面向业务的模型。后续用户可在basetrain模型基础上，使用其他关键词数据进行微调，得到新的语音唤醒模型，但暂时未开放模型finetune功能。'''

    # 创建分割器实例
    model_split = AliTextSplitter(device="cuda")
    # 可以改为 "cuda" 使用GPU（需要额外安装gpu版本的torch）

    # 执行分割
    result = model_split.split_text(text=test_text, threshold=0.5)

    # 打印结果
    print("原始文本长度:", len(test_text))
    print("分割后段落数:", len(result))
    print("\n分割结果:")
    for i, para in enumerate(result, 1):
        print(f"\n段落 {i}:")
        print(para)
        print(f"段落长度: {len(para)} 字符")
        print("-" * 50)