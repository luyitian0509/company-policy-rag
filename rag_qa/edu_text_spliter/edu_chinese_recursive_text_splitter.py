"""
企业制度智能问答 中文递归文本分割器模块。

本模块实现了针对中文文本优化的 RecursiveCharacterTextSplitter，
支持多级分隔符（段落、换行、中文标点、英文标点等）递归拆分，
适用于 RAG 场景下中文制度文档的文本分块处理。
"""

import re
from typing import List, Optional, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _split_text_with_regex_from_end(
        text: str, separator: str, keep_separator: bool
) -> List[str]:
    """
    从文本末尾使用正则表达式分割文本（自定义分割函数）。

    本函数是对标准 re.split 行为的增强，主要解决以下问题：
    - 标准 re.split 在 keep_separator=True 时，将分隔符附加到后一个片段的开头；
    - 本函数将分隔符附加到前一个片段的末尾（即"从末尾归并"），
      这样每个 chunk 以中文句末标点结尾，更符合中文自然断句习惯。

    设计思路：
        re.split 使用捕获组时返回交替的 [文本, 分隔符, 文本, 分隔符, ...]，
        本函数通过 zip 切片将这些交替元素重新配对，把分隔符"合并"到其
        前面的文本片段末尾，形成以分隔符结尾的完整句子。

    示例：
        输入: text="今天天气好。明天也不错。后天下雨。", separator="。"
        re.split 结果: ["今天天气好", "。", "明天也不错", "。", "后天下雨", "。", ""]
        本函数结果: ["今天天气好。", "明天也不错。", "后天下雨。"]

    Args:
        text: 待分割的原始文本字符串。可以是整篇文档或某个递归阶段的子片段。
        separator: 用于分割的正则表达式模式字符串（如 "。|！|？"）。
            注意：当 is_separator_regex=True 时，此参数应视为正则模式。
        keep_separator: 是否保留分隔符在分割结果中。
            - True: 分隔符被保留并附加到前一个片段末尾（归并操作）。
            - False: 分隔符被完全丢弃，只保留纯文本内容。

    Returns:
        List[str]: 分割后的非空文本片段列表。已过滤掉所有空字符串元素。
    """
    # 根据是否提供了有效分隔符，采用不同的分割策略
    if separator:
        if keep_separator:
            # ========== 保留分隔符的分割模式 ==========
            # 核心技巧：使用正则捕获组 () 包裹分隔符模式
            # 这样 re.split 不会丢弃分隔符，而是将其作为独立元素保留在结果中
            # 例如: re.split(r"(。)", "A。B。C") -> ["A", "。", "B", "。", "C"]
            #       re.split(r"(。|！)", "A。B！C") -> ["A", "。", "B", "！", "C"]
            _splits = re.split(f"({separator})", text)
            # print(f"_splits--->\n", _splits)

            # 将分隔符"归并"到其前面的文本片段中（从末尾方向合并）
            # 利用切片技巧：
            #   _splits[0::2] 取偶数索引 -> [text1, text2, text3, ...]（文本部分）
            #   _splits[1::2] 取奇数索引 -> [sep1, sep2, sep3, ...]（分隔符部分）
            # zip 将它们配对：[(text1, sep1), (text2, sep2), ...]
            # "".join 将每对拼接：[text1+sep1, text2+sep2, ...]
            # 效果：每个片段以对应的分隔符结尾，保持句子完整性
            splits = ["".join(i) for i in zip(_splits[0::2], _splits[1::2])]
            # print(f"splits--->\n", splits)

            # 处理边界情况：如果 _splits 总长度为奇数，说明最后一个元素是
            # 一段纯文本（后面没有对应的分隔符了，例如文本末尾没有句号的情况）
            # 此时需要将这段"尾巴"文本单独追加到结果列表末尾
            if len(_splits) % 2 == 1:
                splits += _splits[-1:]
        else:
            # ========== 不保留分隔符的分割模式 ==========
            # 直接使用 re.split 按分隔符切割，分隔符本身不出现在结果中
            # 例如: re.split(r"。", "A。B。C") -> ["A", "B", "C"]
            splits = re.split(separator, text)
    else:
        # ========== 无分隔符的兜底策略 ==========
        # 当 separator 为空字符串时（递归最深层），逐字符拆分文本
        # 这是最终的兜底手段，确保即使没有合适的标点分隔符也能将文本切分
        # 例如: list("你好") -> ["你", "好"]
        splits = list(text)

    # 过滤掉所有空字符串元素（分割可能产生空串，如连续分隔符 "。。" 的情况）
    return [s for s in splits if s != ""]


class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    """
    针对中文文本优化的递归字符文本分割器。

    继承自 langchain_text_splitters 的 RecursiveCharacterTextSplitter，
    在父类基础上做了以下关键定制：

    1. **中文标点分隔符支持**：增加了 。、！、？、；、， 等中文标点作为分隔符，
       确保分割点落在句子边界处，保持语义完整性。

    2. **"从末尾归并分隔符"策略**：使用自定义的 _split_text_with_regex_from_end
       替代默认的分割逻辑，使分隔符归属于前一个 chunk 的末尾（句子以标点结尾），
       而非归属于后一个 chunk 的开头，更符合中文阅读习惯。

    3. **多级递归分割**：当高优先级分隔符无法将文本切到 chunk_size 以内时，
       自动降级到下一级分隔符继续分割，直到逐字符拆分。

    适用场景：
        - RAG 系统中中文制度文档（制度、规范、手册）的文本分块预处理
        - 需要保持中文句子完整性的文本索引构建
        - 中英文混排的制度内容分割

    默认分隔符优先级（从高到低，数字越小优先级越高）：
        1. "\\n\\n"           —— 段落分隔（双换行/空行），粒度最粗
        2. "\\n"             —— 单换行符，保留原文格式中的换行
        3. "。|！|？"         —— 中文句末标点（句号、感叹号、问号）
        4. "\\.\\s|\\!\\s|\\?\\s" —— 英文句末标点后跟空白（避免切分数字如 "3.14"）
        5. "；|;\\s"          —— 中文/英文分号，用于分割并列分句
        6. "，|,\\s"          —— 中文/英文逗号，粒度最细的句子内分隔
    """

    def __init__(
            self,
            separators: Optional[List[str]] = None,
            keep_separator: bool = True,
            is_separator_regex: bool = True,
            **kwargs: Any,
    ) -> None:
        """
        初始化中文递归文本分割器。

        构造流程：
            1. 调用父类 __init__ 设置 chunk_size、chunk_overlap、keep_separator 等基础参数
            2. 确定分隔符列表（使用用户自定义或内置默认中文多级分隔符）
            3. 设置是否将分隔符视为正则表达式

        Args:
            separators: 自定义分隔符列表，按优先级从高到低排列。
                列表越靠前的元素优先级越高（越先被尝试用于分割）。
                若为 None 或空列表，则使用内置的默认中文分隔符列表。
                示例: ["\\n\\n", "\\n", "。|！|？"]
            keep_separator: 是否在分割结果中保留分隔符。默认为 True。
                - True:  每个 chunk 末尾保留原始标点（如 "今天天气好。"），
                          语义更完整，适合 RAG 检索场景。
                - False: 标点被丢弃（如 "今天天气好"），节省 token 但可能丢失语义。
            is_separator_regex: 分隔符是否作为正则表达式模式解析。
                默认为 True，因为默认分隔符中包含 "|"（或运算符）、"\\s"（空白符）
                等正则元字符，需要按正则语义解析。
                若设为 False，分隔符会被视为字面字符串，特殊字符会被 re.escape 转义。
            **kwargs: 传递给父类 RecursiveCharacterTextSplitter 的额外参数，
                常用参数包括：
                    - chunk_size (int): 每个文本块的最大字符数，默认 4000。
                        超过此长度的文本会被递归分割。
                    - chunk_overlap (int): 相邻文本块之间的重叠字符数，默认 200。
                        重叠区有助于保持跨块语义连续性，提升 RAG 召回率。
                    - length_function (Callable[[str], int]): 计算文本长度的函数，
                        默认 len。可自定义为基于 token 数的计算函数。
        """
        # 第一步：调用父类构造器，初始化 chunk_size、chunk_overlap、keep_separator 等
        # 父类负责存储这些基础配置参数供后续分割逻辑使用
        super().__init__(keep_separator=keep_separator, **kwargs)

        # 第二步：设置分隔符列表
        # 使用用户自定义的分隔符（若提供），否则使用内置的默认中文多级分隔符
        # 分隔符按优先级从高到低排列，分割时依次尝试直到能切出足够小的片段
        self._separators = separators or [
            "\n\n",              # 第一级：段落分隔（双换行）—— 识别自然段落边界
            "\n",               # 第二级：单换行 —— 保留列表项、标题等格式分隔
            "。|！|？",          # 第三级：中文句末标点 —— 最自然的中文句子分割点
            "\.\s|\!\s|\?\s",   # 第四级：英文句末标点+空白 —— 注意 \s 避免误切 "3.14" 等数字
            "；|;\s",            # 第五级：分号 —— 分割并列关系较长的复合句
            "，|,\s"             # 第六级：逗号 —— 最细粒度的句子内分隔，兜底级别
        ]

        # 第三步：设置正则解析标志
        # True 时分隔符直接作为正则模式使用，False 时会被 re.escape 转为字面量
        self._is_separator_regex = is_separator_regex

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """
        核心递归分割逻辑（重写父类方法）。

        算法流程（四步递归）：
            ┌─────────────────────────────────────────────────────┐
            │ 第一步：选择分隔符                                     │
            │   从 separators 列表中按优先级找到第一个在 text 中     │
            │   实际存在的分隔符（re.search 验证）                   │
            ├─────────────────────────────────────────────────────┤
            │ 第二步：初步分割                                       │
            │   使用选定的分隔符调用 _split_text_with_regex_from_end │
            │   将 text 切分为多个片段（splits）                     │
            ├─────────────────────────────────────────────────────┤
            │ 第三步：合并短片段 / 递归拆分长片段                     │
            │   - 短片段（len < chunk_size）→ 收集后合并成 chunk     │
            │   - 长片段（len >= chunk_size）→ 用下一级分隔符递归     │
            │   - 合并时自动添加 overlap（由父类 _merge_splits 处理）│
            ├─────────────────────────────────────────────────────┤
            │ 第四步：后处理                                         │
            │   去除首尾空白、合并连续多余换行、过滤空块              │
            └─────────────────────────────────────────────────────┘

        递归终止条件：
            - separators 列表耗尽（无更低优先级分隔符可用）
            - 分隔符为空字符串 ""（退化为逐字符拆分）
            - 所有片段长度均 <= chunk_size

        Args:
            text: 当前递归层级中待分割的文本片段。
                初始调用时为整篇文档，后续递归时为超长的子片段。
            separators: 当前可用的分隔符列表（按优先级从高到低）。
                初始调用时为 self._separators 完整列表，
                递归调用时为剩余的低优先级分隔符子列表。

        Returns:
            List[str]: 最终分割好的文本块列表。
                每个块的长度原则上不超过 chunk_size（极端情况下可能略超），
                相邻块之间保持 chunk_overlap 的字符重叠。
        """
        # 存放最终输出的文本块列表
        final_chunks = []

        # ========== 第一步：选择分隔符 ==========
        # 默认使用分隔符列表中的最后一个（优先级最低的，如逗号），
        # 因为如果高优先级分隔符都找不到匹配，就用最细粒度的兜底
        separator = separators[-1]
        # print(f"separator--->\n", separator)

        # 存储当前选定分隔符之后的剩余分隔符（用于递归时的下一级分割）
        new_separators = []

        # 遍历分隔符列表，找到第一个在 text 中确实存在的分隔符
        for i, _s in enumerate(separators):
            # print(f"_s--->\n", _s)
            # 准备正则模式：
            # - 如果 is_separator_regex=True，分隔符本身就是正则（如 "。|！|？"），直接使用
            # - 如果 is_separator_regex=False，分隔符是字面字符串，需转义特殊字符
            #   （例如 "." 转义为 "\."，"|" 转义为 "\|"）
            _separator = _s if self._is_separator_regex else re.escape(_s)
            # print(f"_separator--->\n", _separator)

            # 特殊情况：空字符串分隔符表示"无分隔符"，按字符逐字拆分
            # 这是最底层的兜底策略，确保文本一定能被分割
            if _s == "":
                separator = _s
                break

            # 使用 re.search 检查当前分隔符是否在文本中存在匹配
            # 只要文本中有任何一处包含该分隔符，就选用它
            if re.search(_separator, text):
                # 找到第一个匹配的分隔符，确定当前分割使用它
                separator = _s
                # print(f"separator--->\n", separator)
                # 记录剩余的低优先级分隔符，供后续递归使用
                # 例如 separators = ["\n\n", "\n", "。", "，"]，
                #       选中 "。"（索引2），则 new_separators = ["，"]
                new_separators = separators[i + 1:]
                # print(f"new_separators--->\n", new_separators)
                break

        # ========== 第二步：使用选定的分隔符进行初步分割 ==========
        # 再次确认分隔符的正则形式（用于分割操作）
        _separator = separator if self._is_separator_regex else re.escape(separator)
        # print(f"_separator--->\n", _separator)

        # 调用自定义分割函数，将文本按分隔符切分为多个片段
        # 关键区别：分隔符归属到前一个片段的末尾（而非后一个片段的开头）
        splits = _split_text_with_regex_from_end(text, _separator, self._keep_separator)
        # print(f"splits--->\n", splits)

        # ========== 第三步：合并短片段，递归拆分长片段 ==========
        # 用于临时收集长度未超标的短片段，稍后合并成完整的 chunk
        _good_splits = []

        # 合并片段时的连接符策略：
        # - keep_separator=True:  用空字符串 "" 连接（因为分隔符已经包含在每个片段末尾了）
        # - keep_separator=False: 用原始分隔符连接（因为分隔符被丢弃了，需要补回）
        _separator = "" if self._keep_separator else separator

        # 遍历所有分割后的片段，决定是收集合并还是递归拆分
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                # 当前片段长度未超过 chunk_size，属于"好片段"
                # 加入待合并列表，后续会与其他短片段一起合并成一个 chunk
                # 这样可以避免产生过多过短的碎片化文本块
                _good_splits.append(s)
            else:
                # 当前片段长度超标，需要单独处理

                # 先处理之前收集的短片段：将它们合并成完整的 chunk 输出
                if _good_splits:
                    # 调用父类 _merge_splits 方法：
                    # 该方法会将多个短片段拼接，并自动处理 chunk_overlap（重叠区）
                    # 返回一个合并后的 chunk 列表（可能产生多个 chunk，取决于总长度）
                    merged_text = self._merge_splits(_good_splits, _separator)
                    final_chunks.extend(merged_text)
                    # 重置收集器，准备下一轮短片段的收集
                    _good_splits = []

                # 处理当前超长片段
                if not new_separators:
                    # 没有更低优先级的分隔符可用了（已到达最底层）
                    # 无法继续细分，直接作为最终 chunk 保留
                    # 注意：这可能导致某个 chunk 长度超过 chunk_size
                    # 这是合理的妥协——宁可保留稍长的完整语义，也不强行截断
                    final_chunks.append(s)
                else:
                    # 还有更低优先级的分隔符可用，进行递归分割
                    # 将超长片段交给下一级分隔符继续处理
                    # 例如：一个包含逗号的长句，用"。"分割后仍超标，
                    #       则递归调用 _split_text 用"，"进一步分割
                    other_info = self._split_text(s, new_separators)
                    final_chunks.extend(other_info)

        # 循环结束后，检查是否还有未处理的短片段收集在缓冲区中
        # （循环最后一段文本可能都是短片段，没有触发 else 分支的 flush）
        if _good_splits:
            merged_text = self._merge_splits(_good_splits, _separator)
            final_chunks.extend(merged_text)

        # ========== 第四步：后处理清洗 ==========
        # 对每个最终 chunk 执行以下清理操作：
        # 1. chunk.strip()       —— 去除首尾空白字符（空格、制表符、换行等）
        # 2. re.sub(r"\n{2,}", "\n", ...) —— 将连续多个换行符合并为单个换行符
        #    （避免分割时产生多余空行，保持文本整洁）
        # 3. if chunk.strip() != "" —— 过滤掉清洗后为空的无效 chunk
        #    （防止空块进入 RAG 索引，减少噪声）
        return [re.sub(r"\n{2,}", "\n", chunk.strip())
                for chunk in final_chunks
                if chunk.strip() != ""]


# ==================== 测试入口 ====================
if __name__ == "__main__":
    # 创建一个中文递归文本分割器实例，chunk_size=150，重叠=30
    text_splitter = ChineseRecursiveTextSplitter(
        keep_separator=True,       # 保留标点分隔符
        is_separator_regex=True,   # 分隔符按正则解析
        chunk_size=150,            # 每个文本块最大 150 个字符
        chunk_overlap=30           # 相邻块之间重叠 30 个字符
    )
    # 测试用中文文本（对外贸易形势报告片段）
    ls = [
        """中国对外贸易形势报告（75页）。前 10 个月，一般贸易进出口 19.5 万亿元，增长 25.1%， 比整体进出口增速高出 2.9 个百分点，占进出口总额的 61.7%，较去年同期提升 1.6 个百分点。其中，一般贸易出口 10.6 万亿元，增长 25.3%，占出口总额的 60.9%，提升 1.5 个百分点；进口8.9万亿元，增长24.9%，占进口总额的62.7%， 提升 1.8 个百分点。加工贸易进出口 6.8 万亿元，增长 11.8%， 占进出口总额的 21.5%，减少 2.0 个百分点。其中，出口增 长 10.4%，占出口总额的 24.3%，减少 2.6 个百分点；进口增 长 14.2%，占进口总额的 18.0%，减少 1.2 个百分点。此外， 以保税物流方式进出口 3.96 万亿元，增长 27.9%。其中，出 口 1.47 万亿元，增长 38.9%；进口 2.49 万亿元，增长 22.2%。前三季度，中国服务贸易继续保持快速增长态势。服务 进出口总额 37834.3 亿元，增长 11.6%；其中服务出口 17820.9 亿元，增长 27.3%；进口 20013.4 亿元，增长 0.5%，进口增 速实现了疫情以来的首次转正。服务出口增幅大于进口 26.8 个百分点，带动服务贸易逆差下降 62.9%至 2192.5 亿元。服 务贸易结构持续优化，知识密集型服务进出口 16917.7 亿元， 增长 13.3%，占服务进出口总额的比重达到 44.7%，提升 0.7 个百分点。 二、中国对外贸易发展环境分析和展望 全球疫情起伏反复，经济复苏分化加剧，大宗商品价格 上涨、能源紧缺、运力紧张及发达经济体政策调整外溢等风 险交织叠加。同时也要看到，我国经济长期向好的趋势没有 改变，外贸企业韧性和活力不断增强，新业态新模式加快发 展，创新转型步伐提速。产业链供应链面临挑战。美欧等加快出台制造业回迁计 划，加速产业链供应链本土布局，跨国公司调整产业链供应 链，全球双链面临新一轮重构，区域化、近岸化、本土化、 短链化趋势凸显。疫苗供应不足，制造业“缺芯”、物流受限、 运价高企，全球产业链供应链面临压力。 全球通胀持续高位运行。能源价格上涨加大主要经济体 的通胀压力，增加全球经济复苏的不确定性。世界银行今年 10 月发布《大宗商品市场展望》指出，能源价格在 2021 年 大涨逾 80%，并且仍将在 2022 年小幅上涨。IMF 指出，全 球通胀上行风险加剧，通胀前景存在巨大不确定性。""",
    ]
    # 逐条文本进行分割并打印结果
    for inum, text in enumerate(ls):
        print('inum--->\n', inum)
        chunks = text_splitter.split_text(text)
        print(f"Total chunks: {len(chunks)}")
        for chunk in chunks:
            print('chunk--->\n', chunk)
