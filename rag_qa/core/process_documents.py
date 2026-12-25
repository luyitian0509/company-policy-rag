""" TODO 为啥要切父块和子块？
一句话：检索要"准"，生成要"全"，这俩需求天然矛盾，父子块就是用来同时满足它们的。

打个比喻：你去图书馆找"Python装饰器的用法"。
如果整本书是一个大块，你搜"装饰器"，这本书确实命中了，但你得翻遍300页才能找到那2页相关内容——LLM也一样，塞进去1200字的块，真正有用的可能就中间那两句，其余全是噪音，模型容易被无关信息带偏。
如果每句话是一个小块，你搜"装饰器"，精准命中了那一句话，但这句话可能是"它还能带参数"——没有上下文，LLM根本不知道"它"是谁，回答出来前言不搭后语。

父子块就是折中方案：
子块（300字）：相当于书的"索引条目"。每个子块语义聚焦，生成的向量能精确代表这一小段在讲什么。用户问"装饰器怎么带参数"，300字的子块向量跟问题的余弦相似度会非常高，检索命中率极高。
父块（1200字）：相当于"那一整页的内容"。子块命中后，不拿子块去给LLM，而是把它所属的父块（完整上下文）送过去。LLM看到的是有前因后果的完整段落，回答自然连贯、不丢信息。

落到项目代码里的实际流程：

用户提问
  ➡️ 问题转向量
  ➡️ 拿向量去Milvus搜子块（300字，精准匹配）
  ➡️ 命中3个子块，可能来自2个不同的父块
  ➡️ 按parent_id去重，提取2个父块（1200字，完整上下文）
  ➡️ BGE-Reranker对父块重排序
  ➡️ 取Top-M父块塞进Prompt给LLM生成回答

实际意义总结就三点：

1. 检索精度——小块向量语义集中，不会被无关内容稀释，相似度打分更准。
2. 生成质量——大块上下文完整，LLM不会断章取义，回答有前因后果。
3. 去重省token——3个子块可能都属于同一个父块，去重后只送1个父块，避免重复内容浪费LLM的上下文窗口。

如果只用一种块大小，要么检索不准（块太大），要么回答不全（块太小）。父子块把"找得准"和"答得全"拆成两步各自优化，这就是它存在的核心意义。
"""

import os
from datetime import datetime
from base import Config, logger
from langchain_core.documents import Document

# todo 导入自定义的文档加载器和文档分割器
from rag_qa.edu_document_loaders import (
    OCRDOCLoader, OCRPDFLoader, OCRIMGLoader,
    OCRPPTLoader, TextLoader, UnstructuredMarkdownLoader
)
from rag_qa.edu_text_spliter import (
    ChineseRecursiveTextSplitter, MarkdownTextSplitter
)

# ============================================================
# 文件类型 → 加载器 的映射表（策略模式）
# 作用：根据文件扩展名自动选择对应的文档加载器，实现"一个入口处理多种格式"
# 为什么用字典？—— 新增文件格式时只需在此处加一行，无需改动主流程代码
# ============================================================
document_loaders = {
    ".txt": TextLoader,  # 纯文本文件，使用 LangChain 内置加载器
    ".md": UnstructuredMarkdownLoader,  # Markdown 文件，使用 LangChain 内置加载器
    ".pdf": OCRPDFLoader,  # PDF 文件，使用自定义 OCR 加载器（处理扫描版/图片型 PDF）
    ".docx": OCRDOCLoader,  # Word 文档，使用自定义 OCR 加载器
    ".ppt": OCRPPTLoader,  # 旧版 PowerPoint，使用自定义 OCR 加载器
    ".pptx": OCRPPTLoader,  # 新版 PowerPoint，复用同一个加载器
    ".jpg": OCRIMGLoader,  # JPG 图片，使用自定义 OCR 加载器（图片中的文字识别）
    ".jpeg": OCRIMGLoader,  # JPEG 图片，复用同一个加载器
    ".png": OCRIMGLoader,  # PNG 图片，复用同一个加载器
}


# ============================================================
# 函数：从指定目录递归加载所有支持格式的文档
# 核心职责：
#   1. 遍历目录 → 识别文件类型 → 调用对应加载器 → 返回 Document 列表
#   2. 为每个 Document 注入元数据（source / file_path / timestamp），
#      供后续检索时做"溯源"和"制度类别过滤"
# ============================================================
def load_documents_from_directory(directory_path):
    """
    加载指定目录下的所有支持的文件类型，并添加元数据。

    处理流程：
      os.walk 递归遍历目录
        → 按扩展名匹配加载器
          → 调用 loader.load() 得到 [Document, ...]
            → 注入元数据（制度类别来源、文件路径、时间戳）
              → 汇总到 documents 列表返回

    :param directory_path: 要处理的文档数据的根目录路径
                           例如: '../data/company_docs'
    :return: List[Document] —— 所有加载成功的文档对象列表
    """
    # 初始化结果容器，最终会包含目录下所有支持格式的文档
    documents = []

    # 将字典的 key（扩展名）转为集合，加速后续的 "in" 判断（O(1) vs O(n)）
    supported_extensions = set(document_loaders.keys())
    # print('supported_extensions--->\n', supported_extensions)

    # os.walk 递归遍历：root=当前文件夹路径, dirs=子文件夹(忽略), files=当前文件夹下的文件列表
    for root, _, files in os.walk(directory_path):
        # print('root--->\n', root)
        # print('_--->\n', _)
        # print('files--->\n', files)

        # 从文件夹名称中提取"制度类别标签"
        # 目录命名约定：handbook_data / expense_data / attendance_data / it_spec_data
        # 去掉 "_data" 后缀 → "handbook" / "expense" / "attendance" / "it_spec"
        # 这个值会写入 metadata['source']，后续检索时可按制度类别过滤
        source = os.path.basename(root).replace("_data", "")
        # print('source--->\n', source)

        # 逐个处理当前文件夹下的每个文件
        for file in files:
            # 拼接出文件的绝对/相对路径，例如: '../data/company_docs/expense_data/费用报销管理制度.md'
            file_path = os.path.join(root, file)
            # print('file_path--->\n', file_path)

            # 提取扩展名并统一转小写，避免 ".PDF" 与 ".pdf" 不匹配
            # os.path.splitext('../data/company_docs/expense_data/费用报销管理制度.md') → ('../data/company_docs/expense_data/费用报销管理制度', '.md')
            file_extension = os.path.splitext(file_path)[1].lower()
            # print('file_extension--->\n', file_extension)

            # 只处理白名单内的文件类型，跳过 .DS_Store / .gitignore 等无关文件
            if file_extension in supported_extensions:
                try:
                    # 根据扩展名查表，获取对应的加载器类（注意：拿到的是"类"而非"实例"）
                    loader_class = document_loaders[file_extension]
                    # print('loader_class--->\n', loader_class)

                    # 实例化加载器，传入文件路径
                    # 特殊处理：TextLoader 需要显式指定 encoding='utf-8'，
                    #          否则在 Windows 下默认用 GBK 读取中文会乱码
                    if file_extension == ".txt":
                        loader = loader_class(file_path, encoding="utf-8")
                    else:
                        loader = loader_class(file_path)

                    # 调用 load() 解析文件，返回 List[Document]
                    # 一个文件可能产生多个 Document（例如 PPT 每页一个 Document）
                    loaded_docs = loader.load()
                    # print('loaded_docs--->', len(loaded_docs), loaded_docs[:3])

                    # 遍历每个 Document，注入自定义元数据
                    for doc in loaded_docs:
                        # source: 制度类别标识，用于检索时按制度类别过滤/分组
                        # 用途示例：用户问"数学题"→ 只检索 source='math' 的向量
                        doc.metadata['source'] = source

                        # file_path: 原始文件完整路径，用于溯源和定位问题文档
                        doc.metadata['file_path'] = file_path

                        # timestamp: 文档加载时间戳（ISO 8601 格式）
                        # 用途：排查文档是否过期、增量更新时判断新旧版本
                        doc.metadata['timestamp'] = datetime.now().isoformat()
                        # doc.metadata['版本'] = 'v1'  # 预留：未来支持多版本管理

                    # 将本次文件产生的所有 Document 合并到总列表
                    documents.extend(loaded_docs)
                    # print('documents--->\n', documents)
                    logger.info(f"加载[Doc]数量：{len(loaded_docs)} ‘"
                                f"← from {file_path}")
                except Exception:
                    # 单个文件加载失败不影响整体流程，记录异常后继续处理下一个文件
                    logger.exception(f"加载文件 {file_path} 失败")
            else:
                # 文件扩展名不在白名单中，跳过并记录警告
                logger.warning(f"不支持的文件类型: {file_path}")

    return documents


# ============================================================
# 函数：对加载好的文档执行"父子块"分层切分
#
# 【为什么切父块和子块？——核心设计思想】
#   检索要"准"（子块 300 字，语义聚焦，向量匹配精准）
#   生成要"全"（父块 1200 字，上下文完整，LLM 回答连贯）
#   父子块把"找得准"和"答得全"拆成两步各自优化
#
# 实际流程：
#   原始文档 → 切成父块(1200字) → 每个父块再切成子块(300字)
#   子块携带 parent_id 和 parent_content 元数据
#   检索时：用户提问 → 匹配子块 → 通过 parent_id 找到父块 → 送 LLM
# ============================================================
def process_documents(
        directory_path,  # 文档目录路径
        parent_chunk_size=Config.PARENT_CHUNK_SIZE,  # 父块大小（默认 ~1200 字符，提供完整上下文）
        child_chunk_size=Config.CHILD_CHUNK_SIZE,  # 子块大小（默认 ~300 字符，用于精准检索）
        chunk_overlap=Config.CHUNK_OVERLAP  # 相邻块之间的重叠字符数（防止语义断裂）
) -> [Document]:
    """
    处理文档并进行父子块分层切分，返回所有子块文档对象列表。

    :param directory_path:    文档根目录
    :param parent_chunk_size: 父块的目标字符数
    :param child_chunk_size:  子块的目标字符数
    :param chunk_overlap:     切分时相邻块的重叠字符数（保证上下文连续性）
    :return: List[Document]   所有子块（每个子块内含 parent_id 和 parent_content）
    """

    # 第一步：从目录加载所有原始文档（未切分的整篇文档）
    documents = load_documents_from_directory(directory_path)
    # print('documents--->\n', len(documents), documents)

    # ----------------------------------------------------------
    # 第二步：创建切分器实例（共 4 个：中文/Markdown × 父块/子块）
    # 为什么分两种切分器？
    #   - Markdown 文件有标题层级(#+)、代码块(```)等结构，
    #     用 MarkdownTextSplitter 按标题边界切分更合理
    #   - 其他文件（txt/pdf/docx...）用 ChineseRecursiveTextSplitter
    #     按中文标点、段落递归切分
    # ----------------------------------------------------------

    # 中文通用父块切分器：将整篇文档切成 ~1200 字的大块（提供上下文）
    parent_splitter = ChineseRecursiveTextSplitter(
        chunk_size=parent_chunk_size,  # 每个父块目标大小
        chunk_overlap=chunk_overlap,  # 相邻父块重叠，防止句子被截断
    )
    # 中文通用子块切分器：将父块进一步切成 ~300 字的小块（提供精准检索向量）
    child_splitter = ChineseRecursiveTextSplitter(
        chunk_size=child_chunk_size,  # 每个子块目标大小
        chunk_overlap=chunk_overlap,  # 相邻子块重叠
    )
    # Markdown 专用父块切分器：按 # 标题层级切分，保留 Markdown 结构
    markdown_parent_splitter = MarkdownTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # Markdown 专用子块切分器
    markdown_child_splitter = MarkdownTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # 最终返回的子块列表（所有文档的所有子块汇总）
    child_chunks = []

    # ----------------------------------------------------------
    # 第三步：逐文档处理 → 切父块 → 切子块 → 挂载元数据
    # ----------------------------------------------------------
    for i, doc in enumerate(documents):
        # 从元数据中取回文件路径，判断扩展名以选择合适的切分器
        file_extension = os.path.splitext(
            doc.metadata['file_path'])[1].lower()
        # print('file_extension--->\n', file_extension)

        # 判断是否为 Markdown 文件（决定使用哪组切分器）
        is_markdown = (file_extension == '.md')
        # print('is_markdown--->', is_markdown)

        # 根据文件类型选择父块切分器
        if is_markdown:
            parent_splitter_to_use = markdown_parent_splitter  # 按标题层级切
        else:
            parent_splitter_to_use = parent_splitter  # 按中文段落递归切

        # 根据文件类型选择子块切分器
        if is_markdown:
            child_splitter_to_use = markdown_child_splitter
        else:
            child_splitter_to_use = child_splitter

        logger.info(f"处理文档: {doc.metadata['file_path']}, "
                    f"使用切分器: "
                    f"{'Markdown' if is_markdown else 'ChineseRecursive'}")

        # --- 切父块 ---
        # 将整篇文档切分为多个 ~1200 字的父块
        # split_documents 接收 [Document] 列表，返回 [Document, ...]
        parent_docs = parent_splitter_to_use.split_documents([doc])
        # print('parent_docs--->\n', len(parent_docs))

        for j, parent_doc in enumerate(parent_docs):
            # 生成父块唯一 ID，格式: "doc_{文档序号}_parent_{父块序号}"
            # 例如: "doc_0_parent_2" → 第1个文档的第3个父块
            parent_id = f'doc_{i}_parent_{j}'
            # print('parent_id--->\n', parent_id)

            # 将父块 ID 写入父块自身的元数据（方便调试/索引）
            parent_doc.metadata['parent_id'] = parent_id
            # print('parent_doc.metadata1--->\n', parent_doc.metadata)

            # 【关键】将父块的完整文本内容存入元数据
            # 为什么？子块检索命中后，需要把父块的完整上下文送给 LLM
            # 这样 LLM 能看到前因后果，而不是只看 300 字的碎片
            parent_doc.metadata["parent_content"] = parent_doc.page_content
            # print('parent_doc.metadata2--->\n', parent_doc.metadata)
            # print('parent_doc--->\n', parent_doc)

            # --- 切子块 ---
            # 将当前父块（~1200字）进一步切分为多个 ~300字的子块
            # 每个子块的向量将被存入 Milvus，用于精准检索匹配
            sub_chunks = child_splitter_to_use.split_documents(
                [parent_doc])
            # print('sub_chunks--->\n', len(sub_chunks))
            # print('sub_chunks--->\n', sub_chunks[:2])

            for k, sub_chunk in enumerate(sub_chunks):
                # 【关键元数据1】parent_id：标识该子块属于哪个父块
                # 检索命中子块后，通过此 ID 去重并找到对应的父块
                sub_chunk.metadata['parent_id'] = parent_id
                # print('sub_chunk.metadata1--->\n', sub_chunk.metadata)

                # 【关键元数据2】parent_content：父块的完整文本
                # 检索时：子块向量匹配问题 → 提取 parent_content → 送给 LLM 生成回答
                # 这就是"检索要准（子块）+ 生成要全（父块）"的实现方式
                sub_chunk.metadata["parent_content"] = parent_doc.page_content
                # print('sub_chunk.metadata2--->\n', sub_chunk.metadata)

                # 【关键元数据3】唯一子块 ID，格式: "{parent_id}_child_{序号}"
                # 例如: "doc_0_parent_2_child_1"
                # 用途：写入 Milvus 作为向量主键，支持精确去重和更新
                sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"
                # print('sub_chunk.metadata3--->\n', sub_chunk.metadata)

                # 将该子块加入最终返回列表
                child_chunks.append(sub_chunk)
        # print('child_chunks--->\n', len(child_chunks), child_chunks[:3])

    logger.info(f'子块的数据量：{len(child_chunks)}')

    # 返回所有子块（后续流程：向量化 → 存入 Milvus → 检索时通过 parent_content 取父块）
    return child_chunks


# ============================================================
# 本地测试入口：直接运行本文件即可验证文档加载和切分流程
# ============================================================
if __name__ == '__main__':
    # 测试单独加载功能（不切分）
    # data_dir = '../data/company_docs'
    # print(load_documents_from_directory(data_dir))

    # 完整流程测试：加载 → 父子块切分
    chunks = process_documents(
        directory_path=Config.DATA_DIR,  # 文档根目录（来自配置文件）
        parent_chunk_size=Config.PARENT_CHUNK_SIZE,  # 父块大小（来自配置文件）
        child_chunk_size=Config.CHILD_CHUNK_SIZE,  # 子块大小（来自配置文件）
        chunk_overlap=Config.CHUNK_OVERLAP,  # 重叠大小（来自配置文件）
    )

    # 打印结果验证：子块总数 + 第一个子块的结构
    # print(chunks)
    print(len(chunks))  # 子块数量
    print(type(chunks[0]), chunks[0])  # 第一个子块的类型和内容（含 metadata）