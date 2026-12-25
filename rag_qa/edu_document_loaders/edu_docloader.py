from typing import Iterator  # 类型提示
from tqdm import tqdm  # 进度条
from docx.table import _Cell, Table  # 用于处理表格
from docx.oxml.table import CT_Tbl  # 用于处理表格XML结构
from docx.oxml.text.paragraph import CT_P  # 用于处理段落XML结构
from docx.text.paragraph import Paragraph  # 用于处理段落内容
from docx import Document as Docu1  # 函数 用于处理Word文档
from docx.document import Document as Docu2  # 类 声明对象类型
from docx import ImagePart  # 用于处理Word文档和图片
from PIL import Image  # 用于处理图片
from io import BytesIO  # 用于将字节流转换为图片
import numpy as np  # 用于处理数组
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from _edu_ocr import get_ocr  # 用于获取OCR识别引擎


class OCRDOCLoader(BaseLoader):
    """从Word文档（.docx）中提取文本内容的文档加载器。

    功能特性：
        - 支持段落文本提取（含内嵌图片的OCR识别）
        - 支持表格内容提取（逐行逐单元格遍历）
        - 支持嵌套结构（表格单元格内的段落和图片）
        - 使用PaddleOCR进行图片文字识别
        - 采用懒加载模式，避免一次性加载大文档占用过多内存

    继承关系：
        继承自 langchain_core.document_loaders.BaseLoader，
        可无缝接入LangChain的文档处理流水线。
    """

    def __init__(self, filepath: str) -> None:
        """使用Word文档的文件路径初始化加载器。

        Args:
            filepath: 要加载的Word文档（.docx）的绝对或相对路径。
                      注意：仅支持 .docx 格式（基于python-docx库），不支持旧版 .doc 格式。
        """
        # 保存文件路径，供后续 doc2text 和 lazy_load 方法使用
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """懒加载方法：将Word文档解析为单个Document对象并逐步产出。

        该方法是一个生成器（Generator），而非直接返回列表。
        在LangChain流水线中，lazy_load允许按需消费文档，
        适合处理大文件或流式处理场景。

        Returns:
            Iterator[Document]: 产出一个包含文档全部文本内容的Document生成器。
                               其中 metadata["source"] 记录了原始文件路径，
                               便于后续溯源和调试。
        """

        # 调用核心解析方法，将docx文件转换为纯文本字符串
        line = self.doc2text(self.filepath)
        # 将纯文本封装为LangChain标准的Document对象
        # page_content: 文档的正文文本内容
        # metadata: 附加元信息，source字段标识文本来源文件
        yield Document(page_content=line, metadata={"source": self.filepath})

    def doc2text(self, filepath: str) -> str:
        """将Word文档（.docx）转换为纯文本字符串的核心解析方法。

        处理流程：
            1. 初始化OCR引擎（PaddleOCR）
            2. 使用python-docx读取文档
            3. 按文档原始顺序遍历所有块级元素（段落 + 表格）
            4. 对每个段落：提取文本 + 检测内嵌图片并OCR识别
            5. 对每个表格：逐行逐单元格提取段落文本
            6. 将所有提取内容拼接为完整文本字符串返回

        Args:
            filepath: Word文档的路径（.docx格式）。

        Returns:
            str: 提取并拼接后的纯文本内容，各块之间以换行符分隔。

        Raises:
            Exception: 若文件不存在、格式错误或OCR识别异常时抛出。
        """

        # ========== 第一步：初始化OCR识别引擎 ==========
        # 通过工厂函数获取PaddleOCR实例，用于识别图片中的文字
        # get_ocr() 通常是一个缓存的单例工厂，避免重复加载模型
        ocr = get_ocr()
        # print("OCRDOCLoader: 初始化OCR引擎...\n", ocr)

        # ========== 第二步：读取Word文档 ==========
        # 使用python-docx的Document函数加载.docx文件到内存
        # Docu1 即 from docx import Document 的别名，用于创建文档对象
        doc = Docu1(filepath)
        # print("OCRDOCLoader: 加载Word文档...\n", doc)

        # ========== 第三步：初始化结果字符串 ==========
        # resp 用于累积存储从文档中提取的所有文本内容
        resp = ""

        # ========== 第四步：定义内部迭代器函数 ==========
        # iter_block_items 的作用：
        #   按文档在XML中的原始排列顺序，依次产出段落（Paragraph）和表格（Table）对象。
        #   这对于保持文档内容的逻辑顺序至关重要，因为 doc.paragraphs 和 doc.tables
        #   是分开存储的，无法保证交叉排列的正确顺序。
        def iter_block_items(parent):
            """按文档XML顺序迭代所有块级元素（段落或表格）。

            Args:
                parent: 父级元素，可以是 Document 对象或 _Cell 对象。

            Yields:
                Paragraph 或 Table 对象，按文档中出现顺序排列。
            """
            # 判断parent对象类型，获取对应的XML容器元素
            if isinstance(parent, Docu2):
                # Docu2 即 Document 类（from docx.document import Document）
                # 获取文档主体的XML元素（<w:body>节点）
                parent_elm = parent.element.body
                # print("OCRDOCLoader: 获取文档主体XML元素...\n", parent_elm)
            elif isinstance(parent, _Cell):
                # _Cell 是表格单元格的内部实现类
                # 获取单元格对应的XML元素（<w:tc>节点）
                parent_elm = parent._tc
                # print("OCRDOCLoader: 获取表格单元格XML元素...\n", parent_elm)
            else:
                # 不支持的父级类型，抛出明确错误提示
                raise ValueError("OCRDOCLoader parse fail")

            # 遍历XML容器的所有直接子元素
            # iterchildren() 保持文档XML中的原始排列顺序
            for child in parent_elm.iterchildren():
                # print("OCRDOCLoader: 遍历XML子元素...\n", child)
                if isinstance(child, CT_P):
                    # CT_P: 段落XML标签（<w:p>），将其包装为Paragraph Python对象
                    yield Paragraph(child, parent)
                elif isinstance(child, CT_Tbl):
                    # CT_Tbl: 表格XML标签（<w:tbl>），将其包装为Table Python对象
                    yield Table(child, parent)
                # 其他XML子元素（如批注、修订标记等）直接跳过，不产出

        # ========== 第五步：创建进度条 ==========
        # 使用tqdm显示处理进度，提升用户体验
        # total 设置为段落数 + 表格数（注意：这是一个近似值，
        #   实际块数可能更多，因为表格单元格内也有段落）
        b_unit = tqdm(total=len(doc.paragraphs) + len(doc.tables),
                      desc="OCRDOCLoader block index: 0")

        # ========== 第六步：主循环 - 遍历文档所有块级元素 ==========
        # enumerate 提供当前处理的索引 i，用于更新进度条显示
        for i, block in enumerate(iter_block_items(doc)):
            # 动态更新进度条描述文本，显示当前处理的是第几个块
            b_unit.set_description("OCRDOCLoader block index: {}".format(i))
            # 强制刷新进度条显示（set_description 默认不自动刷新）
            b_unit.refresh()

            # ---------- 处理段落类型 ----------
            # print("OCRDOCLoader: 处理块级元素...\n", block)
            if isinstance(block, Paragraph):
                # 提取段落的纯文本内容（去除首尾空白字符）并追加换行符
                # block.text 返回段落中所有run（文本片段）的拼接结果
                resp += block.text.strip() + "\n"
                # print("OCRDOCLoader: 提取段落文本...\n", resp)

                # 检测当前段落中是否包含内嵌图片
                # XPath表达式 './/pic:pic' 查找所有<pic:pic>元素（图片占位符）
                # pic命名空间处理Word文档中嵌入的矢量图片/位图
                images = block._element.xpath('.//pic:pic')
                # print("OCRDOCLoader: 检测段落图片...\n", images)

                # 遍历段落中找到的每张图片
                for image in images:
                    # XPath表达式 './/a:blip/@r:embed' 获取图片的关系ID
                    # a:blip 是DrawingML中图片的关系引用节点
                    # @r:embed 是该节点的关系ID属性值（如 rId1, rId2 等）
                    for img_id in image.xpath('.//a:blip/@r:embed'):
                        # 通过关系ID从文档的关系表（_rels）中获取对应的图片部件
                        # doc.part.related_parts 是一个字典，键为关系ID，值为部件对象
                        part = doc.part.related_parts[img_id]
                        # print("OCRDOCLoader: 获取图片部件...\n", part)

                        # 确认获取到的部件确实是图片类型（ImagePart）
                        # ImagePart 封装了图片的二进制数据（_blob属性）和格式信息
                        if isinstance(part, ImagePart):
                            # BytesIO将内存中的二进制数据包装为类文件对象
                            # part._blob 存储的是图片的原始字节数据（PNG/JPEG等）
                            # 通过BytesIO桥接，让PIL Image.open能直接读取
                            image = Image.open(BytesIO(part._blob))
                            # print("OCRDOCLoader: 获取图片对象...\n", image)

                            # 将PIL Image转换为numpy数组，供OCR引擎使用
                            # ocr返回元组: (result_list, elapse_time)
                            #   result_list: 每行是一个元组 (bbox, (text, confidence))
                            #   elapse_time: OCR耗时（本代码未使用，用_忽略）
                            result, _ = ocr(np.array(image))
                            # print("OCRDOCLoader: 识别图片文字...\n", result)

                            # 如果OCR成功识别到文字（result非空列表）
                            if result:
                                # 从每行结果中提取纯文本：line[1]即(text, confidence)中的text部分
                                ocr_result = [line[1] for line in result]
                                # print("OCRDOCLoader: 提取图片文字...\n", ocr_result)
                                # 将多行识别结果以换行符拼接，并追加到总文本中
                                resp += "\n".join(ocr_result)
                                # print("OCRDOCLoader: 追加图片文字...\n", resp)

            # ---------- 处理表格类型 ----------
            elif isinstance(block, Table):
                # 按表格的行列结构逐层遍历提取文本
                # block.rows: 表格的所有行对象
                # row.cells: 当前行的所有单元格对象
                # cell.paragraphs: 单元格内的所有段落（单元格本质上是段落容器）
                # print("OCRDOCLoader: 处理表格元素...\n", block.rows)
                for row in block.rows:
                    # print("OCRDOCLoader: 处理表格行...\n", row.cells)
                    for cell in row.cells:
                        # print("OCRDOCLoader: 处理表格单元格...\n", cell.paragraphs)
                        for paragraph in cell.paragraphs:
                            # 提取单元格内每个段落的文本
                            # strip()去除首尾空白，+ "\n" 保证块间分隔
                            resp += paragraph.text.strip() + "\n"
                            # print("OCRDOCLoader: 提取单元格文本...\n", resp)

            # 进度条计数 +1（每处理完一个块级元素，进度前进一格）
            b_unit.update(1)

        # ========== 第七步：关闭进度条并返回结果 ==========
        # 注意：tqdm在循环结束后会自动关闭（或可使用b_unit.close()手动关闭）
        # 返回从整个Word文档中提取的完整纯文本内容
        return resp


if __name__ == '__main__':
    docx_loader = OCRDOCLoader(filepath='samples/ocr_02.docx')
    doc = docx_loader.load()
    print(doc)
