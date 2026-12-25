# 标准库与类型提示：Iterator 用于声明 lazy_load 方法的返回类型为迭代器
from typing import Iterator

# LangChain 核心组件：Document 用于封装提取后的文本及元数据，BaseLoader 是所有文档加载器的抽象基类
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader

# python-pptx 库：用于打开、解析 .pptx 文件，遍历幻灯片中的各种形状（文本框、表格、图片等）
from pptx import Presentation

# Pillow（PIL）图像处理库：用于将图片的二进制字节数据转换为可处理的图像对象
from PIL import Image

# NumPy 数值计算库：用于将 PIL 图像转换为 ndarray 格式，以满足 OCR 引擎的输入要求
import numpy as np

# 内存字节流：用于将 PPT 中嵌入图片的 blob（bytes）包装为类文件对象，供 PIL 打开
from io import BytesIO

# 进度条工具：在处理多张幻灯片时显示可视化的处理进度
from tqdm import tqdm

# 项目内部 OCR 模块：提供 get_ocr() 函数，用于获取 OCR 引擎实例以识别图片中的文字
from _edu_ocr import get_ocr


class OCRPPTLoader(BaseLoader):
    """基于 OCR 的 PPT 文档加载器，能够提取 PPT 中的文本、表格和图片中的文字内容。

    该类继承自 LangChain 的 BaseLoader，用于加载 PowerPoint 文件，
    并将其中的文本、表格、图片（通过 OCR 识别）等内容提取为 Document 对象，
    供后续的 RAG（检索增强生成）流程使用。
    """

    def __init__(self, filepath: str) -> None:
        """初始化加载器，指定要加载的 PPT 文件路径。

        Args:
            filepath: 待加载的 PowerPoint 文件的路径（支持 .pptx 格式）。
        """
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """延迟加载方法，使用生成器逐条产出 Document 对象，避免一次性加载全部内容到内存。

        在实现延迟加载方法时，应使用生成器（yield）逐条产出文档，
        这样可以在处理大文件时有效节省内存占用。

        Returns:
            迭代器，每次产出一个包含 PPT 提取文本的 Document 对象。
        """

        # 调用 ppt2text 方法，将 PPT 中所有文本内容（含 OCR 识别的图片文字）提取为字符串
        line = self.ppt2text(self.filepath)
        # 使用 yield 产出一个 Document 对象，包含提取的文本和文件来源元数据
        yield Document(page_content=line, metadata={"source": self.filepath})

    def ppt2text(self, filepath):
        """将 PPT 文件中的所有文本内容提取并拼接为一个字符串。

        支持提取的内容类型包括：
        - 文本框中的文字
        - 表格中的文字（逐行逐单元格逐段落遍历）
        - 嵌入图片中的文字（通过 OCR 识别）
        - 组合形状中的子形状（递归处理）

        Args:
            filepath: PPT 文件的路径。

        Returns:
            str: 提取到的所有文本内容，各部分以换行符分隔。
        """
        # 打开指定路径的 PowerPoint 文件，获取 Presentation 对象
        prs = Presentation(filepath)
        # print(f'prs-->{prs}')
        # 获取 OCR 引擎的实例，用于识别图片中的文字
        ocr = get_ocr()
        # 初始化一个空字符串，用于累积存储所有提取到的文本内容
        resp = ""

        def extract_text(shape):
            """递归提取单个形状（Shape）中的文本内容。

            根据形状的类型分别处理：文本框、表格、图片（OCR识别）、组合形状（递归）。
            提取到的文本会追加到外部变量 resp 中。

            Args:
                shape: PowerPoint 中的形状对象（可能是文本框、表格、图片、组合等）。
            """
            # nonlocal 关键字声明 resp 不是全局变量也不是本函数的局部变量，
            # 而是其外部嵌套函数（ppt2text）中定义的变量，
            # 允许内部函数修改外部函数中的 resp 变量
            nonlocal resp

            # --- 处理文本框 ---
            # 检查该形状是否包含文本框（如标题、正文、文本占位符等）
            if shape.has_text_frame:
                # 获取文本框中的文字，去除首尾空白后追加到 resp，并以换行分隔
                resp += shape.text.strip() + "\n"

            # --- 处理表格 ---
            # 检查该形状是否为表格对象
            if shape.has_table:
                # 遍历表格中的每一行
                for row in shape.table.rows:
                    # 遍历当前行中的每一个单元格
                    for cell in row.cells:
                        # 遍历当前单元格文本框中的每一个段落
                        for paragraph in cell.text_frame.paragraphs:
                            # 将段落中的文本去除首尾空白后追加到 resp，并以换行分隔
                            resp += paragraph.text.strip() + "\n"

            # --- 处理图片（通过 OCR 识别图片中的文字） ---
            # shape_type == 13 表示该形状为嵌入的图片
            if shape.shape_type == 13:
                # 从形状的 image.blob 中读取图片的二进制数据，
                # 通过 BytesIO 包装后由 PIL 库打开为图像对象
                image = Image.open(BytesIO(shape.image.blob))
                # 将 PIL 图像转换为 numpy 数组（OCR 引擎需要的输入格式），
                # 调用 OCR 引擎进行文字识别，返回识别结果和一个无关的附加信息
                result, _ = ocr(np.array(image))
                # 如果 OCR 引擎成功识别到了文字
                if result:
                    # OCR 结果是一个列表，每个元素为 (文本, 识别框坐标) 的元组，
                    # 这里只提取每个元素索引为 1 的位置对应的文本内容（注意：OCR返回格式可能是 [坐标, 文本, 置信度]）
                    ocr_result = [line[1] for line in result]
                    # 将 OCR 识别出的多行文字用换行符拼接后追加到 resp
                    resp += "\n".join(ocr_result)

            # --- 处理组合形状（递归展开） ---
            # shape_type == 6 表示该形状为组合对象（如将多个形状打包成的组合）
            elif shape.shape_type == 6:
                # 遍历组合形状中的所有子形状，对每个子形状递归调用 extract_text
                # 以提取其内部的文本、表格、图片等内容
                for child_shape in shape.shapes:
                    extract_text(child_shape)

        # 创建 tqdm 进度条，total 设置为幻灯片总数，初始描述显示从第 1 页开始
        b_unit = tqdm(total=len(prs.slides), desc="OCRPPTLoader slide index: 1")

        # 遍历演示文稿中的每一张幻灯片
        # enumerate 的 start=1 使幻灯片编号从 1 开始（而非默认的 0）
        for slide_number, slide in enumerate(prs.slides, start=1):
            # 动态更新进度条的描述文字，显示当前正在处理的幻灯片页码
            b_unit.set_description("OCRPPTLoader slide index: {}".format(slide_number))
            b_unit.refresh()  # 刷新进度条以立即显示更新后的描述

            # 获取当前幻灯片中的所有形状，并按从上到下、从左到右的顺序排序
            # 排序依据：先按 top（垂直位置）再按 left（水平位置），保证文本阅读顺序自然
            sorted_shapes = sorted(slide.shapes, key=lambda x: (x.top, x.left))

            # 依次处理排序后的每个形状，调用 extract_text 提取其中的文本内容
            for shape in sorted_shapes:
                extract_text(shape)  # 提取当前形状的文本、表格、图片OCR等内容

            b_unit.update(1)  # 进度条 +1，表示当前幻灯片已处理完毕

        # 返回所有幻灯片中提取到的完整文本内容
        return resp


if __name__ == '__main__':
    img_loader = OCRPPTLoader(filepath='samples/ocr_01.pptx')
    doc = img_loader.load()
    print(doc)