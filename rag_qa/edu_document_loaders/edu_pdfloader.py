"""
脚本作用:
    主要用来处理 PDF文件，帮我们把 PDF 里的文字内容提取出来，尤其是那些包含图片或扫描内容的 PDF(比如盖章扫描页、带图片条款的制度 PDF)
这个 OCRPDFLoader 的核心功能：
    先提取 PDF 里本来就有的文字（比如直接用电脑编辑的 PDF 文本）
    遇到 PDF 里的图片时，会先判断图片大小（过滤掉太小的图片，提高处理速度）
    对符合条件的图片，用 OCR 技术识别里面的文字
    还能处理旋转的页面，确保图片文字识别准确
    最后把所有提取到的文字（包括直接文本和 OCR 识别的文字）整合成一个文档
特别适合处理制度场景中常见的复杂 PDF（比如扫描件、盖章页、图片条款），让这些 “藏” 在图片里的内容也能被系统识别和利用。
"""

import cv2  # OpenCV，用于图像处理和计算机视觉任务
import fitz  # pyMuPDF里面的fitz包，不要与pip install fitz混淆
import numpy as np
# Pillow 图像库，用于将 numpy 数组与 PIL Image 对象互转，辅助 OpenCV 进行色彩空间转换（RGB↔BGR）
from PIL import Image
from tqdm import tqdm
from typing import Iterator
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from _edu_ocr import get_ocr

# PDF OCR 控制：只对宽高超过页面一定比例（图片宽/页面宽，图片高/页面高）的图片进行 OCR。
# 这样可以避免 PDF 中一些小图片的干扰，提高非扫描版 PDF 处理速度
PDF_OCR_THRESHOLD = (0.6, 0.6)


class OCRPDFLoader(BaseLoader):
    """OCR PDF 文档加载器：用于提取 PDF 文件中的文本内容，支持对图片进行 OCR 识别。

    核心工作流程：
        1. 提取 PDF 中已有的纯文本内容（如电脑编辑生成的 PDF 文本）
        2. 遍历页面中的图片，根据尺寸阈值过滤小图片
        3. 对符合条件的图片调用 OCR 引擎识别其中的文字
        4. 处理旋转页面，确保 OCR 识别结果准确
        5. 将所有提取的文本（直接文本 + OCR 识别文本）整合返回
    """

    def __init__(self, file_path: str) -> None:
        """使用文件路径初始化 OCR PDF 加载器。

        Args:
            file_path: 需要加载和处理的 PDF 文件的绝对路径或相对路径。
        """
        self.file_path = file_path

    def lazy_load(self) -> Iterator[Document]:
        # <-- 该方法不接受任何额外参数
        """惰性加载方法：使用生成器逐页/逐文档地 yield 出 Document 对象，避免一次性将所有内容加载到内存中。

        实现惰性加载时，应使用 yield 语句逐个返回文档对象，
        而非一次性构建并返回完整列表。
        """

        # 调用 pdf2text 方法提取整个 PDF 的文本内容（含 OCR 结果）
        line = self.pdf2text()
        # 将提取到的文本封装为 LangChain Document 对象，并附带来源元数据
        yield Document(page_content=line, metadata={"source": self.file_path})

    def pdf2text(self):
        """将 PDF 文件中的文本内容（含图片 OCR 识别结果）完整提取并拼接为字符串。

        处理流程：
            1. 初始化 OCR 引擎
            2. 逐页遍历 PDF，先提取页面中的纯文本
            3. 再遍历页面中的图片，对尺寸超过阈值的图片执行 OCR 识别
            4. 将所有文本拼接后返回

        Returns:
            str: PDF 所有页面提取到的文本内容（包含直接文本和 OCR 识别文本）
        """
        # 初始化 OCR 引擎实例（用于后续图片文字识别）
        ocr = get_ocr()

        # 打开 PDF 文件，fitz（PyMuPDF）支持多格式文档，此处专用于 PDF
        doc = fitz.open(self.file_path)
        # 获取总页数（用于进度条显示和循环控制）
        # print(f'len(doc)-->{len(doc)}')

        # resp 用于累积所有页面提取到的文本内容
        resp = ""

        # 创建 tqdm 进度条，实时显示当前正在处理的页码，提升用户感知体验
        b_unit = tqdm(total=doc.page_count, desc="OCRPDFLoader context page index: 0")

        # 逐页遍历 PDF 文档
        for i, page in enumerate(doc):
            # 更新进度条描述信息，显示当前处理的页面索引
            b_unit.set_description("OCRPDFLoader context page index: {}".format(i))
            b_unit.refresh()

            # ===== 第一步：提取页面中的纯文本 =====
            # get_text("text") 默认以纯文本模式提取，适用于原生文本 PDF
            # 如果页面中没有可提取文本（如扫描件），则返回空字符串
            text = page.get_text("text")
            resp += text + "\n"

            # ===== 第二步：提取并处理页面中的图片 =====
            # get_image_info(xrefs=True) 获取页面上所有图像对象的元信息列表
            # 每个元素是一个字典，包含 xref（图像引用号）、bbox（边界框坐标）等
            # 该方法适用于所有文档类型，不仅限于 PDF
            img_list = page.get_image_info(xrefs=True)
            # print(f'img_list-->{img_list}')

            # 遍历页面中的所有图片对象
            for img in img_list:
                # xref 是图像对象在 PDF 文件中的唯一引用编号
                # 程序可通过此编号快速定位和提取图像原始数据
                # print(f'img-->{img}')
                if xref := img.get("xref"):
                    # bbox 表示图像在页面上的显示区域：[x0, y0, x1, y1]（左上角和右下角坐标）
                    bbox = img["bbox"]

                    # 检查图片尺寸是否超过设定的阈值比例（宽/高与页面宽/高的比值）
                    # 过滤掉过小的图片（如装饰性图标、分隔线等），提高 OCR 处理效率
                    # print((bbox[2] - bbox[0]) / (page.rect.width))
                    # print((bbox[3] - bbox[1]) / (page.rect.height))
                    if ((bbox[2] - bbox[0]) / (page.rect.width) < PDF_OCR_THRESHOLD[0]
                            or (bbox[3] - bbox[1]) / (page.rect.height) < PDF_OCR_THRESHOLD[1]):
                        # 图片尺寸未达标，跳过该图片，继续处理下一张
                        continue

                    # 通过 xref 编号从 PDF 文档中提取图像为 Pixmap 像素对象
                    pix = fitz.Pixmap(doc, xref)
                    # print(f'page.rotation-->{page.rotation}')
                    if int(page.rotation) != 0:  # 如果Page有旋转角度，则旋转图片
                        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, -1)
                        # numpy 数组转为 PIL Image 对象
                        tmp_img = Image.fromarray(img_array)
                        # PIL RGB 色彩空间转为 OpenCV BGR 色彩空间（OCR 模型通常需要 BGR 输入）
                        ori_img = cv2.cvtColor(np.array(tmp_img), cv2.COLOR_RGB2BGR)
                        # 执行图片旋转：旋转角度为 360 - page.rotation（逆向补偿页面旋转）
                        rot_img = self.rotate_img(img=ori_img, angle=360 - page.rotation)
                        # 旋转后再次转换颜色空间，确保格式一致
                        img_array = cv2.cvtColor(rot_img, cv2.COLOR_RGB2BGR)
                    else:
                        # 页面无旋转，直接将 Pixmap 转为 numpy 数组
                        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, -1)
                    # print(f'img_array.shape-->{img_array.shape}')

                    # 调用 OCR 引擎识别图片中的文字
                    # result：包含检测到的所有文本框信息（位置坐标、识别文本、置信度）
                    # _：包含推理时间等性能数据，可用于后续优化模型运行速度
                    result, _ = ocr(img_array)

                    # 如果 OCR 识别到了文本内容
                    if result:
                        # 从每个文本框结果中提取识别到的文本字符串（line[1] 为文本内容）
                        ocr_result = [line[1] for line in result]
                        # 将多行 OCR 识别结果拼接后追加到总文本中
                        resp += "\n".join(ocr_result)

            # 处理完当前页面，进度条 +1
            b_unit.update(1)

        # 返回整个 PDF 提取到的完整文本内容
        return resp

    def rotate_img(self, img, angle):
        """将图片绕中心点旋转指定角度。

        Args:
            img: 待旋转的图片（numpy 数组格式，BGR 色彩空间）。
            angle: 旋转角度（单位：度），正值表示逆时针旋转，负值表示顺时针旋转。

        Returns:
            np.ndarray: 旋转后的图片（numpy 数组格式），已自动调整画布大小以容纳完整图像。
        """

        # 获取图片的高度 h 和宽度 w（取前两个维度）
        h, w = img.shape[:2]

        # 计算旋转中心点：图片的几何中心
        rotate_center = (w / 2, h / 2)

        # 获取 2×3 仿射旋转矩阵
        # 参数1：旋转中心点坐标 (cx, cy)
        # 参数2：旋转角度（度），正值-逆时针旋转；负值-顺时针旋转
        # 参数3：各向同性的缩放比例因子，1.0 表示保持原尺寸不变
        #         2.0 表示放大为原来的 2 倍，0.5 表示缩小为原来的 0.5 倍
        M = cv2.getRotationMatrix2D(rotate_center, angle, 1.0)

        # 计算旋转后图像的新的宽度和高度（避免旋转后图像被裁切）
        # 利用旋转矩阵的三角函数值推算新边界
        new_w = int(h * np.abs(M[0, 1]) + w * np.abs(M[0, 0]))
        new_h = int(h * np.abs(M[0, 0]) + w * np.abs(M[0, 1]))

        # 调整旋转矩阵的平移分量，使旋转后的图像居中于新画布
        # 将图像中心偏移到新画布的中心位置
        M[0, 2] += (new_w - w) / 2
        M[1, 2] += (new_h - h) / 2

        # 应用仿射变换完成实际旋转，输出图像尺寸为 (new_w, new_h)
        rotated_img = cv2.warpAffine(img, M, (new_w, new_h))

        return rotated_img


if __name__ == '__main__':
    pdf_loader = OCRPDFLoader(file_path="samples/ocr_03.pdf")
    doc = pdf_loader.load()
    print(type(doc))
    print(doc)