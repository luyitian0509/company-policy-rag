from typing import Iterator  # 类型提示
from langchain_core.documents import Document  # 文档对象
from langchain_core.document_loaders import BaseLoader  # 基础加载器
from _edu_ocr import get_ocr  # OCR 引擎


class OCRIMGLoader(BaseLoader):
    """基于OCR的图片文档加载器。

    该加载器继承自 LangChain 的 BaseLoader，用于读取图片文件，
    并通过 OCR（光学字符识别）技术将图片中的文字提取为文本内容，
    最终返回 LangChain 的 Document 对象，供下游 RAG 流程使用。
    """

    def __init__(self, img_path: str) -> None:
        """初始化图片OCR加载器。

        Args:
            img_path: 待加载图片的文件路径，例如 "samples/ocr_04.png"。
        """
        # 保存图片路径，供后续 OCR 识别时调用
        self.img_path = img_path

    def lazy_load(self) -> Iterator[Document]:
        """惰性加载方法：对图片执行 OCR 识别，逐条返回文档对象。

        采用生成器（generator）的方式，每次 yield 一个 Document 对象，
        避免一次性将所有文档加载到内存中，适合处理大量图片的场景。

        Returns:
            一个生成器，依次产出 Document 对象，其中：
                - page_content: OCR 识别出的图片文字内容
                - metadata: 包含图片来源路径等元信息
        """

        # 调用图片转文字方法，获取 OCR 识别结果
        line = self.img2text()
        # 将识别结果封装为 LangChain Document 对象并 yield 出去
        yield Document(page_content=line, metadata={"source": self.img_path})

    def img2text(self) -> str:
        """调用 OCR 引擎，将指定图片中的文字提取为字符串。

        处理流程：
            1. 获取全局 OCR 引擎实例（单例）
            2. 对目标图片执行识别，得到逐行的识别结果
            3. 提取每行识别结果中的文本部分（索引 [1]）
            4. 使用换行符将所有行的文本拼接为一个完整字符串

        Returns:
            str: 图片中所有识别文字的拼接结果；若识别失败则返回空字符串。
        """
        # 初始化返回结果为空字符串，识别失败时保持为空
        resp = ""
        # 获取 OCR 引擎实例（通过 get_ocr 工厂函数创建或复用）
        ocr = get_ocr()
        # 执行 OCR 识别，result 为识别结果列表，第二个返回值通常为耗时等附加信息
        result, _ = ocr(self.img_path)
        print('result--->\n', result)
        # 判断识别结果是否非空，避免空列表导致的异常
        if result:
            # 从每行识别结果中提取文本内容（每个元素为 (置信度, 文本) 形式的元组）
            ocr_result = [line[1] for line in result]
            # print('ocr_result--->\n', ocr_result)
            # 将所有行的文本用换行符拼接，还原图片中的阅读顺序
            resp += "\n".join(ocr_result)
            print('resp--->\n', resp)
        return resp


if __name__ == '__main__':
    img_loader = OCRIMGLoader(img_path='samples/ocr_04.png')
    doc = img_loader.load()
    print(doc)
