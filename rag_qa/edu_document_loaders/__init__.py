# 添加当前目录到系统路径
import sys, os
# 获取当前文件(__init__.py)所在目录的绝对路径
# 例如: D:\software\res\EduRAGCode\CompanyPolicyRAG\rag_qa\edu_document_loaders
current_path = os.path.dirname(os.path.abspath(__file__))

# 将当前目录路径插入到 sys.path 列表的最前面（索引为0）
# 目的：确保后续 import 语句（如 from edu_docloader import ...）能够
#       优先从当前目录查找模块，避免因项目根目录不在搜索路径中而导致
#       ModuleNotFoundError 错误
sys.path.insert(0, current_path)

from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader

from edu_docloader import OCRDOCLoader
from edu_pptloader import OCRPPTLoader
from edu_imgloader import OCRIMGLoader
from edu_pdfloader import OCRPDFLoader

__all__ = [
    "TextLoader",
    "UnstructuredMarkdownLoader",
    "OCRDOCLoader",
    "OCRPPTLoader",
    "OCRIMGLoader",
    "OCRPDFLoader",
]

