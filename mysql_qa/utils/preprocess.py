"""
【模块功能】文本预处理工具 —— 基于 jieba 分词库实现中文/中英混合文本的分词处理。
【所属项目】mysql_qa（问答检索增强生成 企业制度智能问答项目）
【核心函数】preprocess_text()  —— 将原始文本转为分词后的词列表 / 词生成器
【依赖库】  jieba（中文分词）、base.logger（项目统一日志）
"""
import jieba
from typing import Generator  # 用于类型标注：生成器返回类型（惰性迭代，节省内存）
from base import logger  # 项目统一日志实例（来自同级或父级 base 模块）


def preprocess_text(
        text: str,  # 【输入】待分词的原始文本字符串（可含中英文、数字、标点等）
        cut_all: bool = False,  # 【分词模式】True=全模式（穷举所有切分），False=精确模式（默认，最常用）
        is_generator: bool = True  # 【返回形式】True → 返回惰性生成器（适合大文本流式处理）
        # False → 返回完整的 list[str]（方便直接遍历/索引）
) -> Generator | list[str]:
    """对输入文本进行 jieba 分词，返回词生成器或词列表。

    处理流程：
        ① 将文本统一转为小写（text.lower()），使英文 "Hello" → "hello"，
           避免大小写差异导致分词结果不一致。
        ② 根据 is_generator 参数选择返回形式：
           - is_generator=True  → jieba.cut()   生成器（惰性，按需产出词条）
           - is_generator=False → jieba.lcut()  列表（立即计算，全部返回）
        ③ 若分词过程抛出异常（如 None 输入触发 AttributeError），
           记录日志并安全返回空列表 []，调用方无需额外 try-except。

    分词模式说明（cut_all 参数仅在生成器分支生效）：
        ┌──────────┬──────────────────────────────────────────────┐
        │ cut_all  │ 示例："计算机" 的切分结果                      │
        ├──────────┼──────────────────────────────────────────────┤
        │ False    │ ['计算机']          ← 精确模式（默认，推荐）   │
        │ True     │ ['计算', '算机', '计算机'] ← 全模式（穷举）    │
        └──────────┴──────────────────────────────────────────────┘
    """

    # ---- 安全执行：整个分词逻辑包裹在 try-except 中，防止非法输入导致程序崩溃 ----
    try:
        # ① 统一小写：消除英文大小写干扰（中文不受影响）
        #    注意：若 text 为 None，此行会抛出 AttributeError，被 except 捕获
        text = text.lower()

        # ② 根据 is_generator 标志，选择 jieba 的分词方式
        if is_generator:
            # 返回生成器：jieba.cut() 是惰性求值，适合处理超长文本，
            # 调用方可用 for word in result 逐词消费，内存友好
            result = jieba.cut(text, cut_all=cut_all)
        else:
            # 返回列表：jieba.lcut() 立即完成分词并返回 list[str]，
            # 便于直接 len()、切片、索引等操作
            # ⚠ 注意：此处 cut_all 被硬编码为 False，不随参数变化
            result = jieba.lcut(text, cut_all=False)

        # （可选）记录成功日志，生产环境可打开
        # logger.info(f"✅ 分词成功：{text}")

        return result  # ③ 正常路径：返回生成器或列表

    # ---- 异常兜底：任何分词失败（None输入、非字符串等）都走这里 ----
    except Exception as e:
        # logger.exception 会自动打印完整 traceback，便于排查
        logger.exception(f"❌ 分词失败")
        return []  # 安全降级：返回空列表，调用方可用 `if not result` 判断


if __name__ == '__main__':
    # ── 准备一段混合了中英文、数字、标点的测试文本 ──
    test_text = """
    宙斯手持雷电法杖：我乃万神之王！执掌雷霆，统御诸神！
    玉皇大帝言出法随：你爱谁谁，掏20块钱，我下楼喝碗胡辣汤。
    职业法师刘海柱 我没开挂卢本伟 水晶吊坠周淑怡 宗门圣主蔡徐坤 
    雷电法王杨永信 落樱神斧华盛顿 不准道人海森堡 虐猫狂人薛定谔 
    屏蔽尊者法拉第 万法归一麦克韦 没有子弹燕双鹰 
    法外狂徒张三 无头骑士路易 潮汐海灵袁华 全程围观...
    """

    # ── 测试 1：默认参数 → 精确模式 + 生成器返回 ──
    # 验证：① 不传任何可选参数时，应返回 Generator 类型
    #       ② 生成器可用 list() 一次性展开
    # print("【测试1】👉 默认：精准模式 + 返回生成器")
    # gen = preprocess_text(test_text)  # 使用默认值：cut_all=False, is_generator=True
    # assert_msg = '我断言️失败'  # 断言失败时的提示信息
    # # 运行时类型检查：确认返回值确实是 Generator（而非 list 或其他）
    # assert isinstance(gen, Generator), assert_msg
    # print("类型：", type(gen))
    # print("转列表结果：", list(gen))  # 消费生成器，一次性打印所有词

    # ── 测试 2：精确模式 + 列表返回 ──
    # 验证：is_generator=False 时，应直接得到 list[str]
    # print("【测试2】👉 精准模式 + 返回列表")
    # lst = preprocess_text(test_text, is_generator=False)
    # print("类型：", type(lst))
    # print("结果：", lst)

    # ── 测试 3：全模式 + 列表返回 ──
    # 验证：cut_all=True 时，精确模式 vs 全模式的切分差异
    # ⚠ 注意：当前实现中 is_generator=False 分支的 cut_all 被硬编码为 False，
    #         因此此测试的实际切分结果与"全模式"预期可能不一致
    # print("【测试3】👉 全模式 + 返回列表")
    # lst_all = preprocess_text(test_text,
    #                           cut_all=True,  # 期望全模式（但列表分支内部忽略了此参数）
    #                           is_generator=False)  # 返回列表
    # print("结果：", lst_all)

    # ── 测试 4：英文自动转小写 ──
    # 验证：text.lower() 生效 —— "Hello"→"hello", "WORLD"→"world"
    # print("【测试4】👉 英文自动转小写")
    # eng_text = "Hello WORLD 你好"
    # res = preprocess_text(eng_text, is_generator=False)
    # print("结果：", res)  # 预期：['hello', ' ', 'world', ' ', '你好']

    # ── 测试 5：空文本 / 非法输入（None）的异常兜底 ──
    # 验证：空字符串 → jieba 分词后为空列表；None → lower() 抛异常 → except 捕获 → 返回 []
    print("【测试5】👉 空文本/异常输入")
    res1 = preprocess_text("", is_generator=False)  # 空字符串：分词结果为 []
    res2 = preprocess_text(None, is_generator=False)  # None：触发 AttributeError → 兜底返回 []
    # 断言：两种异常输入都应安全返回空列表，不能抛出未处理异常
    assert res1 == [] and res2 == [], "我断言️失败"
    print("空字符串：", res1)
    print("None：", res2)