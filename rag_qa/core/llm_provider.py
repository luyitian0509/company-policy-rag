from langchain_openai import ChatOpenAI
from langchain_community.chat_models.tongyi import ChatTongyi
from base import logger, Config

# 全局单例：保证整个项目只创建一个LLM对象
_llm_instance = None


def get_llm():
    """获取云上LLM大模型对象(单例模式, 全局只创建一次)
    :return: ChatOpenAI 大模型对象
    """
    global _llm_instance  # 声明要修改使用全局变量 _llm_instance
    # 如果全局变量 _llm_instance 为 None，则创建一个
    if _llm_instance is None:
        # 创建一个ChatOpenAI对象
        _llm_instance = ChatOpenAI(
            api_key=Config.DASHSCOPE_API_KEY,
            base_url=Config.DASHSCOPE_BASE_URL,
            model=Config.LLM_MODEL,
            temperature=0.1,
            streaming=True
        )
        logger.info(f'LLM实例已创建: model={Config.LLM_MODEL}')
    return _llm_instance


if __name__ == '__main__':
    llm = get_llm()
    # print(llm.invoke("你好!"))

    # ---- 流式调用：model.stream() 返回迭代器，每收到一个 token 片段就打印一次 ----
    full_answer = ""
    for chunk in llm.stream("帮我讲个笑话吧"):
        # chunk 是 AIMessageChunk，content 可能为空字符串（如携带 role 的首帧），需判空
        if chunk.content:
            print(chunk.content, end="", flush=True)  # flush=True 立即刷新到屏幕，才有"打字机"效果
            full_answer += chunk.content

    print("\n---完整回答---")
    print(full_answer)
