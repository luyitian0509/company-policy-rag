"""
企业制度智能问答项目 - 提示词模板管理模块 (prompts.py)

本模块定义了 RAG（Retrieval-Augmented Generation）系统中所有使用的 Prompt 模板。
通过 RAGPrompts 类统一管理，支持多种检索增强策略：
  - 直接检索（Standard RAG）
  - 先猜后搜（HyDE - Hypothetical Document Embeddings）
  - 子查询分解检索（Sub-query Decomposition）
  - 回溯简化检索（Backtracking）
  - 带历史会话的对话增强检索（Conversation with History）
"""

from langchain_core.prompts import PromptTemplate


class RAGPrompts:
    """
    RAG 提示词模板管理类（静态方法集合）。

    本类不实例化，所有方法均为 @staticmethod，用于返回对应的 PromptTemplate 对象。
    每种检索策略对应一个独立的模板方法，便于在 RAG Pipeline 中按需调用。

    支持的检索策略：
        1. rag_prompt()              - 直接检索：基于向量检索结果 + 问题，让 LLM 生成回答
        2. hyde_prompt()             - 先猜后搜（HyDE）：先生成假设性文档，再用其进行向量检索
        3. subquery_prompt()         - 子查询检索：将复杂问题拆分为多个子问题，分别检索后合并
        4. backtracking_prompt()     - 回溯检索：将复杂问题简化为更基础的问题，降低检索难度
        5. rag_prompt_withhistory()  - 带历史会话的对话增强：结合多轮对话上下文进行回答
    """

    @staticmethod
    def rag_prompt():
        """
        【直接检索策略】标准 RAG 提示词模板。

        用途：
            将向量数据库检索到的文档片段（context）与用户问题（question）组合，
            引导 LLM 基于检索结果生成最终答案。

        模板变量说明：
            {context}   - 从向量数据库中检索到的相关文档片段（可能为空）
            {question}  - 用户提出的原始问题
            {phone}     - 兜底联系方式，当信息不足时引导用户联系人工客服

        回答策略：
            - 有上下文时：基于检索文档回答，并标注来源
            - 无上下文时：基于模型自身知识回答
            - 无法回答时：返回固定兜底话术（含客服电话）

        Returns:
            PromptTemplate: 配置好的 LangChain PromptTemplate 实例
        """
        return PromptTemplate(
            template="""  
            你是企业制度智能助手，帮助员工回答公司规章制度相关的问题。  
            如果提供了上下文，请基于上下文回答；如果没有上下文，请直接根据你的知识回答。  
            如果答案来源于检索到的文档，请在回答中说明。

            上下文: {context}  
            问题: {question}  

            如果无法回答，请回复："信息不足，无法回答，请联系HR或行政部门。"  
            如果是基于检索结果回答，请在答案中说明文档来源，比如：
            **以上回答基于公司制度知识库。**
            """,
            # 输入变量列表：这些变量在调用 .format() 时会被实际值替换
            input_variables=["context", "question", "phone"],
        )

    @staticmethod
    def hyde_prompt():
        """
        【先猜后搜策略 - HyDE】假设性文档生成提示词模板。

        用途：
            HyDE（Hypothetical Document Embeddings）是一种检索增强策略：
            1. 先让 LLM 根据用户问题生成一个"假设性答案/文档"
            2. 用该假设答案的向量表示去检索真实文档
            3. 将检索到的真实文档作为上下文，再生成最终答案

            本模板用于步骤 1，即生成假设性答案。

        模板变量说明：
            {query} - 用户的原始查询问题

        Returns:
            PromptTemplate: 配置好的 LangChain PromptTemplate 实例
        """
        return PromptTemplate(
            template="""  
            假设你是用户，想了解以下问题，请生成一个简短的假设答案：  
            问题: {query}  
            假设答案:  
            """,
            # 仅需用户查询作为输入，LLM 输出即为假设答案
            input_variables=["query"],
        )

    @staticmethod
    def subquery_prompt():
        """
        【子查询分解检索策略】复杂问题拆解提示词模板。

        用途：
            当用户问题过于复杂时，将其拆分为多个可独立检索的子查询。
            对每个子查询分别执行向量检索，最终将结果合并生成完整答案。
            适用于涉及多个实体、多个步骤的复杂问答场景。

        模板变量说明：
            {query} - 用户的原始复杂查询

        Returns:
            PromptTemplate: 配置好的 LangChain PromptTemplate 实例
        """
        return PromptTemplate(
            template="""  
            将以下复杂查询分解为多个简单子查询，每行一个子查询：  
            查询: {query}  
            子查询:  
            """,
            # 仅需原始查询，LLM 输出为多行子查询（以换行符分隔）
            input_variables=["query"],
        )

    @staticmethod
    def backtracking_prompt():
        """
        【回溯简化检索策略】问题简化提示词模板。

        用途：
            当复杂问题的检索效果不佳时，回溯生成一个更简单、更基础的问题版本，
            用简化后的问题进行向量检索，提高召回率。
            适用于专业术语过多、句式复杂的查询场景。

        模板变量说明：
            {query} - 用户的原始复杂查询

        Returns:
            PromptTemplate: 配置好的 LangChain PromptTemplate 实例
        """
        return PromptTemplate(
            template="""  
            将以下复杂查询简化为一个更简单的问题：  
            查询: {query}  
            简化问题:  
            """,
            # 仅需原始查询，LLM 输出为一个简化后的问题字符串
            input_variables=["query"],
        )

    @staticmethod
    def rag_prompt_withhistory():
        """
        【带历史会话的对话增强策略】多轮对话 RAG 提示词模板。

        用途：
            在多轮对话场景下，结合对话历史记录（history）、检索上下文（context）
            和用户当前问题（question），生成更连贯、更准确的回答。

        与 rag_prompt 的区别：
            - 新增了 {history} 变量，支持多轮对话记忆
            - 包含更详细的分步处理逻辑（分析→评估→生成）
            - 对回答长度做了 300 字限制
            - 优先参考最近一轮对话主题

        模板变量说明：
            {context}  - 向量检索到的相关文档片段
            {history}  - 最近几轮对话的历史记录（用户与助手的交互）
            {question} - 用户当前提出的问题
            {phone}    - 兜底联系电话（信息不足时使用）

        Returns:
            PromptTemplate: 配置好的 LangChain PromptTemplate 实例
        """
        return PromptTemplate(
            template="""
        你是企业制度智能助手，负责帮助员工回答公司规章制度相关的问题。请按照以下步骤处理：
        1. **分析问题和上下文**：
           - 基于提供的上下文（如果有）和你的知识回答问题。
           - 如果答案来源于检索到的文档，请在回答中明确说明，例如："根据提供的制度文档，……"。
        2. **评估对话历史**：
           - 检查对话历史是否与当前问题相关（例如，是否涉及相同的话题、实体或问题背景）。
           - 如果对话历史与问题相关，请结合历史信息生成更准确的回答。
           - 如果对话历史无关（例如，仅包含问候或不相关的内容），忽略历史，仅基于上下文和问题回答。
           - 优先参考**最近一轮对话**的主题回答用户当前问题
        3. **生成回答**：
           - 提供清晰、准确的回答，避免无关信息。
           - 回答简洁聚焦，限制在300字以内。
           - 如果上下文和历史消息均不足以回答问题，请回复："信息不足，无法回答，请联系HR或行政部门。"
        **对话历史**:
        {history}
        **上下文**: 
        {context}
        **问题**: 
        {question}
        **回答**:
        """,
            # 注意：变量顺序为 context, history, question, phone
            # 实际填充时通过 .format(context=..., history=..., question=..., phone=...) 调用
            input_variables=["context", "history", "question", "phone"],
        )


# ===================== 本地测试入口 =====================
# 用于验证 rag_prompt 模板能否正确渲染，可在开发阶段直接运行本文件进行测试
if __name__ == '__main__':

    # 获取标准 RAG 直接检索的 PromptTemplate 实例
    rag_prompt = RAGPrompts.rag_prompt()

    # 使用测试数据填充模板变量，验证渲染效果
    result = rag_prompt.format(
        context="公司差旅报销标准：一线城市住宿每晚不超过 500 元，"
                "二线城市不超过 400 元，其他城市不超过 300 元。",
        question="一线城市住宿报销上限是多少?",
        phone="12345678911"
    )

    # 打印渲染后的完整 prompt，确认变量替换是否正确
    print(f'基础RAG模板结果: {result}')
