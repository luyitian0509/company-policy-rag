"""审核链路的提示词模板（中文）。

职责边界：提示词只用于「理解与解释」——字段抽取、语义补充判定、报告措辞；
金额/时限/审批层级等硬约束不交给 LLM，避免不可复现的判定结果。
"""

DOC_PARSE_PROMPT = """你是企业合规审核系统的单据解析助手。请把下面的原始单据文本解析成结构化字段。

场景：{scene_label}
原始单据：
{document}

输出要求：
1. 只输出一个 JSON 对象，不要输出任何解释、Markdown 代码块标记或多余文字。
2. 能解析到的字段就输出，解析不到的字段不要编造，直接省略。
3. 日期统一为 YYYY-MM-DD；金额只输出数字；数量、天数、晚数只输出数字。
4. 若单据中出现"未审批""无发票""未提交"等信息，对应布尔字段输出 false。

建议字段（按需使用）：
amount(金额), category(费用类型), occur_date(费用发生日期), submit_date(提交日期),
city(城市), nights(住宿晚数), nightly_rate(每晚单价), headcount(人数),
per_person_amount(人均金额), guest_level(客户级别), days(天数),
invoice_title(发票抬头), invoice_tax_no(发票税号), invoice_type(发票类型),
has_invoice(是否有发票), approved_roles(已审批节点数组),
pre_trip_approved(是否提前提交出差申请), over_standard_approved(超标是否提前审批),
pdf_original(是否有电子发票PDF原件), late_minutes(月累计迟到分钟), forget_punch_count(补卡次数),
leave_type(请假类型), leave_days(请假天数), leave_approver(审批人), ot_hours_month(月加班小时),
password(密码), password_age_days(密码已使用天数), software(安装软件), usb(外接存储),
data_channel(文件传输渠道)
"""

DIMENSION_JUDGE_PROMPT = """你是企业制度合规判定助手，当前负责「{dimension_label}」这一维度。

单据字段（已结构化）：
{fields}

检索到的相关制度条款：
{clauses}

规则引擎已给出的判定结果：
{rule_findings}

请完成两件事：
1. 逐条核对规则引擎的判定，若与制度条款冲突，指出冲突点；
2. 补充规则引擎覆盖不到的语义风险（例如费用事由与发票内容不一致、同一事项拆分报销等）。

输出要求：
- 只输出 JSON：{{"extra_findings": [{{"title": "...", "detail": "...", "suggest": "...", "severity": "high|medium|low", "basis": "引用条款"}}]}}
- 没有补充风险时输出 {{"extra_findings": []}}
- 不要重复规则引擎已命中的问题；不要编造制度条款。
"""

REPORT_PROMPT = """你是合规审核报告撰写助手。请基于以下事实撰写报告正文的「审核结论与整改建议」部分。

单据信息：{fields}
风险等级：{risk_level}（风险分 {risk_score}）
处理决定：{decision}
违规明细：{violations}
人工复核意见：{human_feedback}

要求：
1. 用中文书面语，3-6 句话，不要分点罗列规则；
2. 必须明确写出违规项、对应的制度条款和整改动作；
3. 不得引入事实之外的信息，不得给出制度中不存在的处罚结论。
"""
