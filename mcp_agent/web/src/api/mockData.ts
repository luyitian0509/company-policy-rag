import type { AgentEvent, ToolSpec } from '../types'

/** 后端 /api/tools 不可用时的 mock 工具清单（与契约中的 9 个工具一致） */
export const MOCK_TOOLS: ToolSpec[] = [
  {
    name: 'search_policy',
    description: '在企业制度知识库中做语义检索，返回最相关的条款片段及出处。',
    kind: 'read',
    params: [
      { name: 'query', type: 'string', required: true, description: '自然语言问题或关键词' },
      { name: 'top_k', type: 'number', required: false, description: '返回条数，默认 5' },
    ],
  },
  {
    name: 'get_policy_section',
    description: '按制度文号 + 章节号读取条款原文，用于精确引用。',
    kind: 'read',
    params: [
      { name: 'doc_id', type: 'string', required: true, description: '制度文号，如 TRAVEL-2026' },
      { name: 'section', type: 'string', required: true, description: '章节号，如 3.1' },
    ],
  },
  {
    name: 'get_employee',
    description: '按姓名 / 工号查询员工档案：部门、职级与直属主管。',
    kind: 'read',
    params: [
      { name: 'keyword', type: 'string', required: true, description: '姓名或工号' },
    ],
  },
  {
    name: 'get_leave_balance',
    description: '查询指定员工某年度的年假额度、已用与剩余天数。',
    kind: 'read',
    params: [
      { name: 'employee_id', type: 'string', required: true, description: '员工工号' },
      { name: 'year', type: 'number', required: false, description: '年度，默认当年' },
    ],
  },
  {
    name: 'list_pending_approvals',
    description: '列出当前待人工审批的单据，用于跟进审批进度。',
    kind: 'read',
    params: [
      { name: 'limit', type: 'number', required: false, description: '返回条数，默认 10' },
    ],
  },
  {
    name: 'check_receipt_limits',
    description: '把单据金额与差旅 / 报销标准比对，返回上限、超标金额与依据条款。',
    kind: 'read',
    params: [
      { name: 'city', type: 'string', required: true, description: '消费发生城市' },
      { name: 'category', type: 'string', required: true, description: '类别：住宿 / 餐饮 / 交通' },
      { name: 'amount', type: 'number', required: true, description: '单据金额（元）' },
      { name: 'nights', type: 'number', required: false, description: '住宿晚数' },
    ],
  },
  {
    name: 'submit_request',
    description: '提交请假 / 加班 / 出差等审批单据（写操作，必须人工确认）。',
    kind: 'write',
    params: [
      { name: 'employee_id', type: 'string', required: true, description: '员工工号' },
      {
        name: 'request_type',
        type: 'string',
        required: true,
        description: '单据类型：annual_leave / sick_leave / overtime',
      },
      { name: 'start_date', type: 'string', required: true, description: '开始日期 YYYY-MM-DD' },
      { name: 'end_date', type: 'string', required: true, description: '结束日期 YYYY-MM-DD' },
      { name: 'reason', type: 'string', required: false, description: '申请事由' },
    ],
  },
  {
    name: 'submit_expense',
    description: '提交报销单据并进入审批流（写操作，必须人工确认）。',
    kind: 'write',
    params: [
      { name: 'employee_id', type: 'string', required: true, description: '员工工号' },
      { name: 'city', type: 'string', required: true, description: '消费城市' },
      { name: 'category', type: 'string', required: true, description: '费用类别' },
      { name: 'amount', type: 'number', required: true, description: '报销金额（元）' },
      { name: 'invoice_no', type: 'string', required: false, description: '发票号' },
    ],
  },
  {
    name: 'escalate_to_human',
    description: '把当前会话升级给人工审批人，并附上需要判断的理由。',
    kind: 'write',
    params: [
      { name: 'reason', type: 'string', required: true, description: '转人工原因' },
      { name: 'call_id', type: 'string', required: false, description: '关联的工具调用 id' },
    ],
  },
]

export interface MockStep {
  delay: number
  event: AgentEvent
}

const step = (delay: number, event: AgentEvent): MockStep => ({ delay, event })

const LEAVE_SCRIPT: MockStep[] = [
  step(380, { type: 'status', text: '正在思考…' }),
  step(420, {
    type: 'plan',
    text: '先确认员工身份与年假余额，再核对请假制度要求，最后提交审批单',
  }),
  step(460, { type: 'tool_call', id: 'c1', name: 'get_employee', args: { keyword: '张三' } }),
  step(440, {
    type: 'tool_result',
    id: 'c1',
    ok: true,
    summary: '张三是销售部员工（工号 E1024），直属主管李强',
    data: {
      employee_id: 'E1024',
      name: '张三',
      department: '销售部',
      title: '高级客户经理',
      manager: '李强',
      hire_date: '2022-03-14',
    },
    elapsed_ms: 34,
  }),
  step(400, {
    type: 'tool_call',
    id: 'c2',
    name: 'get_leave_balance',
    args: { employee_id: 'E1024', year: 2026 },
  }),
  step(460, {
    type: 'tool_result',
    id: 'c2',
    ok: true,
    summary: '2026 年度年假剩余 5 天（共 10 天，已用 5 天）',
    data: {
      employee_id: 'E1024',
      year: 2026,
      entitlement_days: 10,
      used_days: 5,
      remaining_days: 5,
      carry_over_days: 0,
    },
    elapsed_ms: 12,
  }),
  step(380, {
    type: 'plan',
    text: '余额充足；年假需提前 3 个工作日报批，下周三（2026-12-30）符合要求',
  }),
  step(420, {
    type: 'tool_call',
    id: 'c3',
    name: 'search_policy',
    args: { query: '年假 提前申请 天数', top_k: 3 },
  }),
  step(480, {
    type: 'tool_result',
    id: 'c3',
    ok: true,
    summary: '《员工假期管理制度》4.2：年假须提前 3 个工作日提交申请',
    data: {
      hits: [
        {
          doc_id: 'LEAVE-2026',
          section: '4.2',
          score: 0.93,
          snippet: '年假申请须提前 3 个工作日提交，由直属主管审批。',
        },
        {
          doc_id: 'LEAVE-2026',
          section: '4.5',
          score: 0.81,
          snippet: '单次连续年假不超过 5 个工作日，超过需部门负责人复核。',
        },
      ],
    },
    elapsed_ms: 21,
  }),
  step(520, {
    type: 'approval_required',
    id: 'c4',
    name: 'submit_request',
    args: {
      employee_id: 'E1024',
      request_type: 'annual_leave',
      start_date: '2026-12-30',
      end_date: '2026-12-31',
      reason: '个人事务',
    },
    preview: '将提交：张三 年假 2026-12-30 至 2026-12-31（2 个工作日），提交后进入直属主管李强审批。',
  }),
]

const POLICY_SCRIPT: MockStep[] = [
  step(360, { type: 'status', text: '正在思考…' }),
  step(400, { type: 'plan', text: '先在制度库检索住宿标准相关条款，再读取原文核对适用范围' }),
  step(460, {
    type: 'tool_call',
    id: 'c1',
    name: 'search_policy',
    args: { query: '出差住宿标准 杭州', top_k: 5 },
  }),
  step(500, {
    type: 'tool_result',
    id: 'c1',
    ok: true,
    summary: '命中 3 条条款，最高相似度 0.91（差旅费管理办法 3.1）',
    data: {
      hits: [
        {
          doc_id: 'TRAVEL-2026',
          section: '3.1',
          score: 0.91,
          snippet: '一线城市住宿费上限 600 元/晚。',
        },
        {
          doc_id: 'TRAVEL-2026',
          section: '3.3',
          score: 0.78,
          snippet: '新一线城市住宿费上限 450 元/晚。',
        },
        {
          doc_id: 'TRAVEL-2025',
          section: '2.4',
          score: 0.62,
          snippet: '旧版标准已被 2026 版替代，仅作历史参考。',
        },
      ],
    },
    elapsed_ms: 28,
  }),
  step(420, {
    type: 'tool_call',
    id: 'c2',
    name: 'get_policy_section',
    args: { doc_id: 'TRAVEL-2026', section: '3.1' },
  }),
  step(440, {
    type: 'tool_result',
    id: 'c2',
    ok: true,
    summary: '《差旅费管理办法》3.1：一线城市（含杭州）住宿上限 600 元/晚',
    data: {
      doc_id: 'TRAVEL-2026',
      section: '3.1',
      title: '住宿费标准',
      text: '一线城市（北京、上海、广州、深圳、杭州）住宿费上限 600 元/晚；新一线城市 450 元/晚；其他城市 350 元/晚。旺季浮动不超过 10%。',
      effective_from: '2026-01-01',
    },
    elapsed_ms: 9,
  }),
  step(480, {
    type: 'final',
    text: '杭州按一线城市执行，住宿费上限 600 元/晚（《差旅费管理办法》TRAVEL-2026 第 3.1 条，2026-01-01 起生效）。\n旺季浮动不超过 10%，超出部分需部门负责人与财务双重审批。',
  }),
]

const EXPENSE_SCRIPT: MockStep[] = [
  step(380, { type: 'status', text: '正在思考…' }),
  step(420, {
    type: 'plan',
    text: '先把单据金额与住宿标准比对，判断是否超标，再决定走自动通过还是人工审批',
  }),
  step(460, {
    type: 'tool_call',
    id: 'c1',
    name: 'check_receipt_limits',
    args: { city: '杭州', category: '住宿', amount: 620, nights: 1 },
  }),
  step(520, {
    type: 'tool_result',
    id: 'c1',
    ok: true,
    summary: '超出杭州住宿标准 20 元/晚（上限 600，单据 620）',
    data: {
      city: '杭州',
      category: '住宿',
      limit_per_night: 600,
      amount: 620,
      nights: 1,
      over_amount: 20,
      policy_ref: 'TRAVEL-2026#3.1',
      decision: 'need_manual_approval',
    },
    elapsed_ms: 17,
  }),
  step(420, {
    type: 'plan',
    text: '单据超标 20 元 → 属于「需人工确认」区间，先查超标审批流程再提交',
  }),
  step(460, {
    type: 'tool_call',
    id: 'c2',
    name: 'search_policy',
    args: { query: '住宿超标 报销 审批流程', top_k: 2 },
  }),
  step(480, {
    type: 'tool_result',
    id: 'c2',
    ok: true,
    summary: '《差旅费管理办法》5.4：超标需部门负责人 + 财务双重审批',
    data: {
      hits: [
        {
          doc_id: 'TRAVEL-2026',
          section: '5.4',
          score: 0.88,
          snippet: '超标 50 元以内由部门负责人审批；超过 50 元需财务复核。',
        },
      ],
    },
    elapsed_ms: 19,
  }),
  step(520, {
    type: 'approval_required',
    id: 'c3',
    name: 'submit_expense',
    args: {
      employee_id: 'E1024',
      city: '杭州',
      category: '住宿',
      amount: 620,
      invoice_no: 'INV-2026-1203',
    },
    preview:
      '将提交：张三 · 杭州住宿报销 620 元（发票 INV-2026-1203）。该单据超出标准 20 元/晚，将转部门负责人李强审批。',
  }),
]

const BALANCE_SCRIPT: MockStep[] = [
  step(360, { type: 'status', text: '正在思考…' }),
  step(400, { type: 'plan', text: '查询员工档案确认工号，再读取本年度年假余额' }),
  step(440, { type: 'tool_call', id: 'c1', name: 'get_employee', args: { keyword: '张三' } }),
  step(440, {
    type: 'tool_result',
    id: 'c1',
    ok: true,
    summary: '张三是销售部员工（工号 E1024）',
    data: { employee_id: 'E1024', name: '张三', department: '销售部', manager: '李强' },
    elapsed_ms: 18,
  }),
  step(400, {
    type: 'tool_call',
    id: 'c2',
    name: 'get_leave_balance',
    args: { employee_id: 'E1024', year: 2026 },
  }),
  step(460, {
    type: 'tool_result',
    id: 'c2',
    ok: true,
    summary: '剩余年假 5 天（共 10 天，已用 5 天）',
    data: {
      employee_id: 'E1024',
      year: 2026,
      entitlement_days: 10,
      used_days: 5,
      remaining_days: 5,
      expiring_days: 2,
      expire_at: '2027-03-31',
    },
    elapsed_ms: 11,
  }),
  step(480, {
    type: 'final',
    text: '你（张三，E1024）2026 年度年假共 10 天，已使用 5 天，剩余 5 天。\n其中 2 天需在 2027-03-31 前使用，逾期不再结转。',
  }),
]

const FALLBACK_SCRIPT: MockStep[] = [
  step(380, { type: 'status', text: '正在思考…' }),
  step(420, { type: 'plan', text: '先在制度库中检索相关问题，再给出答复' }),
  step(460, {
    type: 'tool_call',
    id: 'c1',
    name: 'search_policy',
    args: { query: '企业制度 常见问题', top_k: 3 },
  }),
  step(500, {
    type: 'tool_result',
    id: 'c1',
    ok: true,
    summary: '命中 2 条相关条款',
    data: {
      hits: [
        { doc_id: 'TRAVEL-2026', section: '3.1', score: 0.72, snippet: '一线城市住宿上限 600 元/晚。' },
        { doc_id: 'LEAVE-2026', section: '4.2', score: 0.66, snippet: '年假须提前 3 个工作日申请。' },
      ],
    },
    elapsed_ms: 23,
  }),
  step(460, {
    type: 'final',
    text: '（演示数据）我可以帮你检索制度条款，或核对单据是否超标。试着问我「杭州住宿标准是多少」或「帮我看看这张报销单」。',
  }),
]

/** 按消息内容挑选演示脚本 */
export function buildMockScript(message: string): MockStep[] {
  const text = message.trim()
  if (/(还剩|剩余|多少).{0,4}年假|年假.{0,4}(还剩|余额)/.test(text)) return BALANCE_SCRIPT
  if (/报销单|报销|单据|发票/.test(text)) return EXPENSE_SCRIPT
  if (/请假|休年假|下周三|请年假/.test(text)) return LEAVE_SCRIPT
  if (/住宿|标准|制度|规定/.test(text)) return POLICY_SCRIPT
  return FALLBACK_SCRIPT
}

/** mock 模式下人工审批后的补全事件：回填 tool_result，并给出 final */
export function buildMockApprovalEvents(
  callId: string,
  toolName: string,
  preview: string,
  approved: boolean,
): MockStep[] {
  return [
    step(240, {
      type: 'tool_result',
      id: callId,
      ok: approved,
      summary: approved
        ? `${toolName} 执行成功，单据已写入并进入审批流`
        : '用户拒绝，写操作未执行，单据保持原状',
      data: approved
        ? { executed: true, tool: toolName, record_id: 'REQ-2026-1204', status: 'pending_manager' }
        : { executed: false, tool: toolName, reason: 'human_rejected' },
      elapsed_ms: 46,
    }),
    step(420, {
      type: 'final',
      text: approved
        ? `${preview}\n\n状态：待直属主管审批（单据号 REQ-2026-1204）。`
        : '已按你的选择拒绝本次写操作，未写入任何单据。可以继续追问，或修改条件后重新提交。',
    }),
  ]
}
