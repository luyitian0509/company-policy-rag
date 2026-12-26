/** 后端接口契约（字段名与 mcp_agent 后端严格一致） */

export type PlannerMode = 'llm' | 'offline'

export interface HealthResponse {
  ok: boolean
  planner: PlannerMode
}

export type ToolKind = 'read' | 'write'

export interface ToolParamSpec {
  name: string
  type: string
  required: boolean
  description: string
}

export interface ToolSpec {
  name: string
  description: string
  kind: ToolKind
  params: ToolParamSpec[]
}

export interface ToolsResponse {
  tools: ToolSpec[]
}

/** /api/chat SSE 单条事件 */
export type AgentEvent =
  | { type: 'status'; text: string }
  | { type: 'plan'; text: string }
  | { type: 'tool_call'; id: string; name: string; args: Record<string, unknown> }
  | {
      type: 'tool_result'
      id: string
      ok: boolean
      summary: string
      data: unknown
      elapsed_ms: number
    }
  | {
      type: 'approval_required'
      id: string
      name: string
      args?: Record<string, unknown>
      preview: string
    }
  | { type: 'final'; text: string }
  | { type: 'error'; message: string }

export interface ChatRequest {
  session_id: string
  message: string
}

export interface ApproveRequest {
  session_id: string
  call_id: string
  approved: boolean
  note?: string
}

export interface ResetRequest {
  session_id: string
}

export interface OkResponse {
  ok: boolean
}

/** 人工审批的本地状态 */
export type ApprovalState = 'pending' | 'submitting' | 'approved' | 'rejected' | 'failed'

export interface ToolResultLite {
  ok: boolean
  summary: string
  data: unknown
  elapsed_ms: number
}

interface BaseNode {
  key: string
  at: number
}

export interface StatusNode extends BaseNode {
  kind: 'status'
  text: string
}

export interface PlanNode extends BaseNode {
  kind: 'plan'
  text: string
}

export interface ToolNode extends BaseNode {
  kind: 'tool'
  callId: string
  name: string
  args: Record<string, unknown>
  result?: ToolResultLite
}

export interface ApprovalNode extends BaseNode {
  kind: 'approval'
  callId: string
  name: string
  args: Record<string, unknown>
  preview: string
  state: ApprovalState
  note?: string
  result?: ToolResultLite
}

export interface FinalNode extends BaseNode {
  kind: 'final'
  text: string
}

export interface ErrorNode extends BaseNode {
  kind: 'error'
  message: string
}

export type TimelineNode = StatusNode | PlanNode | ToolNode | ApprovalNode | FinalNode | ErrorNode

export type TouchableNode = Exclude<TimelineNode, StatusNode>

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  text: string
  at: number
}

/** live：真后端；mock：内置脚本演示 */
export type RunMode = 'detecting' | 'live' | 'mock'

export interface TraceSummary {
  toolCalls: number
  writeCalls: number
  toolMs: number
  spanMs: number
  pendingApprovals: number
}
