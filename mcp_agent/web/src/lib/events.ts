import type {
  AgentEvent,
  ApprovalNode,
  ApprovalState,
  TimelineNode,
  ToolKind,
  ToolNode,
  TraceSummary,
} from '../types'

let seq = 0
const nextKey = (prefix: string) => `${prefix}-${++seq}-${Date.now().toString(36)}`

function lastIndexByCallId(nodes: TimelineNode[], callId: string): number {
  for (let i = nodes.length - 1; i >= 0; i -= 1) {
    const node = nodes[i]
    if ((node.kind === 'tool' || node.kind === 'approval') && node.callId === callId) return i
  }
  return -1
}

/**
 * 把一条 SSE 事件归并进时间线：
 * - tool_call 新增节点
 * - tool_result 按 id 回填到对应节点（tool / approval 都支持），保证「调用 + 结果」在同一张卡片里折叠展示
 */
export function applyEvent(
  nodes: TimelineNode[],
  event: AgentEvent,
  at: number = Date.now(),
): TimelineNode[] {
  switch (event.type) {
    case 'status':
      return [...nodes, { kind: 'status', key: nextKey('st'), text: event.text, at }]

    case 'plan':
      return [...nodes, { kind: 'plan', key: nextKey('pl'), text: event.text, at }]

    case 'tool_call':
      return [
        ...nodes,
        {
          kind: 'tool',
          key: nextKey('tc'),
          callId: event.id,
          name: event.name,
          args: event.args ?? {},
          at,
        },
      ]

    case 'tool_result': {
      const result = {
        ok: event.ok,
        summary: event.summary,
        data: event.data,
        elapsed_ms: event.elapsed_ms,
      }
      const index = lastIndexByCallId(nodes, event.id)
      if (index < 0) {
        // 结果先到（异常情况）：补一张占位卡片，保证信息不丢
        const placeholder: ToolNode = {
          kind: 'tool',
          key: nextKey('tc'),
          callId: event.id,
          name: '未知工具',
          args: {},
          at,
          result,
        }
        return [...nodes, placeholder]
      }
      const next = nodes.slice()
      const target = next[index]
      if (target.kind === 'tool') {
        next[index] = { ...target, result }
      } else {
        next[index] = { ...(target as ApprovalNode), result }
      }
      return next
    }

    case 'approval_required':
      return [
        ...nodes,
        {
          kind: 'approval',
          key: nextKey('ap'),
          callId: event.id,
          name: event.name,
          args: event.args ?? {},
          preview: event.preview,
          state: 'pending',
          at,
        },
      ]

    case 'final':
      return [...nodes, { kind: 'final', key: nextKey('fn'), text: event.text, at }]

    case 'error':
      return [...nodes, { kind: 'error', key: nextKey('er'), message: event.message, at }]

    default:
      return nodes
  }
}

/** 更新某次审批的本地状态（提交中 / 已批准 / 已拒绝 / 失败） */
export function updateApproval(
  nodes: TimelineNode[],
  callId: string,
  patch: { state?: ApprovalState; note?: string },
): TimelineNode[] {
  const index = lastIndexByCallId(nodes, callId)
  if (index < 0) return nodes
  const target = nodes[index]
  if (target.kind !== 'approval') return nodes
  const next = nodes.slice()
  next[index] = { ...target, ...patch }
  return next
}

/** 轨迹顶部汇总条：工具调用数 / 写操作数 / 耗时 */
export function summarizeTrace(
  nodes: TimelineNode[],
  kindOf: (name: string) => ToolKind,
  startedAt?: number | null,
): TraceSummary {
  let toolCalls = 0
  let writeCalls = 0
  let toolMs = 0
  let pendingApprovals = 0

  for (const node of nodes) {
    if (node.kind === 'tool') {
      toolCalls += 1
      if (kindOf(node.name) === 'write') writeCalls += 1
      toolMs += node.result?.elapsed_ms ?? 0
    } else if (node.kind === 'approval') {
      toolCalls += 1
      writeCalls += 1
      toolMs += node.result?.elapsed_ms ?? 0
      if (node.state === 'pending' || node.state === 'submitting') pendingApprovals += 1
    }
  }

  const first = nodes.length > 0 ? startedAt ?? nodes[0].at : 0
  const last = nodes.length > 0 ? nodes[nodes.length - 1].at : 0

  return {
    toolCalls,
    writeCalls,
    toolMs,
    spanMs: nodes.length > 0 ? Math.max(0, last - first) : 0,
    pendingApprovals,
  }
}
