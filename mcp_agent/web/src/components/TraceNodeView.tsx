import type { TimelineNode, ToolKind } from '../types'
import ApprovalCard from './ApprovalCard'
import ToolCard from './ToolCard'
import { ErrorCard, FinalCard, PlanCard, StatusLine } from './TraceCards'

interface Props {
  node: TimelineNode
  kindOf: (name: string) => ToolKind
  last: boolean
  running: boolean
  busyCallId: string | null
  onApprove: (callId: string, approved: boolean) => void
}

const DOT_CLASS: Record<TimelineNode['kind'], string> = {
  status: 'dot-muted',
  plan: 'dot-plan',
  tool: 'dot-tool',
  approval: 'dot-approval',
  final: 'dot-final',
  error: 'dot-error',
}

export default function TraceNodeView({ node, kindOf, last, running, busyCallId, onApprove }: Props) {
  return (
    <div className="trace-row">
      <div className="trace-rail">
        <span className={`trace-dot ${DOT_CLASS[node.kind]}`} />
        {!(last && !running) && <span className="trace-line" />}
      </div>

      <div className="trace-body">
        {node.kind === 'status' && <StatusLine node={node} active={last && running} />}
        {node.kind === 'plan' && <PlanCard node={node} />}
        {node.kind === 'tool' && <ToolCard node={node} kind={kindOf(node.name)} />}
        {node.kind === 'approval' && (
          <ApprovalCard node={node} busy={busyCallId === node.callId} onDecide={onApprove} />
        )}
        {node.kind === 'final' && <FinalCard node={node} />}
        {node.kind === 'error' && <ErrorCard node={node} />}
      </div>
    </div>
  )
}
