import { useEffect, useRef } from 'react'
import type { AgentSession } from '../hooks/useAgentSession'
import EmptyTrace from './EmptyTrace'
import TraceNodeView from './TraceNodeView'
import TraceSummaryBar from './TraceSummaryBar'

export default function TracePanel({ session }: { session: AgentSession }) {
  const { nodes, running, summary, kindOf, approvalBusy, approve } = session
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [nodes.length, running])

  return (
    <div className="trace">
      <header className="pane-head">
        <div className="pane-title">
          执行轨迹
          <span className="pane-sub mono">execution trace</span>
        </div>
        <span className={`pane-hint${running ? ' is-live' : ''}`}>
          {running ? 'Agent 执行中…' : nodes.length > 0 ? '本轮结束' : '等待输入'}
        </span>
      </header>

      <TraceSummaryBar summary={summary} hasData={nodes.length > 0} />

      <div className="trace-scroll" ref={scrollRef}>
        {nodes.length === 0 ? (
          <EmptyTrace />
        ) : (
          <div className="trace-list">
            {nodes.map((node, index) => (
              <TraceNodeView
                key={node.key}
                node={node}
                kindOf={kindOf}
                last={index === nodes.length - 1}
                running={running}
                busyCallId={approvalBusy}
                onApprove={approve}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
