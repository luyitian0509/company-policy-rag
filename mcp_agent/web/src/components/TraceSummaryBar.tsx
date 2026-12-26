import { Tooltip } from 'antd'
import type { TraceSummary } from '../types'

interface Props {
  summary: TraceSummary
  hasData: boolean
}

export default function TraceSummaryBar({ summary, hasData }: Props) {
  return (
    <div className={`summary-bar${hasData ? '' : ' is-empty'}`}>
      <div className="summary-item">
        <span className="summary-label">工具调用</span>
        <span className="summary-value mono">{summary.toolCalls}</span>
        <span className="summary-unit">个</span>
      </div>
      <span className="summary-divider" />
      <div className="summary-item">
        <span className="summary-label">写操作</span>
        <span className="summary-value warn mono">{summary.writeCalls}</span>
        <span className="summary-unit">个</span>
      </div>
      <span className="summary-divider" />
      <Tooltip title={`工具自身耗时合计 ${summary.toolMs} ms`}>
        <div className="summary-item">
          <span className="summary-label">总耗时</span>
          <span className="summary-value mono">{summary.spanMs}</span>
          <span className="summary-unit">ms</span>
        </div>
      </Tooltip>
      <span className="summary-divider" />
      <div className="summary-item">
        <span className="summary-label">待人工审批</span>
        <span className={`summary-value ${summary.pendingApprovals > 0 ? 'alert mono' : 'mono'}`}>
          {summary.pendingApprovals}
        </span>
        <span className="summary-unit">个</span>
      </div>
    </div>
  )
}
