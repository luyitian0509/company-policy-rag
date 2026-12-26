import { BranchesOutlined, CheckCircleFilled, CloseCircleFilled } from '@ant-design/icons'
import type { ErrorNode, FinalNode, PlanNode, StatusNode } from '../types'

export function PlanCard({ node }: { node: PlanNode }) {
  return (
    <div className="plan-line">
      <BranchesOutlined className="plan-icon" />
      <span>{node.text}</span>
    </div>
  )
}

export function StatusLine({ node, active }: { node: StatusNode; active: boolean }) {
  return (
    <div className={`status-line${active ? ' is-active' : ''}`}>
      {active ? <span className="pulse-dot" /> : <span className="status-dot" />}
      <span>{node.text}</span>
    </div>
  )
}

export function FinalCard({ node }: { node: FinalNode }) {
  return (
    <div className="tcard tcard-final">
      <div className="final-head">
        <CheckCircleFilled className="final-icon" />
        <span>最终回答</span>
      </div>
      <div className="final-text">{node.text}</div>
    </div>
  )
}

export function ErrorCard({ node }: { node: ErrorNode }) {
  return (
    <div className="tcard tcard-error">
      <div className="error-head">
        <CloseCircleFilled className="error-icon" />
        <span>执行失败</span>
      </div>
      <div className="error-text">{node.message}</div>
    </div>
  )
}
