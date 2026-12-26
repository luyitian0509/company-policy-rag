import { useState } from 'react'
import { Button, Tag } from 'antd'
import { SafetyCertificateFilled, WarningFilled } from '@ant-design/icons'
import type { ApprovalNode } from '../types'
import { toJson } from '../lib/format'
import { ArgsTable, KindTag } from './Tags'

interface Props {
  node: ApprovalNode
  busy: boolean
  onDecide: (callId: string, approved: boolean) => void
}

export default function ApprovalCard({ node, busy, onDecide }: Props) {
  const [showData, setShowData] = useState(false)
  const pending = node.state === 'pending'
  const submitting = node.state === 'submitting'
  const decided = node.state === 'approved' || node.state === 'rejected'

  return (
    <div className={`tcard tcard-approval${decided ? ' is-decided' : ''}`}>
      <div className="approval-head">
        <WarningFilled className="approval-icon" />
        <span className="approval-title">需要人工确认的写操作</span>
        <KindTag kind="write" />
        <span className="approval-tool mono">{node.name}</span>
      </div>

      <div className="approval-preview">{node.preview}</div>

      <details className="approval-args">
        <summary>查看调用参数</summary>
        <ArgsTable args={node.args} />
      </details>

      <div className="approval-actions">
        {(pending || submitting) && (
          <>
            <Button
              type="primary"
              loading={submitting || busy}
              style={{ background: '#d97706', borderColor: '#d97706' }}
              onClick={() => onDecide(node.callId, true)}
            >
              批准执行
            </Button>
            <Button danger disabled={submitting || busy} onClick={() => onDecide(node.callId, false)}>
              拒绝
            </Button>
            <span className="approval-tip">
              {submitting ? '正在提交审批结果…' : '写操作不会自动执行，需你确认后才会提交'}
            </span>
          </>
        )}

        {node.state === 'approved' && (
          <Tag color="green" icon={<SafetyCertificateFilled />}>
            已批准{node.note ? ` · ${node.note}` : ''}
          </Tag>
        )}
        {node.state === 'rejected' && <Tag color="red">已拒绝{node.note ? ` · ${node.note}` : ''}</Tag>}
        {node.state === 'failed' && <Tag color="volcano">审批提交失败</Tag>}
      </div>

      {node.result && (
        <div className="result-block approval-result">
          <div className="tcard-label">执行结果</div>
          <div className={`result-summary${node.result.ok ? '' : ' fail'}`}>{node.result.summary}</div>
          <div className="result-foot">
            <span className="mono dim">elapsed_ms: {node.result.elapsed_ms}</span>
            <button type="button" className="link-btn" onClick={() => setShowData((v) => !v)}>
              {showData ? '收起 data' : '展开 data'}
            </button>
          </div>
          {showData && <pre className="json-block">{toJson(node.result.data)}</pre>}
        </div>
      )}
    </div>
  )
}
