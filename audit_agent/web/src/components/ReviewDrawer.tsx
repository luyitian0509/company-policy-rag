import { useState } from 'react'
import { Alert, Button, Descriptions, Drawer, Input, Radio, Space, Table, Typography } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import type { ReviewRequest, ReviewViolation } from '../types'
import { SeverityTag } from './Tags'

const { Text } = Typography

const columns: ColumnsType<ReviewViolation> = [
  {
    title: '严重度',
    dataIndex: 'severity',
    width: 76,
    render: (v: string) => <SeverityTag severity={v} />,
  },
  {
    title: '规则',
    dataIndex: 'rule_id',
    width: 118,
    render: (v: string) => <span className="mono">{v}</span>,
  },
  {
    title: '违规项',
    dataIndex: 'title',
    render: (_, row) => (
      <div>
        <div style={{ fontWeight: 600 }}>{row.title}</div>
        <div style={{ color: '#6b7384', fontSize: 12.5, marginTop: 2, lineHeight: 1.7 }}>{row.detail}</div>
      </div>
    ),
  },
  {
    title: '依据',
    dataIndex: 'basis',
    width: 200,
    render: (v: string) => <span style={{ fontSize: 12.5, color: '#4a5160' }}>{v}</span>,
  },
]

interface Props {
  open: boolean
  request: ReviewRequest | null
  submitting: boolean
  onClose: () => void
  onSubmit: (decision: string, reviewer: string, comment: string) => void
}

export default function ReviewDrawer({ open, request, submitting, onClose, onSubmit }: Props) {
  const [decision, setDecision] = useState<string>('reject')
  const [reviewer, setReviewer] = useState('')
  const [comment, setComment] = useState('')

  if (!request) return null

  return (
    <Drawer
      title="人工复核"
      width={760}
      open={open}
      onClose={onClose}
      maskClosable={false}
      destroyOnClose={false}
      footer={
        <Space style={{ display: 'flex', justifyContent: 'flex-end' }}>
          <Button onClick={onClose}>暂不处理</Button>
          <Button type="primary" loading={submitting} onClick={() => onSubmit(decision, reviewer, comment)}>
            提交复核结论
          </Button>
        </Space>
      }
    >
      <Space direction="vertical" size={16} style={{ width: '100%' }}>
        <Alert
          type={request.risk_level === 'high' ? 'error' : 'warning'}
          showIcon
          message={`系统建议：${request.system_decision_label}（风险分 ${request.risk_score}）`}
          description={`单号 ${request.doc_no} · 场景 ${request.scene_label} · 命中 ${request.violations.length} 条违规`}
        />

        <Descriptions
          size="small"
          column={3}
          items={[
            { key: 'doc', label: '单号', children: request.doc_no },
            { key: 'level', label: '风险等级', children: <SeverityTag severity={request.risk_level} label={request.risk_level_label} /> },
            { key: 'count', label: '违规条数', children: request.violations.length },
          ]}
        />

        <Table
          rowKey="rule_id"
          size="small"
          pagination={false}
          columns={columns}
          dataSource={request.violations}
          scroll={{ y: 300 }}
        />

        <div>
          <Text type="secondary" style={{ fontSize: 12 }}>你的决定</Text>
          <Radio.Group
            style={{ display: 'block', marginTop: 8 }}
            value={decision}
            onChange={(e) => setDecision(e.target.value)}
          >
            <Radio.Button value="pass">通过</Radio.Button>
            <Radio.Button value="manual_review">转人工</Radio.Button>
            <Radio.Button value="reject">驳回</Radio.Button>
          </Radio.Group>
        </div>

        <div>
          <Text type="secondary" style={{ fontSize: 12 }}>复核人</Text>
          <Input
            style={{ marginTop: 6 }}
            placeholder="填写复核人姓名"
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
          />
        </div>

        <div>
          <Text type="secondary" style={{ fontSize: 12 }}>复核意见</Text>
          <Input.TextArea
            style={{ marginTop: 6 }}
            rows={3}
            placeholder="说明你改判或确认的理由（会写进报告）"
            value={comment}
            onChange={(e) => setComment(e.target.value)}
          />
        </div>
      </Space>
    </Drawer>
  )
}
