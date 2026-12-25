import { Button, Card, Descriptions, Space, Table, Tabs, Tag, Timeline, Typography, message } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import type { AuditResult, Clause, TraceItem, Violation } from '../types'
import { SeverityTag } from './Tags'

const { Text, Paragraph } = Typography

const FIELD_LABELS: Record<string, string> = {
  doc_no: '单据编号',
  employee: '员工 / 申请人',
  department: '所属部门',
  category: '费用类型',
  occur_date: '费用发生日期',
  submit_date: '提交日期',
  description: '费用明细',
  amount: '报销金额（元）',
  city: '出差城市',
  invoice_title: '发票抬头',
  invoice_tax_no: '发票税号',
  invoice_type: '发票类型',
  pdf_original: 'PDF 原件',
  approvals_text: '审批记录',
  pre_trip_approval: '出差申请',
  over_limit_approval: '超标审批',
  month: '考勤月份',
  late_total_minutes: '迟到累计（分钟）',
  late_max_minutes: '单次最长迟到',
  missing_punch_count: '忘打卡次数',
  leave_type: '请假类型',
  leave_days: '请假天数',
  leave_approver: '请假审批人',
  overtime_hours: '月加班小时',
  system: '申请系统',
  password: '密码',
  password_age_days: '密码已使用天数',
  software: '安装软件',
  external_storage: '外接存储',
  transfer_channel: '文件传输渠道',
  prod_operation: '生产环境操作',
  prod_change_approval: '生产变更审批',
  license: '开源协议',
}

function formatValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return '-'
  if (typeof value === 'boolean') return value ? '是' : '否'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

const SEVERITY_WEIGHT: Record<string, number> = { high: 3, medium: 2, low: 1 }

const violationColumns: ColumnsType<Violation> = [
  {
    title: '严重度',
    dataIndex: 'severity',
    width: 92,
    filters: [
      { text: '高', value: 'high' },
      { text: '中', value: 'medium' },
      { text: '低', value: 'low' },
    ],
    onFilter: (value, row) => row.severity === value,
    sorter: (a, b) => (SEVERITY_WEIGHT[a.severity] ?? 0) - (SEVERITY_WEIGHT[b.severity] ?? 0),
    defaultSortOrder: 'descend',
    render: (_, row) => <SeverityTag severity={row.severity} label={row.severity_label} />,
  },
  {
    title: '规则编号',
    dataIndex: 'rule_id',
    width: 128,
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
    title: '制度依据',
    dataIndex: 'basis',
    width: 230,
    render: (v: string) => <span style={{ fontSize: 12.5, color: '#4a5160' }}>{v}</span>,
  },
]

const clauseColumns: ColumnsType<Clause> = [
  {
    title: '条款',
    dataIndex: 'clause_id',
    width: 90,
    render: (v: string) => <span className="mono">{v}</span>,
  },
  {
    title: '标题',
    dataIndex: 'heading',
    width: 150,
    render: (_, row) => (
      <div>
        <div style={{ fontWeight: 600 }}>{row.heading}</div>
        <div style={{ color: '#8a94a6', fontSize: 12 }}>{row.chapter}</div>
      </div>
    ),
  },
  {
    title: '正文片段',
    dataIndex: 'text',
    render: (v: string) => (
      <Paragraph className="clause-text" ellipsis={{ rows: 2, expandable: true, symbol: '展开' }} style={{ marginBottom: 0 }}>
        {v}
      </Paragraph>
    ),
  },
  {
    title: '得分',
    dataIndex: 'score',
    width: 76,
    render: (v: number) => <span className="mono">{Number(v).toFixed(2)}</span>,
  },
  {
    title: '引擎',
    dataIndex: 'engine',
    width: 110,
    render: (v: string) => <Tag style={{ marginInlineEnd: 0 }}>{v}</Tag>,
  },
]

export default function DetailTabs({ result }: { result: AuditResult }) {
  const fieldItems = Object.entries(result.document_fields).map(([key, value]) => ({
    key,
    label: FIELD_LABELS[key] ?? key,
    children: formatValue(value),
  }))

  const pendingReview = result.status === 'interrupted'
  const reportText =
    result.report ||
    (pendingReview
      ? '本次单据已转人工复核，报告将在提交复核结论后生成。'
      : '（本次未生成报告）')
  const hasReport = Boolean(result.report)

  const copyReport = async () => {
    try {
      await navigator.clipboard.writeText(reportText)
      message.success('报告已复制')
    } catch {
      message.error('复制失败，请手动选择文本')
    }
  }

  const downloadReport = () => {
    const docNo = String(result.document_fields?.doc_no ?? result.thread_id)
    const blob = new Blob([reportText], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${docNo}-审核报告.md`
    link.click()
    URL.revokeObjectURL(url)
    message.success('报告已下载')
  }

  const traceColor = (item: TraceItem) => {
    if (item.node.includes('review')) return 'orange'
    if (item.node.includes('judge')) return 'blue'
    return 'gray'
  }

  const items = [
    {
      key: 'violations',
      label: `违规明细 (${result.violations.length})`,
      children: (
        <Table
          rowKey={(row) => `${row.rule_id}-${row.title}`}
          size="small"
          pagination={false}
          columns={violationColumns}
          dataSource={result.violations}
          locale={{ emptyText: '未发现违规项' }}
          expandable={{
            expandedRowRender: (row) => (
              <Space direction="vertical" size={6} style={{ padding: '4px 8px' }}>
                <div>
                  <Text type="secondary" style={{ fontSize: 12 }}>命中证据：</Text>
                  <span className="mono">{row.evidence || '-'}</span>
                </div>
                <div>
                  <Text type="secondary" style={{ fontSize: 12 }}>整改建议：</Text>
                  <span style={{ fontSize: 12.5 }}>{row.suggest || '-'}</span>
                </div>
                <div>
                  <Text type="secondary" style={{ fontSize: 12 }}>维度和来源：</Text>
                  <Tag style={{ marginInlineEnd: 6 }}>{row.dimension_label}</Tag>
                  <Tag style={{ marginInlineEnd: 0 }}>{row.source}</Tag>
                </div>
              </Space>
            ),
          }}
        />
      ),
    },
    {
      key: 'clauses',
      label: `条款依据 (${result.clauses.length})`,
      children: (
        <Table
          rowKey={(row) => `${row.source_file}-${row.clause_id}`}
          size="small"
          pagination={false}
          columns={clauseColumns}
          dataSource={result.clauses}
          locale={{ emptyText: '未召回条款' }}
        />
      ),
    },
    {
      key: 'fields',
      label: `解析字段 (${fieldItems.length})`,
      children: (
        <Space direction="vertical" size={12} style={{ width: '100%' }}>
          {result.missing_fields.length > 0 && (
            <div>
              <Text type="secondary" style={{ fontSize: 12 }}>缺失必填字段：</Text>
              {result.missing_fields.map((f) => (
                <Tag key={f} color="red" style={{ marginInlineEnd: 6 }}>
                  {FIELD_LABELS[f] ?? f}
                </Tag>
              ))}
            </div>
          )}
          <Descriptions bordered size="small" column={2} items={fieldItems} />
        </Space>
      ),
    },
    {
      key: 'trace',
      label: `执行轨迹 (${result.trace.length})`,
      children: (
        <Timeline
          style={{ paddingTop: 8 }}
          items={result.trace.map((item, idx) => ({
            key: idx,
            color: traceColor(item),
            children: (
              <div>
                <Space size={8}>
                  <Text strong>{item.agent || item.node}</Text>
                  <span className="mono" style={{ color: '#8a94a6' }}>{item.node}</span>
                  {item.elapsed_ms > 0 && (
                    <Tag style={{ marginInlineEnd: 0 }}>{item.elapsed_ms} ms</Tag>
                  )}
                </Space>
                <div style={{ color: '#4a5160', fontSize: 12.5, marginTop: 4 }}>{item.detail}</div>
                {item.note && (
                  <div style={{ color: '#8a94a6', fontSize: 12, marginTop: 2 }}>{item.note}</div>
                )}
              </div>
            ),
          }))}
        />
      ),
    },
    {
      key: 'report',
      label: '审核报告',
      children: (
        <Card
          size="small"
          extra={
            <Space size={8}>
              <Button size="small" onClick={copyReport} disabled={!hasReport}>
                复制报告
              </Button>
              <Button size="small" type="primary" onClick={downloadReport} disabled={!hasReport}>
                下载 .md
              </Button>
            </Space>
          }
        >
          <pre className="report-body">{reportText}</pre>
        </Card>
      ),
    },
  ]

  return <Card styles={{ body: { paddingTop: 8 } }}><Tabs items={items} /></Card>
}
