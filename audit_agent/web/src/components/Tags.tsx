import { Tag } from 'antd'

const SEVERITY_META: Record<string, { color: string; label: string }> = {
  high: { color: 'red', label: '高' },
  medium: { color: 'orange', label: '中' },
  low: { color: 'blue', label: '低' },
}

export function SeverityTag({ severity, label }: { severity?: string; label?: string }) {
  const meta = SEVERITY_META[severity ?? ''] ?? { color: 'default', label: severity ?? '-' }
  return (
    <Tag color={meta.color} style={{ marginInlineEnd: 0, fontWeight: 600 }}>
      {label || meta.label}
    </Tag>
  )
}

const DECISION_META: Record<string, { color: string; label: string }> = {
  pass: { color: 'green', label: '自动通过' },
  manual_review: { color: 'orange', label: '转人工复核' },
  reject: { color: 'red', label: '建议驳回' },
}

export function DecisionTag({ decision, label }: { decision?: string | null; label?: string }) {
  const meta = DECISION_META[decision ?? ''] ?? { color: 'default', label: decision ?? '-' }
  return <Tag color={meta.color} style={{ marginInlineEnd: 0, fontWeight: 600 }}>{label || meta.label}</Tag>
}
