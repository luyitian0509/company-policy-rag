import { Card, Space, Spin, Steps, Tag, Timeline, Typography } from 'antd'
import type { TraceItem } from '../types'

const { Text } = Typography

const STAGES = [
  { key: 'supervisor_router', title: '调度' },
  { key: 'parse_document', title: '解析' },
  { key: 'retrieve_clauses', title: '检索' },
  { key: 'judge', title: '并行判定' },
  { key: 'assess_and_decide', title: '裁决' },
  { key: 'human_review', title: '人工复核' },
  { key: 'generate_report', title: '报告' },
]

function stageIndex(node: string): number {
  if (node.startsWith('judge_')) return 3
  const idx = STAGES.findIndex((s) => s.key === node)
  return idx
}

interface Props {
  items: TraceItem[]
  active: boolean
}

export default function RunProgress({ items, active }: Props) {
  const maxIdx = items.reduce((acc, item) => Math.max(acc, stageIndex(item.node)), -1)
  const running = Math.min(maxIdx + 1, STAGES.length - 1)

  const stepItems = STAGES.map((stage, idx) => {
    let status: 'wait' | 'process' | 'finish' = 'wait'
    if (idx <= maxIdx) status = 'finish'
    else if (active && idx === running) status = 'process'
    return { title: stage.title, status }
  })

  return (
    <Card styles={{ body: { padding: 20 } }}>
      <Space direction="vertical" size={18} style={{ width: '100%' }}>
        <Space size={10}>
          <Spin size="small" />
          <Text strong>正在审核…</Text>
          <Text type="secondary" style={{ fontSize: 12 }}>
            节点完成后实时推送，无需等待整单结束
          </Text>
        </Space>

        <Steps size="small" labelPlacement="vertical" items={stepItems} />

        <Timeline
          style={{ paddingTop: 4 }}
          items={items.map((item, idx) => ({
            key: `${item.node}-${idx}`,
            color: item.node.startsWith('judge_') ? 'blue' : item.node.includes('review') ? 'orange' : 'gray',
            children: (
              <div>
                <Space size={8}>
                  <Text strong style={{ fontSize: 13 }}>{item.agent || item.node}</Text>
                  <span className="mono" style={{ color: '#8a94a6' }}>{item.node}</span>
                  {item.elapsed_ms > 0 && <Tag style={{ marginInlineEnd: 0 }}>{item.elapsed_ms} ms</Tag>}
                </Space>
                {item.detail && (
                  <div style={{ color: '#4a5160', fontSize: 12.5, marginTop: 2 }}>{item.detail}</div>
                )}
              </div>
            ),
          }))}
        />
      </Space>
    </Card>
  )
}
