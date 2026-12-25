import { Button, Drawer, Empty, List, Popconfirm, Space, Tag, Typography } from 'antd'
import type { HistoryRecord } from '../history'
import { DecisionTag } from './Tags'

const { Text } = Typography

interface Props {
  open: boolean
  records: HistoryRecord[]
  onClose: () => void
  onSelect: (record: HistoryRecord) => void
  onClear: () => void
}

export default function HistoryDrawer({ open, records, onClose, onSelect, onClear }: Props) {
  return (
    <Drawer
      title={`审核历史（${records.length}）`}
      width={420}
      open={open}
      onClose={onClose}
      extra={
        <Popconfirm title="清空全部历史记录？" onConfirm={onClear} okText="清空" cancelText="取消">
          <Button size="small" danger disabled={records.length === 0}>
            清空
          </Button>
        </Popconfirm>
      }
    >
      {records.length === 0 ? (
        <Empty description="本次会话还没有审核记录" style={{ paddingTop: 60 }} />
      ) : (
        <List
          dataSource={records}
          renderItem={(record) => (
            <List.Item
              key={record.threadId}
              style={{ cursor: 'pointer' }}
              onClick={() => onSelect(record)}
              actions={[
                <Tag key="score" color={record.score && record.score >= 60 ? 'red' : 'default'}>
                  {record.score ?? '-'} 分
                </Tag>,
              ]}
            >
              <List.Item.Meta
                title={
                  <Space size={8}>
                    <span>{record.sceneLabel}</span>
                    <DecisionTag decision={record.decision} label={record.decisionLabel} />
                  </Space>
                }
                description={
                  <div>
                    <div style={{ fontSize: 12 }}>{record.docNo}</div>
                    <Text type="secondary" style={{ fontSize: 12 }}>
                      {record.time} · {record.threadId}
                    </Text>
                  </div>
                }
              />
            </List.Item>
          )}
        />
      )}
    </Drawer>
  )
}
