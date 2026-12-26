import { Drawer, Empty, Table, Tag } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import type { ToolParamSpec, ToolSpec } from '../types'
import { KindTag } from './Tags'

interface Props {
  open: boolean
  tools: ToolSpec[]
  loading: boolean
  onClose: () => void
}

const PARAM_COLUMNS: ColumnsType<ToolParamSpec> = [
  {
    title: '参数',
    dataIndex: 'name',
    width: 150,
    render: (value: string) => <code className="mono">{value}</code>,
  },
  { title: '类型', dataIndex: 'type', width: 80, render: (value: string) => <span className="dim">{value}</span> },
  {
    title: '必填',
    dataIndex: 'required',
    width: 64,
    render: (value: boolean) =>
      value ? <Tag color="red">是</Tag> : <span className="dim">否</span>,
  },
  { title: '说明', dataIndex: 'description' },
]

export default function ToolsDrawer({ open, tools, loading, onClose }: Props) {
  return (
    <Drawer
      title={`可用工具（${tools.length}）`}
      placement="right"
      width={620}
      open={open}
      loading={loading}
      onClose={onClose}
    >
      {tools.length === 0 ? (
        <Empty description="暂无工具信息" />
      ) : (
        <div className="tool-list">
          {tools.map((tool) => (
            <div className="tool-item" key={tool.name}>
              <div className="tool-item-head">
                <code className="tool-item-name mono">{tool.name}</code>
                <KindTag kind={tool.kind} />
              </div>
              <div className="tool-item-desc">{tool.description}</div>
              <Table<ToolParamSpec>
                className="tool-param-table"
                columns={PARAM_COLUMNS}
                dataSource={tool.params}
                rowKey="name"
                size="small"
                pagination={false}
                locale={{ emptyText: '无参数' }}
              />
            </div>
          ))}
        </div>
      )}
    </Drawer>
  )
}
