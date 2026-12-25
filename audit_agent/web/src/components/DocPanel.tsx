import { Button, Card, Select, Space, Tag, Typography } from 'antd'
import { ThunderboltOutlined, FileTextOutlined } from '@ant-design/icons'
import type { SceneKey, SceneMeta } from '../types'

const { Text } = Typography

interface Props {
  scenes: SceneMeta[]
  scene: SceneKey
  text: string
  loading: boolean
  onSceneChange: (scene: SceneKey) => void
  onTextChange: (text: string) => void
  onLoadSample: () => void
  onRun: () => void
}

export default function DocPanel({
  scenes,
  scene,
  text,
  loading,
  onSceneChange,
  onTextChange,
  onLoadSample,
  onRun,
}: Props) {
  const current = scenes.find((s) => s.key === scene)

  return (
    <Card
      className="panel-sticky"
      title={
        <Space size={8}>
          <FileTextOutlined />
          <span>待审单据</span>
        </Space>
      }
      extra={
        <Button size="small" onClick={onLoadSample} disabled={loading}>
          载入样例
        </Button>
      }
      styles={{ body: { padding: 16 } }}
    >
      <Space direction="vertical" size={12} style={{ width: '100%' }}>
        <div>
          <Text type="secondary" style={{ fontSize: 12 }}>
            审核场景
          </Text>
          <Select
            style={{ width: '100%', marginTop: 6 }}
            value={scene}
            onChange={onSceneChange}
            options={scenes.map((s) => ({ value: s.key, label: s.label }))}
          />
          {current && (
            <Space size={6} style={{ marginTop: 8 }}>
              <Tag color="blue" style={{ marginInlineEnd: 0 }}>
                并行维度 {current.dimensions}
              </Tag>
              <Tag style={{ marginInlineEnd: 0 }}>规则由场景注册表装配</Tag>
            </Space>
          )}
        </div>

        <div className="doc-textarea">
          <Text type="secondary" style={{ fontSize: 12 }}>
            单据原文（支持键值对或口语化描述）
          </Text>
          <textarea
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            placeholder={'粘贴报销单 / 考勤说明 / IT 权限申请原文…'}
            spellCheck={false}
            style={{
              marginTop: 6,
              width: '100%',
              height: 340,
              padding: 12,
              borderRadius: 8,
              border: '1px solid #d9dee8',
              outline: 'none',
              resize: 'vertical',
              background: '#fbfcfe',
            }}
          />
        </div>

        <Button
          type="primary"
          size="large"
          block
          icon={<ThunderboltOutlined />}
          loading={loading}
          onClick={onRun}
          disabled={!text.trim()}
        >
          {loading ? '审核中…' : '开始审核'}
        </Button>

        <Text type="secondary" style={{ fontSize: 12, lineHeight: 1.7 }}>
          链路：调度 → 解析 → 检索 → 并行判定 → 裁决 → 人工复核（按需）→ 报告
        </Text>
      </Space>
    </Card>
  )
}
