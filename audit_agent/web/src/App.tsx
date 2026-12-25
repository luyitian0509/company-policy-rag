import { useCallback, useEffect, useState } from 'react'
import { App as AntdApp, Alert, Badge, Button, Card, Col, Empty, Row, Space, Tag, Tooltip, Typography } from 'antd'
import { HistoryOutlined, SettingOutlined } from '@ant-design/icons'
import { fetchSamples, streamAudit, streamResume } from './api'
import DocPanel from './components/DocPanel'
import DetailTabs from './components/DetailTabs'
import HistoryDrawer from './components/HistoryDrawer'
import ReviewDrawer from './components/ReviewDrawer'
import RunProgress from './components/RunProgress'
import SettingsModal from './components/SettingsModal'
import SummaryBar from './components/SummaryBar'
import { clearHistory, loadHistory, pushHistory, type HistoryRecord } from './history'
import type { AuditResult, SceneKey, SceneMeta, TraceItem } from './types'

const { Text } = Typography

const FALLBACK_SCENES: SceneMeta[] = [
  { key: 'expense', label: '费用报销合规审核', dimensions: 4 },
  { key: 'attendance', label: '考勤异常合规审核', dimensions: 3 },
  { key: 'it_spec', label: 'IT 权限与操作合规审核', dimensions: 2 },
]

export default function App() {
  const { message } = AntdApp.useApp()

  const [scenes, setScenes] = useState<SceneMeta[]>(FALLBACK_SCENES)
  const [samples, setSamples] = useState<Record<string, string>>({})
  const [scene, setScene] = useState<SceneKey>('expense')
  const [text, setText] = useState('')

  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState<TraceItem[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState<AuditResult | null>(null)
  const [error, setError] = useState('')

  const [drawerOpen, setDrawerOpen] = useState(false)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [records, setRecords] = useState<HistoryRecord[]>([])

  useEffect(() => {
    setRecords(loadHistory())
    fetchSamples()
      .then((data) => {
        setScenes(data.scenes)
        setSamples(data.samples)
        setText(data.samples.expense ?? '')
      })
      .catch(() => {
        message.warning('未能连接后端服务，请确认 127.0.0.1:8017 已启动')
      })
  }, [message])

  const handleSceneChange = (next: SceneKey) => {
    setScene(next)
    const currentSample = samples[scene]
    if (!text.trim() || (currentSample && text.trim() === currentSample.trim())) {
      setText(samples[next] ?? '')
    }
  }

  const handleRun = async () => {
    setRunning(true)
    setProgress([])
    setResult(null)
    setError('')
    try {
      await streamAudit(scene, text, {
        onNode: (item) => setProgress((prev) => [...prev, item]),
        onDone: (data) => {
          setResult(data)
          setRecords(pushHistory(data))
          if (data.status === 'interrupted') setDrawerOpen(true)
        },
        onError: (msg) => {
          setError(msg)
          message.error('审核失败')
        },
      })
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e)
      setError(msg)
      message.error('审核请求失败')
    } finally {
      setRunning(false)
    }
  }

  const handleResume = useCallback(
    async (decision: string, reviewer: string, comment: string) => {
      if (!result) return
      setSubmitting(true)
      try {
        await streamResume(
          { threadId: result.thread_id, finalDecision: decision, reviewer, comment },
          {
            onNode: (item) => setProgress((prev) => [...prev, item]),
            onDone: (data) => {
              setResult(data)
              setRecords(pushHistory(data))
              setDrawerOpen(false)
              message.success('复核结论已提交，报告已更新')
            },
            onError: (msg) => message.error('复核失败：' + msg),
          },
        )
      } catch (e) {
        message.error('提交复核失败：' + (e instanceof Error ? e.message : String(e)))
      } finally {
        setSubmitting(false)
      }
    },
    [result, message],
  )

  const handleSelectHistory = (record: HistoryRecord) => {
    setResult(record.result)
    setDrawerOpen(false)
    setHistoryOpen(false)
  }

  const handleClearHistory = () => {
    clearHistory()
    setRecords([])
    message.success('历史记录已清空')
  }

  return (
    <div>
      <header className="app-header">
        <div className="app-brand">
          <div className="app-logo">审</div>
          <div>
            <div className="app-title">合规审核多 Agent 平台</div>
            <div className="app-subtitle">规则主导判定 · 多维度并行 · 高风险人工复核 · 结论可追溯</div>
          </div>
        </div>
        <Space size={8} wrap>
          <Tag color="blue" style={{ marginInlineEnd: 0 }}>
            LangGraph 编排
          </Tag>
          <Tag color="geekblue" style={{ marginInlineEnd: 0 }}>
            规则引擎
          </Tag>
          {result && (
            <Tag className="mono" style={{ marginInlineEnd: 0 }}>
              thread {result.thread_id}
            </Tag>
          )}
          <Tooltip title="审核历史">
            <Badge count={records.length} size="small" offset={[-2, 4]}>
              <Button icon={<HistoryOutlined />} onClick={() => setHistoryOpen(true)} />
            </Badge>
          </Tooltip>
          <Tooltip title="访问设置">
            <Button icon={<SettingOutlined />} onClick={() => setSettingsOpen(true)} />
          </Tooltip>
        </Space>
      </header>

      <main className="app-main">
        {error && (
          <Alert
            type="error"
            showIcon
            closable
            style={{ marginBottom: 16 }}
            message="请求失败"
            description={error}
            onClose={() => setError('')}
          />
        )}

        <Row gutter={[20, 20]}>
          <Col xs={24} lg={8}>
            <DocPanel
              scenes={scenes}
              scene={scene}
              text={text}
              loading={running}
              onSceneChange={handleSceneChange}
              onTextChange={setText}
              onLoadSample={() => setText(samples[scene] ?? '')}
              onRun={handleRun}
            />
          </Col>

          <Col xs={24} lg={16}>
            {running && <RunProgress items={progress} active />}

            {!running && !result && (
              <Card>
                <Empty
                  style={{ padding: '90px 0' }}
                  description={
                    <span>
                      左侧选择场景、载入样例后点击「开始审核」
                      <br />
                      <Text type="secondary" style={{ fontSize: 12 }}>
                        执行过程中右侧会实时显示节点进度，高风险单据自动弹出人工复核
                      </Text>
                    </span>
                  }
                />
              </Card>
            )}

            {!running && result && (
              <Space direction="vertical" size={16} style={{ width: '100%' }}>
                <SummaryBar result={result} />
                <DetailTabs result={result} />
              </Space>
            )}
          </Col>
        </Row>
      </main>

      <ReviewDrawer
        open={drawerOpen}
        request={result?.review_request ?? null}
        submitting={submitting}
        onClose={() => setDrawerOpen(false)}
        onSubmit={handleResume}
      />

      <HistoryDrawer
        open={historyOpen}
        records={records}
        onClose={() => setHistoryOpen(false)}
        onSelect={handleSelectHistory}
        onClear={handleClearHistory}
      />

      <SettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  )
}
