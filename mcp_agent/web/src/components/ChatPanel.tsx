import { useEffect, useRef, useState } from 'react'
import { Button, Input, Tag } from 'antd'
import { SendOutlined } from '@ant-design/icons'
import type { AgentSession } from '../hooks/useAgentSession'
import type { ChatMessage } from '../types'

const EXAMPLES = [
  '我想请下周三的年假',
  '杭州住宿标准是多少',
  '帮我看看这张报销单：住宿 620 元一晚，杭州',
  '我还剩多少年假',
]

function PlannerBadge({ session }: { session: AgentSession }) {
  if (session.mode === 'detecting') {
    return <Tag className="planner-badge">探测中…</Tag>
  }
  const isLlm = session.health?.planner === 'llm'
  return (
    <span className="planner-badges">
      <Tag color={isLlm ? 'geekblue' : 'default'} className="planner-badge">
        {isLlm ? 'LLM 模式' : '离线模式'}
      </Tag>
      {session.mode === 'mock' && (
        <Tag color="gold" className="planner-badge">
          演示脚本
        </Tag>
      )}
    </span>
  )
}

function MessageBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === 'user'
  return (
    <div className={`msg-row ${isUser ? 'is-user' : 'is-assistant'}`}>
      <div className="msg-role">{isUser ? '你' : 'Agent'}</div>
      <div className="msg-bubble">{message.text}</div>
    </div>
  )
}

export default function ChatPanel({ session }: { session: AgentSession }) {
  const [draft, setDraft] = useState('')
  const scrollRef = useRef<HTMLDivElement>(null)
  const { messages, running, send } = session

  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages.length, running])

  const submit = () => {
    const text = draft.trim()
    if (!text || running) return
    setDraft('')
    send(text)
  }

  return (
    <div className="chat">
      <header className="pane-head">
        <div className="pane-title">
          对话
          <span className="pane-sub mono">chat</span>
        </div>
        <PlannerBadge session={session} />
      </header>

      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 ? (
          <div className="chat-intro">
            <div className="chat-intro-title">企业制度 MCP Agent</div>
            <p>
              我可以检索企业制度、核对单据标准，并在提交单据前请你确认。右侧会同步显示每一步推理与工具调用。
            </p>
          </div>
        ) : (
          messages.map((item) => <MessageBubble key={item.id} message={item} />)
        )}
        {running && (
          <div className="msg-row is-assistant">
            <div className="msg-role">Agent</div>
            <div className="msg-bubble is-typing">
              <span className="pulse-dot" /> 正在执行…
            </div>
          </div>
        )}
      </div>

      <div className="example-bar">
        {EXAMPLES.map((text) => (
          <button
            key={text}
            type="button"
            className="example-chip"
            disabled={running}
            onClick={() => {
              setDraft('')
              send(text)
            }}
          >
            {text}
          </button>
        ))}
      </div>

      <div className="composer">
        <Input.TextArea
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="描述你的问题，Enter 发送，Shift + Enter 换行"
          autoSize={{ minRows: 2, maxRows: 5 }}
          disabled={running}
          onPressEnter={(event) => {
            if (event.shiftKey) return
            event.preventDefault()
            submit()
          }}
        />
        <Button
          type="primary"
          icon={<SendOutlined />}
          loading={running}
          disabled={running || draft.trim().length === 0}
          onClick={submit}
        >
          发送
        </Button>
      </div>
    </div>
  )
}
