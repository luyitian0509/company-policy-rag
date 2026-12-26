import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { App } from 'antd'
import type {
  AgentEvent,
  ApprovalNode,
  ChatMessage,
  HealthResponse,
  RunMode,
  TimelineNode,
  ToolKind,
  ToolSpec,
  TraceSummary,
} from '../types'
import { fetchHealth, fetchTools, postApprove, postChat, postReset } from '../api/client'
import { MOCK_TOOLS } from '../api/mockData'
import { runMockApproval, runMockChat, sleep } from '../api/mock'
import { applyEvent, summarizeTrace, updateApproval } from '../lib/events'

const WRITE_PREFIXES = ['submit_', 'escalate_', 'create_', 'update_', 'delete_', 'approve_']

let msgSeq = 0
const newMessageId = () => `m-${++msgSeq}`
const newSessionId = () => `sess-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}

export interface AgentSession {
  mode: RunMode
  modeNote: string
  health: HealthResponse | null
  tools: ToolSpec[]
  nodes: TimelineNode[]
  messages: ChatMessage[]
  running: boolean
  approvalBusy: string | null
  summary: TraceSummary
  sessionId: string
  kindOf: (name: string) => ToolKind
  send: (text: string) => void
  approve: (callId: string, approved: boolean, note?: string) => void
  reset: () => void
}

export function useAgentSession(): AgentSession {
  const { message } = App.useApp()
  const [mode, setMode] = useState<RunMode>('detecting')
  const [modeNote, setModeNote] = useState('正在探测后端 /api/health…')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [tools, setTools] = useState<ToolSpec[]>([])
  const [nodes, setNodes] = useState<TimelineNode[]>([])
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [running, setRunning] = useState(false)
  const [runStartedAt, setRunStartedAt] = useState<number | null>(null)
  const [approvalBusy, setApprovalBusy] = useState<string | null>(null)
  const [sessionId, setSessionId] = useState(newSessionId)

  const modeRef = useRef<RunMode>('detecting')
  const runningRef = useRef(false)
  const approvalRef = useRef<string | null>(null)
  const nodesRef = useRef<TimelineNode[]>([])
  const abortRef = useRef<AbortController | null>(null)
  const approvalAbortRef = useRef<AbortController | null>(null)
  /** 会话轮次：重置后自增，用来丢弃上一轮迟到的流式事件 */
  const epochRef = useRef(0)

  useEffect(() => {
    nodesRef.current = nodes
  }, [nodes])

  /** 探测后端：/api/health 失败即进入 mock 模式 */
  useEffect(() => {
    let alive = true
    const controller = new AbortController()

    const bootstrap = async () => {
      try {
        const healthData = await fetchHealth(controller.signal)
        if (!alive) return
        setHealth(healthData)
        setMode('live')
        modeRef.current = 'live'
        setModeNote('已连接后端 /api/health')
        try {
          const toolData = await fetchTools(controller.signal)
          if (alive) setTools(toolData.tools)
        } catch {
          if (alive) setTools(MOCK_TOOLS)
        }
      } catch (error) {
        if (!alive) return
        setHealth({ ok: true, planner: 'offline' })
        setMode('mock')
        modeRef.current = 'mock'
        setModeNote(`后端不可用，已启用内置演示脚本（${errorText(error)}）`)
        setTools(MOCK_TOOLS)
      }
    }

    void bootstrap()
    return () => {
      alive = false
      controller.abort()
    }
  }, [])

  const pushEvent = useCallback((event: AgentEvent) => {
    setNodes((prev) => applyEvent(prev, event))
    if (event.type === 'final') {
      setMessages((prev) => [
        ...prev,
        { id: newMessageId(), role: 'assistant', text: event.text, at: Date.now() },
      ])
    }
    if (event.type === 'error') {
      setMessages((prev) => [
        ...prev,
        {
          id: newMessageId(),
          role: 'assistant',
          text: `执行出错：${event.message}`,
          at: Date.now(),
        },
      ])
    }
  }, [])

  const send = useCallback(
    async (raw: string) => {
      const text = raw.trim()
      if (!text || runningRef.current) return

      runningRef.current = true
      setRunning(true)
      setRunStartedAt(Date.now())
      setMessages((prev) => [
        ...prev,
        { id: newMessageId(), role: 'user', text, at: Date.now() },
      ])

      const controller = new AbortController()
      abortRef.current = controller
      const epoch = epochRef.current
      let received = false
      const handle = (event: AgentEvent) => {
        if (epochRef.current !== epoch) return
        received = true
        pushEvent(event)
      }

      try {
        if (modeRef.current === 'mock') {
          await runMockChat(text, handle, controller.signal)
        } else {
          try {
            await postChat(
              { session_id: sessionId, message: text },
              handle,
              controller.signal,
            )
          } catch (error) {
            if (controller.signal.aborted) return
            if (received) throw error
            // /api/chat 不可用：自动降级到 mock 并重放本轮对话
            modeRef.current = 'mock'
            setMode('mock')
            setModeNote(`/api/chat 请求失败，已切换到内置演示脚本（${errorText(error)}）`)
            setHealth((prev) => prev ?? { ok: true, planner: 'offline' })
            setTools((prev) => (prev.length > 0 ? prev : MOCK_TOOLS))
            await runMockChat(text, handle, controller.signal)
          }
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          const detail = errorText(error)
          pushEvent({ type: 'error', message: detail })
          message.error(detail)
        }
      } finally {
        abortRef.current = null
        runningRef.current = false
        setRunning(false)
      }
    },
    [message, pushEvent, sessionId],
  )

  const approve = useCallback(
    async (callId: string, approved: boolean, note?: string) => {
      if (approvalRef.current) return
      const target = nodesRef.current.find(
        (node): node is ApprovalNode => node.kind === 'approval' && node.callId === callId,
      )
      if (!target) return

      const finalNote = note ?? (approved ? '同意' : '拒绝')
      const epoch = epochRef.current
      const controller = new AbortController()
      approvalAbortRef.current = controller
      const emit = (event: AgentEvent) => {
        if (epochRef.current !== epoch) return
        pushEvent(event)
      }
      approvalRef.current = callId
      setApprovalBusy(callId)
      setNodes((prev) => updateApproval(prev, callId, { state: 'submitting' }))

      try {
        if (modeRef.current === 'live') {
          await postApprove({
            session_id: sessionId,
            call_id: callId,
            approved,
            note: finalNote,
          })
          if (epochRef.current !== epoch) return
          setNodes((prev) =>
            updateApproval(prev, callId, {
              state: approved ? 'approved' : 'rejected',
              note: finalNote,
            }),
          )
          message.success(approved ? '已批准执行' : '已拒绝该写操作')
        } else {
          await sleep(420, controller.signal)
          if (epochRef.current !== epoch) return
          setNodes((prev) =>
            updateApproval(prev, callId, {
              state: approved ? 'approved' : 'rejected',
              note: finalNote,
            }),
          )
          await runMockApproval(
            {
              callId,
              toolName: target.name,
              preview: target.preview,
              approved,
            },
            emit,
            controller.signal,
          )
          if (epochRef.current !== epoch) return
          message.success(approved ? '已批准执行（演示）' : '已拒绝该写操作（演示）')
        }
      } catch (error) {
        if (controller.signal.aborted || epochRef.current !== epoch) return
        setNodes((prev) =>
          updateApproval(prev, callId, { state: 'failed', note: finalNote }),
        )
        message.error(`审批提交失败：${errorText(error)}`)
      } finally {
        approvalAbortRef.current = null
        approvalRef.current = null
        setApprovalBusy(null)
      }
    },
    [message, pushEvent, sessionId],
  )

  const reset = useCallback(async () => {
    epochRef.current += 1
    abortRef.current?.abort()
    approvalAbortRef.current?.abort()
    try {
      if (modeRef.current === 'live') {
        await postReset({ session_id: sessionId })
      }
    } catch (error) {
      message.warning(`后端会话重置失败：${errorText(error)}（本地已清空）`)
    }
    setNodes([])
    setMessages([])
    setRunStartedAt(null)
    setSessionId(newSessionId())
    message.success('会话已重置')
  }, [message, sessionId])

  const kindOf = useCallback(
    (name: string): ToolKind => {
      const found = tools.find((tool) => tool.name === name)
      if (found) return found.kind
      return WRITE_PREFIXES.some((prefix) => name.startsWith(prefix)) ? 'write' : 'read'
    },
    [tools],
  )

  const summary = useMemo(() => summarizeTrace(nodes, kindOf, runStartedAt), [nodes, kindOf, runStartedAt])

  return {
    mode,
    modeNote,
    health,
    tools,
    nodes,
    messages,
    running,
    approvalBusy,
    summary,
    sessionId,
    kindOf,
    send: (text: string) => void send(text),
    approve: (callId: string, approved: boolean, note?: string) =>
      void approve(callId, approved, note),
    reset: () => void reset(),
  }
}
