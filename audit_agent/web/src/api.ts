import type { AuditResult, SamplesResponse, SceneKey, TraceItem } from './types'

const BASE = ''

export function getApiKey(): string {
  return localStorage.getItem('audit_api_key') ?? ''
}

export function setApiKey(key: string) {
  if (key.trim()) {
    localStorage.setItem('audit_api_key', key.trim())
  } else {
    localStorage.removeItem('audit_api_key')
  }
}

function headers(): Record<string, string> {
  const h: Record<string, string> = { 'Content-Type': 'application/json' }
  const key = getApiKey()
  if (key) h['X-API-Key'] = key
  return h
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + url, { headers: headers(), ...init })
  if (!res.ok) {
    const text = await res.text().catch(() => '')
    throw new Error(`${res.status} ${res.statusText}${text ? ' · ' + text.slice(0, 200) : ''}`)
  }
  return (await res.json()) as T
}

export function fetchSamples(): Promise<SamplesResponse> {
  return request<SamplesResponse>('/api/samples')
}

export function runAudit(scene: SceneKey, documentText: string): Promise<AuditResult> {
  return request<AuditResult>('/api/audit', {
    method: 'POST',
    body: JSON.stringify({ scene, document_text: documentText }),
  })
}

export function resumeAudit(params: {
  threadId: string
  finalDecision: string
  reviewer: string
  comment: string
}): Promise<AuditResult> {
  return request<AuditResult>('/api/resume', {
    method: 'POST',
    body: JSON.stringify({
      thread_id: params.threadId,
      final_decision: params.finalDecision,
      reviewer: params.reviewer,
      comment: params.comment,
    }),
  })
}

export interface StreamHandlers {
  onStart?: (data: { thread_id: string; scene: string }) => void
  onNode?: (item: TraceItem) => void
  onDone?: (result: AuditResult) => void
  onError?: (message: string) => void
}

function dispatch(chunk: string, handlers: StreamHandlers) {
  let event = 'message'
  const dataLines: string[] = []
  for (const line of chunk.split('\n')) {
    if (line.startsWith('event: ')) event = line.slice(7).trim()
    else if (line.startsWith('data: ')) dataLines.push(line.slice(6))
  }
  if (dataLines.length === 0) return
  let payload: any
  try {
    payload = JSON.parse(dataLines.join('\n'))
  } catch {
    return
  }
  if (event === 'start') handlers.onStart?.(payload)
  else if (event === 'node') handlers.onNode?.(payload as TraceItem)
  else if (event === 'done') handlers.onDone?.(payload as AuditResult)
  else if (event === 'error') handlers.onError?.(payload.message ?? '未知错误')
}

async function stream(url: string, body: unknown, handlers: StreamHandlers): Promise<void> {
  const res = await fetch(BASE + url, {
    method: 'POST',
    headers: headers(),
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const text = await res.text().catch(() => '')
    throw new Error(`${res.status} ${res.statusText}${text ? ' · ' + text.slice(0, 200) : ''}`)
  }
  if (!res.body) throw new Error('当前浏览器不支持流式响应')

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      if (part.trim()) dispatch(part, handlers)
    }
  }
  if (buffer.trim()) dispatch(buffer, handlers)
}

export function streamAudit(scene: SceneKey, documentText: string, handlers: StreamHandlers) {
  return stream('/api/audit/stream', { scene, document_text: documentText }, handlers)
}

export function streamResume(
  params: { threadId: string; finalDecision: string; reviewer: string; comment: string },
  handlers: StreamHandlers,
) {
  return stream(
    '/api/resume/stream',
    {
      thread_id: params.threadId,
      final_decision: params.finalDecision,
      reviewer: params.reviewer,
      comment: params.comment,
    },
    handlers,
  )
}
