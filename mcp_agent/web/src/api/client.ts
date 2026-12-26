import type {
  AgentEvent,
  ApproveRequest,
  ChatRequest,
  HealthResponse,
  OkResponse,
  ResetRequest,
  ToolsResponse,
} from '../types'
import { readSseStream } from './sse'

/** 默认空字符串：开发环境走 Vite proxy（/api → 127.0.0.1:8018） */
export const API_BASE = ((import.meta.env.VITE_API_BASE as string | undefined) ?? '').replace(
  /\/$/,
  '',
)

function url(path: string): string {
  return `${API_BASE}${path}`
}

async function readError(response: Response): Promise<string> {
  const text = await response.text().catch(() => '')
  const trimmed = text.trim()
  return `${response.status} ${response.statusText}${trimmed ? ' · ' + trimmed.slice(0, 200) : ''}`
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url(path), { method: 'GET', signal })
  if (!response.ok) throw new Error(await readError(response))
  return (await response.json()) as T
}

async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) throw new Error(await readError(response))
  return (await response.json()) as T
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return getJson<HealthResponse>('/api/health', signal)
}

export function fetchTools(signal?: AbortSignal): Promise<ToolsResponse> {
  return getJson<ToolsResponse>('/api/tools', signal)
}

export async function postChat(
  body: ChatRequest,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(url('/api/chat'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) throw new Error(await readError(response))
  await readSseStream(response, onEvent, signal)
}

export function postApprove(body: ApproveRequest, signal?: AbortSignal): Promise<OkResponse> {
  return postJson<OkResponse>('/api/approve', body, signal)
}

export function postReset(body: ResetRequest, signal?: AbortSignal): Promise<OkResponse> {
  return postJson<OkResponse>('/api/reset', body, signal)
}
