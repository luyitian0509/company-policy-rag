import type { AgentEvent } from '../types'

/**
 * /api/chat 是 POST + 流式返回，EventSource 用不了。
 * 这里手工按 `\n\n` 切块，每块去掉 `data: ` 前缀后 JSON.parse。
 */
export async function readSseStream(
  response: Response,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  if (!response.body) throw new Error('当前浏览器不支持流式响应（ReadableStream 不可用）')

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const consume = (chunk: string) => {
    const event = parseSseChunk(chunk)
    if (event) onEvent(event)
  }

  for (;;) {
    if (signal?.aborted) {
      await reader.cancel().catch(() => undefined)
      return
    }
    const { done, value } = await reader.read()
    if (done) break
    buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n')
    let index = buffer.indexOf('\n\n')
    while (index >= 0) {
      const chunk = buffer.slice(0, index)
      buffer = buffer.slice(index + 2)
      if (chunk.trim()) consume(chunk)
      index = buffer.indexOf('\n\n')
    }
  }

  buffer += decoder.decode()
  if (buffer.trim()) consume(buffer)
}

/** 单块 SSE 文本 → 事件对象；解析失败返回 null（忽略心跳/注释块） */
export function parseSseChunk(chunk: string): AgentEvent | null {
  const dataLines: string[] = []
  for (const rawLine of chunk.replace(/\r\n/g, '\n').split('\n')) {
    const line = rawLine.trimEnd()
    if (!line.startsWith('data:')) continue
    const rest = line.slice(5)
    dataLines.push(rest.startsWith(' ') ? rest.slice(1) : rest)
  }
  if (dataLines.length === 0) return null

  const raw = dataLines.join('\n').trim()
  if (!raw) return null

  try {
    const parsed = JSON.parse(raw) as AgentEvent
    if (parsed && typeof parsed === 'object' && typeof parsed.type === 'string') return parsed
    return null
  } catch {
    return null
  }
}
