import type { AgentEvent } from '../types'
import { buildMockApprovalEvents, buildMockScript } from './mockData'
import type { MockStep } from './mockData'

/** 可被 abort 打断的 sleep（按 40ms 轮询） */
export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const start = Date.now()
    const timer = window.setInterval(() => {
      if (signal?.aborted) {
        window.clearInterval(timer)
        reject(new DOMException('Aborted', 'AbortError'))
        return
      }
      if (Date.now() - start >= ms) {
        window.clearInterval(timer)
        resolve()
      }
    }, 40)
  })
}

async function play(
  steps: MockStep[],
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  for (const item of steps) {
    await sleep(item.delay, signal)
    if (signal?.aborted) return
    onEvent(item.event)
  }
}

/** 无后端时按内置脚本依次吐事件，间隔 300–600ms */
export function runMockChat(
  message: string,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return play(buildMockScript(message), onEvent, signal)
}

/** mock 模式下审批操作：先回填 tool_result，再吐 final */
export function runMockApproval(
  params: { callId: string; toolName: string; preview: string; approved: boolean },
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const steps = buildMockApprovalEvents(
    params.callId,
    params.toolName,
    params.preview,
    params.approved,
  )
  return play(steps, onEvent, signal)
}
