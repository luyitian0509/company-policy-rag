import type { AuditResult } from './types'

export interface HistoryRecord {
  threadId: string
  time: string
  scene: string
  sceneLabel: string
  docNo: string
  score: number | null
  decision: string
  decisionLabel: string
  status: string
  result: AuditResult
}

const KEY = 'audit_history'
const LIMIT = 10

export function loadHistory(): HistoryRecord[] {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? (parsed as HistoryRecord[]) : []
  } catch {
    return []
  }
}

export function pushHistory(result: AuditResult): HistoryRecord[] {
  const record: HistoryRecord = {
    threadId: result.thread_id,
    time: new Date().toLocaleString('zh-CN', { hour12: false }),
    scene: result.scene,
    sceneLabel: result.scene_label,
    docNo: String(result.document_fields?.doc_no ?? '未编号'),
    score: result.risk_score,
    decision: result.decision ?? '',
    decisionLabel: result.decision_label,
    status: result.status,
    result,
  }
  const list = [record, ...loadHistory().filter((r) => r.threadId !== record.threadId)].slice(0, LIMIT)
  try {
    localStorage.setItem(KEY, JSON.stringify(list))
  } catch {
    // 存储超限时丢弃最旧记录
    localStorage.setItem(KEY, JSON.stringify(list.slice(0, 3)))
  }
  return list
}

export function clearHistory(): void {
  localStorage.removeItem(KEY)
}
