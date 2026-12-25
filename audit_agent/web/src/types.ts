export type SceneKey = 'expense' | 'attendance' | 'it_spec'

export interface SceneMeta {
  key: SceneKey
  label: string
  dimensions: number
}

export type Severity = 'high' | 'medium' | 'low'

export interface Clause {
  clause_id: string
  chapter: string
  heading: string
  text: string
  source_file: string
  engine: string
  score: number
}

export interface Violation {
  rule_id: string
  dimension: string
  dimension_label: string
  severity: Severity
  severity_label: string
  title: string
  detail: string
  evidence: string
  basis: string
  suggest: string
  source: string
}

export interface DimensionResult {
  dimension: string
  dimension_label: string
  violation_count: number
  engine: string
}

export interface TraceItem {
  node: string
  agent: string
  detail: string
  note: string
  elapsed_ms: number
}

export interface ReviewViolation {
  rule_id: string
  title: string
  severity: Severity
  detail: string
  basis: string
  suggest: string
}

export interface ReviewRequest {
  type: string
  scene: SceneKey
  scene_label: string
  doc_no: string
  risk_score: number
  risk_level: Severity
  risk_level_label: string
  system_decision: string
  system_decision_label: string
  violations: ReviewViolation[]
}

export interface AuditResult {
  thread_id: string
  scene: SceneKey
  scene_label: string
  plan: string[]
  document_fields: Record<string, unknown>
  parse_confidence: number | null
  missing_fields: string[]
  engine: string
  clauses: Clause[]
  dimension_results: DimensionResult[]
  violations: Violation[]
  risk_score: number | null
  risk_level: Severity | null
  risk_level_label: string
  decision: string | null
  decision_label: string
  human_feedback: Record<string, unknown> | null
  report: string
  trace: TraceItem[]
  llm_enabled: boolean
  status: 'interrupted' | 'completed'
  review_request: ReviewRequest | null
}

export interface SamplesResponse {
  samples: Record<SceneKey, string>
  scenes: SceneMeta[]
}
