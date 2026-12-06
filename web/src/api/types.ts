// Mirrors the FastAPI response models in api/routes/ask.py and api/routes/admin.py.

export type Mode = 'vector' | 'keyword' | 'hybrid'

export interface AskRequest {
  question: string
  k?: number
  mode?: Mode
  rerank?: boolean
  use_cache?: boolean
  agent?: boolean // let the LLM call tools (search again, read a page) before answering
}

export interface Source {
  label: string // "S1"
  chunk_id: number
  score: number
  chapter: string
  pages: string
  text: string
}

export interface Citation {
  label: string
  chunk_id: number
  chapter: string
  pages: string
}

/** Sent live as an SSE `step` event, just before an agent tool runs. */
export interface StepEvent {
  tool: string // search_textbook | get_page | list_chapters
  args: Record<string, unknown>
}

/** One tool call in an agent answer's trace (AskResponse.steps). */
export interface AgentStep extends StepEvent {
  llm_call: number // 0 = the automatic first search
  labels: string[]
  chunk_ids: number[]
  error: string | null
  skipped: boolean
  ms: number
}

export interface AskResponse {
  question: string
  answer: string
  refused: boolean
  guardrail: string | null
  cached: boolean
  citations: Citation[]
  invalid_citations: string[]
  sources: Source[]
  provider: string
  model: string
  input_tokens: number
  output_tokens: number
  cost_usd: number
  timings_ms: Record<string, number>
  provider_errors: string[]
  steps?: AgentStep[] // agent mode only
  step_limit_hit?: boolean
}

export interface EvalRun {
  id: string
  run: string
  created: string
  config: Record<string, unknown>
  summary: Record<string, number>
}
