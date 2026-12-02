// Mirrors the FastAPI response models in api/routes/ask.py and api/routes/admin.py.

export type Mode = 'vector' | 'keyword' | 'hybrid'

export interface AskRequest {
  question: string
  k?: number
  mode?: Mode
  rerank?: boolean
  use_cache?: boolean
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
}

export interface EvalRun {
  id: string
  run: string
  created: string
  config: Record<string, unknown>
  summary: Record<string, number>
}
