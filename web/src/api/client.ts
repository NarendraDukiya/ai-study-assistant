import type { AskRequest, AskResponse, EvalRun, Source, StepEvent } from './types'

export interface StreamHandlers {
  onSources: (sources: Source[]) => void
  onToken: (text: string) => void
  onDone: (response: AskResponse) => void
  onError: (message: string) => void
  onStep?: (step: StepEvent) => void // agent mode: a tool is about to run
}

export interface SseEvent {
  event: string
  data: string
}

/** Split an SSE buffer into complete events; returns them plus the unfinished remainder. */
export function parseSse(buffer: string): { events: SseEvent[]; rest: string } {
  const blocks = buffer.replace(/\r\n/g, '\n').split('\n\n')
  const rest = blocks.pop() ?? ''
  const events: SseEvent[] = []
  for (const block of blocks) {
    let event = 'message'
    const data: string[] = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) data.push(line.slice(5).trimStart())
    }
    if (data.length) events.push({ event, data: data.join('\n') })
  }
  return { events, rest }
}

async function errorMessage(resp: Response): Promise<string> {
  try {
    const body = await resp.json()
    return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
  } catch {
    return `${resp.status} ${resp.statusText}`
  }
}

/**
 * POST /ask/stream and dispatch its Server-Sent Events. EventSource only does GET, so the
 * stream is read from fetch() and parsed here.
 */
export async function askStream(
  req: AskRequest,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let resp: Response
  try {
    resp = await fetch('/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
      signal,
    })
  } catch (e) {
    if ((e as Error).name !== 'AbortError') handlers.onError('Cannot reach the API. Is it running?')
    return
  }
  if (!resp.ok || !resp.body) {
    handlers.onError(await errorMessage(resp))
    return
  }

  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let finished = false
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      const parsed = parseSse(buffer + value)
      buffer = parsed.rest
      for (const { event, data } of parsed.events) {
        const payload = JSON.parse(data)
        if (event === 'step') handlers.onStep?.(payload)
        else if (event === 'sources') handlers.onSources(payload)
        else if (event === 'token') handlers.onToken(payload.text)
        else if (event === 'done') {
          finished = true
          handlers.onDone(payload)
        } else if (event === 'error') {
          finished = true
          handlers.onError(payload.detail)
        }
      }
    }
  } catch (e) {
    if ((e as Error).name === 'AbortError') return
    finished = true
    handlers.onError(`Stream broke: ${(e as Error).message}`)
  }
  if (!finished) handlers.onError('The answer stream ended early.')
}

export async function listRuns(): Promise<EvalRun[]> {
  const resp = await fetch('/eval/runs')
  if (!resp.ok) throw new Error(await errorMessage(resp))
  return resp.json()
}
