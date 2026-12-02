/** A piece of answer text: plain text, or a citation marker like [S2]. */
export type Segment = { kind: 'text'; text: string } | { kind: 'cite'; label: string }

const CITATION = /\[S(\d+)\]/g

/**
 * Split an answer into text and citation segments so citations can be rendered as clickable
 * chips without using v-html (the answer is model output and must never be parsed as HTML).
 */
export function segment(answer: string): Segment[] {
  const out: Segment[] = []
  let last = 0
  for (const m of answer.matchAll(CITATION)) {
    const at = m.index ?? 0
    if (at > last) out.push({ kind: 'text', text: answer.slice(last, at) })
    out.push({ kind: 'cite', label: `S${m[1]}` })
    last = at + m[0].length
  }
  if (last < answer.length) out.push({ kind: 'text', text: answer.slice(last) })
  return out
}
