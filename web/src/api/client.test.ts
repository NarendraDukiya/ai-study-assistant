import { afterEach, describe, expect, it, vi } from 'vitest'
import { askStream, parseSse } from './client'

describe('parseSse', () => {
  it('returns complete events and keeps the partial tail', () => {
    const buf = 'event: sources\ndata: []\n\nevent: token\ndata: {"text":"Hi"}\n\nevent: tok'
    const { events, rest } = parseSse(buf)
    expect(events).toEqual([
      { event: 'sources', data: '[]' },
      { event: 'token', data: '{"text":"Hi"}' },
    ])
    expect(rest).toBe('event: tok')
  })

  it('handles CRLF line endings', () => {
    expect(parseSse('event: done\r\ndata: {}\r\n\r\n').events).toEqual([{ event: 'done', data: '{}' }])
  })
})

describe('askStream', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('dispatches agent step events before sources, tokens and done', async () => {
    const body = [
      'event: step\ndata: {"tool":"search_textbook","args":{"query":"g"}}\n\n',
      // Events split across network chunks must still be parsed whole.
      'event: step\ndata: {"tool":"get_page","args":{"page":74}}\n\nevent: sour',
      'ces\ndata: []\n\nevent: token\ndata: {"text":"Hi [S1]."}\n\n',
      'event: done\ndata: {"answer":"Hi [S1]."}\n\n',
    ]
    const stream = new ReadableStream({
      start(c) {
        for (const chunk of body) c.enqueue(new TextEncoder().encode(chunk))
        c.close()
      },
    })
    vi.stubGlobal('fetch', vi.fn(async () => new Response(stream, { status: 200 })))

    const seen: string[] = []
    await askStream(
      { question: 'What is g?', agent: true },
      {
        onStep: (s) => seen.push(`step:${s.tool}`),
        onSources: () => seen.push('sources'),
        onToken: (t) => seen.push(`token:${t}`),
        onDone: () => seen.push('done'),
        onError: (m) => seen.push(`error:${m}`),
      },
    )
    expect(seen).toEqual([
      'step:search_textbook',
      'step:get_page',
      'sources',
      'token:Hi [S1].',
      'done',
    ])
  })
})
