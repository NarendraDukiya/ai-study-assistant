import { describe, expect, it } from 'vitest'
import { parseSse } from './client'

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
