import { describe, expect, it } from 'vitest'
import { segment } from './citations'

describe('segment', () => {
  it('splits text and citations in order', () => {
    expect(segment('F = ma [S1]. More [S2][S3].')).toEqual([
      { kind: 'text', text: 'F = ma ' },
      { kind: 'cite', label: 'S1' },
      { kind: 'text', text: '. More ' },
      { kind: 'cite', label: 'S2' },
      { kind: 'cite', label: 'S3' },
      { kind: 'text', text: '.' },
    ])
  })

  it('keeps HTML-looking text as plain text', () => {
    expect(segment('<b>x</b>')).toEqual([{ kind: 'text', text: '<b>x</b>' }])
  })
})
