import { describe, expect, it } from 'vitest'
import { describeStep } from './steps'

describe('describeStep', () => {
  it('describes live step events', () => {
    expect(describeStep({ tool: 'search_textbook', args: { query: 'escape speed' } })).toBe(
      '🔍 Searching: escape speed',
    )
    expect(describeStep({ tool: 'get_page', args: { page: 74 } })).toBe('📄 Reading page 74')
    expect(describeStep({ tool: 'list_chapters', args: {} })).toBe('📚 Listing the chapters')
  })

  it('adds results and errors from the final trace', () => {
    const base = { llm_call: 1, chunk_ids: [], skipped: false, ms: 3 }
    expect(
      describeStep({ ...base, tool: 'get_page', args: { page: 74 }, labels: ['S6'], error: null }),
    ).toBe('📄 Reading page 74 → S6')
    expect(
      describeStep({ ...base, tool: 'get_page', args: { page: 900 }, labels: [], error: 'page 900 is not in the book' }),
    ).toBe('📄 Reading page 900 (failed: page 900 is not in the book)')
  })
})
