import type { AgentStep, StepEvent } from '../api/types'

/** One line per agent tool call, e.g. "🔍 Searching: escape speed". */
export function describeStep(step: StepEvent | AgentStep): string {
  const a = step.args
  let text: string
  if (step.tool === 'search_textbook') text = `🔍 Searching: ${String(a.query ?? '')}`
  else if (step.tool === 'get_page') text = `📄 Reading page ${String(a.page ?? '?')}`
  else if (step.tool === 'list_chapters') text = '📚 Listing the chapters'
  else text = `🔧 ${step.tool}`

  if ('error' in step) {
    if (step.error) return `${text} (failed: ${step.error})`
    if (step.skipped) return `${text} (skipped: source limit reached)`
    if (step.labels.length) return `${text} → ${step.labels.join(', ')}`
  }
  return text
}
