import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { askStream } from '../api/client'
import type { AgentStep, AskResponse, Source, StepEvent } from '../api/types'
import { useSettingsStore } from './settings'

export type Status = 'retrieving' | 'streaming' | 'done' | 'error'

export interface Turn {
  id: number
  question: string
  answer: string // grows token by token while streaming
  status: Status
  sources: Source[]
  steps: (StepEvent | AgentStep)[] // agent mode: live tool calls, then the final trace
  result: AskResponse | null // the final response, with parsed citations and timings
  error: string | null
}

export const useChatStore = defineStore('chat', () => {
  const turns = ref<Turn[]>([])
  const selectedTurnId = ref<number | null>(null)
  const highlighted = ref<string | null>(null) // source label, e.g. "S2"
  let controller: AbortController | null = null
  let nextId = 1

  const busy = computed(() =>
    turns.value.some((t) => t.status === 'retrieving' || t.status === 'streaming'),
  )
  const selectedTurn = computed(
    () => turns.value.find((t) => t.id === selectedTurnId.value) ?? turns.value.at(-1) ?? null,
  )

  async function ask(question: string) {
    const q = question.trim()
    if (q.length < 3 || busy.value) return
    const settings = useSettingsStore()

    turns.value.push({
      id: nextId++,
      question: q,
      answer: '',
      status: 'retrieving',
      sources: [],
      steps: [],
      result: null,
      error: null,
    })
    // Work on the reactive proxy, not the plain object, so the view updates per token.
    const turn = turns.value[turns.value.length - 1]
    selectedTurnId.value = turn.id
    highlighted.value = null

    controller = new AbortController()
    await askStream(
      {
        question: q,
        k: settings.k,
        mode: settings.mode,
        rerank: settings.rerank,
        use_cache: settings.useCache,
        agent: settings.agent,
      },
      {
        onStep: (step) => {
          turn.steps.push(step)
        },
        onSources: (sources) => {
          turn.sources = sources
          turn.status = 'streaming'
        },
        onToken: (text) => {
          turn.answer += text
        },
        onDone: (resp) => {
          turn.result = resp
          turn.answer = resp.answer // canonical text (e.g. the exact refusal sentence)
          turn.sources = resp.sources
          if (resp.steps?.length) turn.steps = resp.steps // adds labels and errors
          turn.status = 'done'
        },
        onError: (message) => {
          turn.error = message
          turn.status = 'error'
        },
      },
      controller.signal,
    )
    if (turn.status === 'retrieving' || turn.status === 'streaming') {
      turn.status = turn.answer ? 'done' : 'error' // stopped by the user
      turn.error ??= turn.answer ? null : 'Stopped.'
    }
    controller = null
  }

  function stop() {
    controller?.abort()
  }

  function showSource(turnId: number, label: string) {
    selectedTurnId.value = turnId
    highlighted.value = label
  }

  function select(turnId: number) {
    if (selectedTurnId.value === turnId) return
    selectedTurnId.value = turnId
    highlighted.value = null
  }

  function clear() {
    stop()
    turns.value = []
    selectedTurnId.value = null
    highlighted.value = null
  }

  return { turns, busy, selectedTurn, highlighted, ask, stop, showSource, select, clear }
})
