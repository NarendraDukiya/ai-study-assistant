import { defineStore } from 'pinia'
import { ref, watch } from 'vue'
import type { Mode } from '../api/types'

const KEY = 'study-assistant:settings'

interface Saved {
  mode: Mode
  k: number
  rerank: boolean
  useCache: boolean
  agent: boolean
}

const DEFAULTS: Saved = { mode: 'hybrid', k: 5, rerank: false, useCache: true, agent: false }

function load(): Saved {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') }
  } catch {
    return { ...DEFAULTS }
  }
}

/** Retrieval settings sent with every question; remembered between visits. */
export const useSettingsStore = defineStore('settings', () => {
  const saved = load()
  const mode = ref<Mode>(saved.mode)
  const k = ref(saved.k)
  const rerank = ref(saved.rerank)
  const useCache = ref(saved.useCache)
  const agent = ref(saved.agent)

  watch([mode, k, rerank, useCache, agent], () => {
    const value: Saved = {
      mode: mode.value,
      k: k.value,
      rerank: rerank.value,
      useCache: useCache.value,
      agent: agent.value,
    }
    localStorage.setItem(KEY, JSON.stringify(value))
  })

  function reset() {
    mode.value = DEFAULTS.mode
    k.value = DEFAULTS.k
    rerank.value = DEFAULTS.rerank
    useCache.value = DEFAULTS.useCache
    agent.value = DEFAULTS.agent
  }

  return { mode, k, rerank, useCache, agent, reset }
})
