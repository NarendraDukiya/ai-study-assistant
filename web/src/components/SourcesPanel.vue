<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { Source } from '../api/types'

const props = defineProps<{
  sources: Source[]
  cited: string[] // labels the answer cites
  highlighted: string | null
}>()

const items = ref<Record<string, HTMLElement | null>>({})
const expanded = ref<Set<string>>(new Set())

const citedSet = computed(() => new Set(props.cited))

// A new answer's sources reuse labels S1..Sk: forget what was expanded for the old ones.
watch(
  () => props.sources,
  () => expanded.value.clear(),
)

watch(
  () => props.highlighted,
  async (label) => {
    if (!label) return
    expanded.value.add(label)
    await nextTick()
    items.value[label]?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  },
)

function toggle(label: string) {
  if (expanded.value.has(label)) expanded.value.delete(label)
  else expanded.value.add(label)
}
</script>

<template>
  <aside class="panel">
    <h2>Sources</h2>
    <p v-if="!sources.length" class="empty">
      The textbook passages used for an answer appear here, with chapter and page.
    </p>
    <ol v-else class="list">
      <li
        v-for="s in sources"
        :key="s.chunk_id"
        :ref="(el) => (items[s.label] = el as HTMLElement | null)"
        :class="{ item: true, cited: citedSet.has(s.label), active: highlighted === s.label }"
      >
        <button class="head" type="button" @click="toggle(s.label)">
          <span class="label">{{ s.label }}</span>
          <span class="where">
            <strong>p. {{ s.pages }}</strong> · {{ s.chapter }}
          </span>
          <span v-if="citedSet.has(s.label)" class="tag">cited</span>
        </button>
        <p :class="{ text: true, clamp: !expanded.has(s.label) }">{{ s.text }}</p>
      </li>
    </ol>
  </aside>
</template>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
  min-height: 0;
}
h2 {
  margin: 0 0 0.75rem;
  font-size: 0.85rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--muted);
}
.empty {
  color: var(--muted);
  font-size: 0.9rem;
}
.list {
  margin: 0;
  padding: 0;
  list-style: none;
  overflow-y: auto;
  display: grid;
  gap: 0.6rem;
}
.item {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.6rem 0.75rem;
  background: var(--surface);
  transition: border-color 0.2s;
}
.item.cited {
  border-left: 3px solid var(--accent);
}
.item.active {
  border-color: var(--accent);
  box-shadow: 0 0 0 2px var(--accent-bg);
}
.head {
  display: flex;
  align-items: baseline;
  gap: 0.5rem;
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font: inherit;
  text-align: left;
  cursor: pointer;
}
.label {
  font-size: 0.75rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.where {
  flex: 1;
  font-size: 0.85rem;
}
.tag {
  font-size: 0.7rem;
  color: var(--accent);
}
.text {
  margin: 0.4rem 0 0;
  font-size: 0.85rem;
  line-height: 1.5;
  color: var(--text-soft);
}
.clamp {
  display: -webkit-box;
  -webkit-line-clamp: 3;
  line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
</style>
