<script setup lang="ts">
import { computed } from 'vue'
import type { Source } from '../api/types'
import { segment } from '../lib/citations'

const props = defineProps<{ answer: string; sources: Source[]; streaming?: boolean }>()
const emit = defineEmits<{ cite: [label: string] }>()

const segments = computed(() => segment(props.answer))
const byLabel = computed(() => new Map(props.sources.map((s) => [s.label, s])))
</script>

<template>
  <p class="answer">
    <template v-for="(seg, i) in segments" :key="i">
      <span v-if="seg.kind === 'text'">{{ seg.text }}</span>
      <button
        v-else-if="byLabel.get(seg.label)"
        class="cite"
        type="button"
        :title="`${byLabel.get(seg.label)!.chapter}, p. ${byLabel.get(seg.label)!.pages}`"
        @click.stop="emit('cite', seg.label)"
      >
        p.&nbsp;{{ byLabel.get(seg.label)!.pages }}
      </button>
      <span v-else class="cite invalid" title="Cites a source that wasn't retrieved">
        {{ seg.label }}?
      </span>
    </template>
    <span v-if="streaming" class="cursor" aria-hidden="true">▍</span>
  </p>
</template>

<style scoped>
.answer {
  margin: 0;
  line-height: 1.6;
  white-space: pre-wrap;
}
.cite {
  display: inline-block;
  margin: 0 0.15em;
  padding: 0 0.45em;
  border: 1px solid var(--accent-border);
  border-radius: 999px;
  background: var(--accent-bg);
  color: var(--accent);
  font: inherit;
  font-size: 0.8em;
  line-height: 1.5;
  vertical-align: 0.1em;
  cursor: pointer;
}
.cite:hover,
.cite:focus-visible {
  background: var(--accent);
  color: var(--bg);
}
.cite.invalid {
  border-color: var(--border);
  background: none;
  color: var(--muted);
  cursor: help;
}
.cursor {
  color: var(--muted);
  animation: blink 1s steps(1) infinite;
}
@keyframes blink {
  50% {
    opacity: 0;
  }
}
</style>
