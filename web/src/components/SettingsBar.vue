<script setup lang="ts">
import { useSettingsStore } from '../stores/settings'

const settings = useSettingsStore()
</script>

<template>
  <div class="settings" role="group" aria-label="Retrieval settings">
    <label>
      Search
      <select v-model="settings.mode">
        <option value="hybrid">Hybrid</option>
        <option value="vector">Vector</option>
        <option value="keyword">Keyword</option>
      </select>
    </label>
    <label>
      Sources
      <input v-model.number="settings.k" type="number" min="1" max="20" />
    </label>
    <label class="check">
      <input v-model="settings.rerank" type="checkbox" />
      Rerank
    </label>
    <label class="check" title="The model can search again or read a page before answering">
      <input v-model="settings.agent" type="checkbox" />
      Agent
    </label>
    <label class="check">
      <input v-model="settings.useCache" type="checkbox" />
      Cache
    </label>
  </div>
</template>

<style scoped>
.settings {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem 1rem;
  font-size: 0.8rem;
  color: var(--muted);
}
label {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
select,
input[type='number'] {
  padding: 0.15rem 0.3rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  color: var(--text);
  font: inherit;
}
input[type='number'] {
  width: 3.2rem;
}
input[type='checkbox'] {
  accent-color: var(--accent);
}
</style>
