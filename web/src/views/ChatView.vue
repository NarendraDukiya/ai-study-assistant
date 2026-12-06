<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import AnswerText from '../components/AnswerText.vue'
import SettingsBar from '../components/SettingsBar.vue'
import SourcesPanel from '../components/SourcesPanel.vue'
import { describeStep } from '../lib/steps'
import { useChatStore, type Turn } from '../stores/chat'

const chat = useChatStore()
const draft = ref('')
const thread = ref<HTMLElement | null>(null)

const examples = [
  'Why does a cricketer pull his hands back while catching a fast ball?',
  'What is escape speed, and what is its value for the earth?',
  'How is torque different from work, though both have the same dimensions?',
  'What is the Doppler effect?',
]

const selected = computed(() => chat.selectedTurn)
const citedLabels = computed(() => selected.value?.result?.citations.map((c) => c.label) ?? [])

async function submit(text = draft.value) {
  if (!text.trim() || chat.busy) return
  draft.value = ''
  await chat.ask(text)
}

function onKeydown(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    submit()
  }
}

function meta(t: Turn): string {
  const r = t.result
  if (!r) return ''
  if (r.cached) return `cached · ${r.timings_ms.cache ?? 0} ms`
  if (r.guardrail) return `refused before the LLM · ${Math.round(r.timings_ms.total ?? 0)} ms`
  const secs = ((r.timings_ms.total ?? 0) / 1000).toFixed(1)
  const tools = r.steps?.filter((s) => s.llm_call > 0).length
  const agent = r.steps?.length ? ` · agent, ${tools} tool call${tools === 1 ? '' : 's'}` : ''
  return `${r.model} · ${secs} s · ${r.input_tokens + r.output_tokens} tokens${agent}`
}

// Keep the newest text in view while it streams.
watch(
  () => chat.turns.at(-1)?.answer,
  async () => {
    await nextTick()
    thread.value?.scrollTo({ top: thread.value.scrollHeight })
  },
)
</script>

<template>
  <div class="chat">
    <section class="main">
      <div ref="thread" class="thread" aria-live="polite">
        <div v-if="!chat.turns.length" class="intro">
          <h1>Ask the textbook</h1>
          <p>
            Answers come only from <em>NCERT Physics, Class XI, Part I</em>, with a page for every
            claim. If the book doesn't cover it, the assistant says so.
          </p>
          <div class="examples">
            <button v-for="ex in examples" :key="ex" type="button" @click="submit(ex)">{{ ex }}</button>
          </div>
        </div>

        <article
          v-for="t in chat.turns"
          :key="t.id"
          :class="{ turn: true, selected: selected?.id === t.id }"
          @click="chat.select(t.id)"
        >
          <p class="question">{{ t.question }}</p>
          <ol v-if="t.steps.length" class="steps" aria-label="Agent steps">
            <li v-for="(s, i) in t.steps" :key="i">{{ describeStep(s) }}</li>
          </ol>
          <div class="reply">
            <p v-if="t.status === 'retrieving'" class="status">
              {{ t.steps.length ? 'Thinking…' : 'Searching the book…' }}
            </p>
            <AnswerText
              v-else-if="t.answer"
              :answer="t.answer"
              :sources="t.sources"
              :streaming="t.status === 'streaming'"
              @cite="(label) => chat.showSource(t.id, label)"
            />
            <p v-else-if="t.status === 'streaming'" class="status">Writing…</p>
            <p v-if="t.error" class="error">{{ t.error }}</p>
            <p v-if="t.result?.step_limit_hit" class="note">
              Not answered: the agent was still searching when it hit its step limit.
            </p>
            <p v-else-if="t.result?.refused" class="note">
              Not covered by this book{{ t.result.guardrail ? ' (off-topic)' : '' }}.
            </p>
            <p v-if="t.status === 'done'" class="meta">{{ meta(t) }}</p>
          </div>
        </article>
      </div>

      <form class="composer" @submit.prevent="submit()">
        <textarea
          v-model="draft"
          rows="2"
          maxlength="500"
          placeholder="Ask a physics question…"
          aria-label="Your question"
          @keydown="onKeydown"
        />
        <div class="actions">
          <SettingsBar />
          <div class="buttons">
            <button v-if="chat.turns.length && !chat.busy" type="button" class="ghost" @click="chat.clear()">
              Clear
            </button>
            <button v-if="chat.busy" type="button" class="ghost" @click="chat.stop()">Stop</button>
            <button v-else type="submit" :disabled="draft.trim().length < 3">Ask</button>
          </div>
        </div>
      </form>
    </section>

    <SourcesPanel
      class="sources"
      :sources="selected?.sources ?? []"
      :cited="citedLabels"
      :highlighted="chat.highlighted"
    />
  </div>
</template>

<style scoped>
.chat {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 360px;
  gap: 1.5rem;
  height: 100%;
  min-height: 0;
}
.main {
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.thread {
  flex: 1;
  overflow-y: auto;
  padding-right: 0.5rem;
}
.intro {
  max-width: 34rem;
  margin: 8vh auto 0;
  text-align: center;
}
.intro h1 {
  margin: 0 0 0.5rem;
  font-size: 1.6rem;
}
.intro p {
  color: var(--text-soft);
  line-height: 1.6;
}
.examples {
  display: grid;
  gap: 0.5rem;
  margin-top: 1.5rem;
}
.examples button {
  padding: 0.6rem 0.8rem;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
  color: var(--text);
  font: inherit;
  font-size: 0.9rem;
  text-align: left;
  cursor: pointer;
}
.examples button:hover {
  border-color: var(--accent);
}
.turn {
  margin-bottom: 1.5rem;
  border-left: 2px solid transparent;
  padding-left: 0.75rem;
}
.turn.selected {
  border-left-color: var(--border);
}
.question {
  margin: 0 0 0.5rem;
  font-weight: 600;
}
.steps {
  margin: 0 0 0.5rem;
  padding: 0;
  list-style: none;
  font-size: 0.8rem;
  color: var(--muted);
}
.steps li {
  margin: 0.15rem 0;
}
.status,
.meta,
.note {
  margin: 0.4rem 0 0;
  font-size: 0.8rem;
  color: var(--muted);
}
.note {
  color: var(--warn);
}
.error {
  margin: 0.4rem 0 0;
  color: var(--danger);
  font-size: 0.9rem;
}
.composer {
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--surface);
  padding: 0.6rem 0.75rem;
  margin-top: 0.75rem;
}
textarea {
  width: 100%;
  border: 0;
  outline: none;
  resize: none;
  background: none;
  color: var(--text);
  font: inherit;
  line-height: 1.5;
}
.actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin-top: 0.4rem;
}
.buttons {
  display: flex;
  gap: 0.5rem;
}
.buttons button {
  padding: 0.4rem 1rem;
  border: 1px solid var(--accent);
  border-radius: 8px;
  background: var(--accent);
  color: var(--bg);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
}
.buttons button:disabled {
  opacity: 0.4;
  cursor: default;
}
.buttons .ghost {
  background: none;
  border-color: var(--border);
  color: var(--text);
  font-weight: 400;
}
@media (max-width: 860px) {
  .chat {
    grid-template-columns: 1fr;
    grid-template-rows: minmax(0, 1fr) auto;
  }
  .sources {
    max-height: 35vh;
  }
}
</style>
