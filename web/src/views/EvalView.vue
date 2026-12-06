<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { listRuns } from '../api/client'
import type { EvalRun } from '../api/types'

const runs = ref<EvalRun[]>([])
const error = ref<string | null>(null)
const loading = ref(true)
const answersOnly = ref(false)
const showPartial = ref(false) // smoke tests on a few questions would skew the 'best' marks

type Fmt = 'pct' | 'ms' | 'num'
const columns: { key: string; label: string; fmt: Fmt; higherIsBetter: boolean }[] = [
  { key: 'recall@5', label: 'Recall@5', fmt: 'pct', higherIsBetter: true },
  { key: 'recall@10', label: 'Recall@10', fmt: 'pct', higherIsBetter: true },
  { key: 'mrr@10', label: 'MRR@10', fmt: 'num', higherIsBetter: true },
  { key: 'recall@5_multi', label: 'Multi-page R@5', fmt: 'pct', higherIsBetter: true },
  { key: 'correctness', label: 'Correct', fmt: 'pct', higherIsBetter: true },
  { key: 'faithfulness', label: 'Faithful', fmt: 'pct', higherIsBetter: true },
  { key: 'citation_precision', label: 'Citation prec.', fmt: 'pct', higherIsBetter: true },
  { key: 'refusal_accuracy', label: 'Refusal acc.', fmt: 'pct', higherIsBetter: true },
  { key: 'false_refusal_rate', label: 'False refusals', fmt: 'pct', higherIsBetter: false },
  { key: 'latency_p50_ms', label: 'p50', fmt: 'ms', higherIsBetter: false },
  { key: 'latency_p95_ms', label: 'p95', fmt: 'ms', higherIsBetter: false },
]

const shown = computed(() =>
  runs.value.filter(
    (r) =>
      (!answersOnly.value || r.summary.correctness !== undefined) &&
      (showPartial.value || (r.summary.n ?? 0) >= 100),
  ),
)

// Best value per column among the shown runs, compared as displayed (so ties all highlight).
const best = computed(() => {
  const out: Record<string, string> = {}
  for (const c of columns) {
    const vals = shown.value
      .map((r) => r.summary[c.key])
      .filter((v): v is number => typeof v === 'number' && !Number.isNaN(v))
    if (vals.length > 1) out[c.key] = fmt(c.higherIsBetter ? Math.max(...vals) : Math.min(...vals), c.fmt)
  }
  return out
})

function fmt(v: number | undefined, kind: Fmt): string {
  if (v === undefined || v === null || Number.isNaN(v)) return '—'
  if (kind === 'pct') return `${(v * 100).toFixed(1)}%`
  if (kind === 'ms') return v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`
  return v.toFixed(3)
}

function setup(r: EvalRun): string {
  const c = r.config
  const parts = [
    c.retrieval,
    c.chunk_config,
    c.k ? `k=${c.k}` : null,
    c.rerank ? 'rerank' : null,
    c.agent ? 'agent' : null,
  ]
  if (c.llm_model) parts.push(String(c.llm_model))
  return parts.filter(Boolean).join(' · ')
}

function when(created: string): string {
  const m = created.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/)
  return m ? `${m[3]}/${m[2]} ${m[4]}:${m[5]}` : created
}

onMounted(async () => {
  try {
    runs.value = await listRuns()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <section class="evals">
    <header>
      <div>
        <h1>Evaluation runs</h1>
        <p>
          100 golden questions: 60 single-page, 20 multi-page, 20 not in the book. Run one with
          <code>uv run python -m eval.run_eval --name &lt;run&gt;</code>.
        </p>
      </div>
      <div class="filters">
        <label class="filter">
          <input v-model="answersOnly" type="checkbox" />
          Only runs with answer scores
        </label>
        <label class="filter">
          <input v-model="showPartial" type="checkbox" />
          Include partial runs
        </label>
      </div>
    </header>

    <p v-if="loading" class="muted">Loading runs…</p>
    <p v-else-if="error" class="error">{{ error }}</p>
    <p v-else-if="!shown.length" class="muted">No runs yet.</p>
    <div v-else class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="left">Run</th>
            <th v-for="c in columns" :key="c.key">{{ c.label }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in shown" :key="r.id">
            <td class="left">
              <div class="run">{{ r.run }}</div>
              <div class="muted small">{{ when(r.created) }} · {{ setup(r) }}</div>
            </td>
            <td
              v-for="c in columns"
              :key="c.key"
              :class="{ best: best[c.key] !== undefined && fmt(r.summary[c.key], c.fmt) === best[c.key] }"
            >
              {{ fmt(r.summary[c.key], c.fmt) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>

<style scoped>
.evals {
  height: 100%;
  overflow: auto;
}
header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem;
  margin-bottom: 1rem;
}
h1 {
  margin: 0 0 0.25rem;
  font-size: 1.3rem;
}
header p {
  margin: 0;
  color: var(--text-soft);
  font-size: 0.9rem;
}
code {
  font-size: 0.85em;
}
.filters {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
}
.filter {
  display: inline-flex;
  gap: 0.4rem;
  align-items: center;
  font-size: 0.85rem;
  color: var(--muted);
  white-space: nowrap;
}
.table-wrap {
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.85rem;
  font-variant-numeric: tabular-nums;
}
th,
td {
  padding: 0.5rem 0.7rem;
  text-align: right;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
th {
  position: sticky;
  top: 0;
  background: var(--surface);
  font-weight: 600;
  color: var(--muted);
  font-size: 0.75rem;
}
.left {
  text-align: left;
}
tbody tr:last-child td {
  border-bottom: 0;
}
.run {
  font-weight: 600;
}
.best {
  color: var(--accent);
  font-weight: 700;
}
.muted {
  color: var(--muted);
}
.small {
  font-size: 0.75rem;
}
.error {
  color: var(--danger);
}
</style>
