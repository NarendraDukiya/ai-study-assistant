<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
</script>

<template>
  <div class="app">
    <header class="top">
      <RouterLink to="/" class="brand">AI Study Assistant</RouterLink>
      <span class="book">NCERT Physics XI · Part I</span>
      <nav>
        <RouterLink to="/">Ask</RouterLink>
        <RouterLink to="/evals">Evals</RouterLink>
      </nav>
    </header>
    <main class="content">
      <RouterView />
    </main>
  </div>
</template>

<style scoped>
.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
}
.top {
  display: flex;
  align-items: baseline;
  gap: 0.75rem;
  padding: 0.8rem 1.5rem;
  border-bottom: 1px solid var(--border);
}
.brand {
  font-weight: 700;
  color: var(--text);
  text-decoration: none;
}
.book {
  font-size: 0.8rem;
  color: var(--muted);
}
nav {
  margin-left: auto;
  display: flex;
  gap: 1rem;
}
nav a {
  color: var(--muted);
  text-decoration: none;
  font-size: 0.9rem;
}
nav a.router-link-exact-active {
  color: var(--accent);
}
.content {
  flex: 1;
  min-height: 0;
  width: 100%;
  max-width: 1200px;
  margin: 0 auto;
  padding: 1.25rem 1.5rem;
}
</style>
