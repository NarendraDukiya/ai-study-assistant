import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// In dev, the Vite server forwards API calls to FastAPI on :8000, so the browser sees one
// origin and no CORS setup is needed.
const api = 'http://localhost:8000'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    // Trailing slashes / exact paths matter: '/eval' would also capture the /evals page.
    proxy: {
      '/ask': api,
      '/search': api,
      '/eval/': api,
      '/health': api,
    },
  },
})
