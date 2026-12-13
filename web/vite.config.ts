import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev: the React app on :5173 forwards /api to the FastAPI server on :8000.
// Production: `npm run build` -> web/dist, served by FastAPI itself at http://localhost:8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true } },
  },
})
