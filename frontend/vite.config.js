import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

// Phase 9 - Frontend Integration
// In dev mode, requests to /api/* are proxied straight to the FastAPI
// backend (set via VITE_BACKEND_URL in .env), so the browser never has to
// deal with CORS while developing locally.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const backendTarget = env.VITE_BACKEND_URL || 'http://localhost:8000'

  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        '/api': {
          target: backendTarget,
          changeOrigin: true,
        },
      },
    },
  }
})
