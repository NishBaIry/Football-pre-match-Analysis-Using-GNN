import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// FastAPI serves ../static at /static and ../static/index.html at /, so the
// build lands there and `uvicorn dashboard.main:app` needs no changes.
export default defineConfig({
  base: "/static/",
  plugins: [react()],
  build: { outDir: "../static", emptyOutDir: true },
  server: { proxy: { "/api": "http://localhost:8000" } },
});
