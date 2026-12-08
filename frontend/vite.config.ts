/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Served by the gateway at /dashboard (backend/app/main.py mounts frontend/dist there).
// In dev, the API calls proxy to a local gateway so the page and the API share an origin.
const gateway = process.env.COGNYX_GATEWAY ?? "http://127.0.0.1:8099";

export default defineConfig({
  base: "/dashboard/",
  plugins: [react()],
  server: {
    proxy: { "/api": gateway, "/v1": gateway, "/health": gateway },
    fs: { allow: [".."] },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
    setupFiles: ["src/test-setup.ts"],
  },
});
