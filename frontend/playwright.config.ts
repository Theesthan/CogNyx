import { defineConfig } from "@playwright/test";

// Runs against the Vite dev server with the gateway API mocked per test (e2e/*.spec.ts),
// in the installed Chrome so no browser download is needed.
export default defineConfig({
  testDir: "e2e",
  outputDir: "test-results",
  use: {
    baseURL: "http://127.0.0.1:5199/dashboard/",
    channel: "chrome",
    viewport: { width: 1440, height: 900 },
  },
  webServer: {
    command: "npx vite --port 5199 --strictPort --host 127.0.0.1",
    url: "http://127.0.0.1:5199/dashboard/",
    reuseExistingServer: true,
    timeout: 60_000,
  },
});
