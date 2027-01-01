import { defineConfig } from "@playwright/test";

/** For the measurements only. CI doesn't run them, because its computers are shared and uneven. */
export default defineConfig({
  testDir: "e2e",
  testMatch: "speed.bench.ts",
  workers: 1,
  reporter: "list",
  use: { browserName: "chromium", viewport: { width: 1000, height: 700 } },
});
