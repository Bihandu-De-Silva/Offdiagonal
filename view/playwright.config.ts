import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  timeout: 20_000,
  expect: {
    timeout: 5_000,
    // Another version of the browser may draw the edge of a letter a little differently.
    toHaveScreenshot: { maxDiffPixelRatio: 0.002 },
  },
  snapshotPathTemplate: "e2e/pictures/{arg}{ext}",
  reporter: "list",
  use: {
    browserName: "chromium",
    viewport: { width: 1000, height: 700 },
    // Draw letters without the font settings of the system, or each computer gets other pictures.
    launchOptions: { args: ["--font-render-hinting=none", "--disable-lcd-text"] },
  },
});
