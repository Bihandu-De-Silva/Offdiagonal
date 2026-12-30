import { viteSingleFile } from "vite-plugin-singlefile";
import { defineConfig } from "vitest/config";

export default defineConfig({
  // The host shows one HTML string in a sandbox, so scripts and styles must be inside it.
  plugins: [viteSingleFile()],
  build: {
    outDir: "../src/offdiagonal/static",
    emptyOutDir: true,
    rolldownOptions: { input: "map.html" },
  },
  test: { environment: "jsdom", include: ["src/**/*.test.ts"] },
});
