/**
 * Measures the two waiting times in section 13.1 of the spec that happen in the browser, with as
 * many points as the server sends for the largest file. Build the view first, then run
 * `npx playwright test --config speed.config.ts`. The rest is measured by bench/speed.py.
 *
 * The browser has no graphics card here, so these times are likely worse than in a chat app.
 */
import { expect, test } from "@playwright/test";
import { drag, onPage, view } from "./actions";
import { openInHost, toolResult } from "./host";

const POINTS = 4_000;
const ERRORS = 3_500; // about 14% of the 25,000 rows in the explore half
const LABELS = ["billing", "shipping", "returns", "account", "technical", "general"];
const REPEATS = 10;

/** Repeatable numbers from 0 to 1, so that every run draws the same map. */
function randomNumbers(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 48271) % 2147483647;
    return state / 2147483647;
  };
}

function manyPoints(): object {
  const random = randomNumbers(1);
  const list = (value: (n: number) => number) => Array.from({ length: POINTS }, (_, n) => value(n));
  const place = () => Math.floor(random() * 4096);
  return {
    x: list(place),
    y: list(place),
    error: list((n) => (n < ERRORS ? 1 : 0)),
    y_true: list(() => Math.floor(random() * LABELS.length)),
    y_pred: list(() => Math.floor(random() * LABELS.length)),
    cluster: list(() => Math.floor(random() * 40)),
    labels: LABELS,
    n_rows: 25_000,
    n_errors: ERRORS,
    kind: "text",
    next_cursor: null,
    was_error: [],
  };
}

const options = { points: () => toolResult(manyPoints()), started: "25,000 rows, 3,500 errors" };

function show(name: string, times: number[]): void {
  const sorted = times.toSorted((a, b) => a - b);
  const at = (share: number) => (sorted[Math.floor(share * (sorted.length - 1))] ?? 0).toFixed(1);
  console.log(`${name}: median ${at(0.5)} ms, 95% under ${at(0.95)} ms, slowest ${at(1)} ms`);
}

test("from letting go of the lasso to the counts, without the server's part", async ({ page }) => {
  await openInHost(page, options);
  const times: number[] = [];
  for (let n = 0; n < REPEATS; n += 1) {
    await drag(page, [
      [600, 600],
      [1600, 600],
      [1600, 1600],
      [600, 1600],
    ]);
    const measured = view(page)
      .locator("#counts")
      .evaluate(
        (counts) =>
          new Promise<number>((resolve) => {
            let released = 0;
            window.addEventListener("pointerup", () => (released = performance.now()), {
              capture: true,
              once: true,
            });
            const observer = new MutationObserver(() => {
              if (!counts.textContent.includes("40 rows")) return;
              observer.disconnect();
              // The frame after the next one starts once the text is on the screen.
              requestAnimationFrame(() =>
                requestAnimationFrame(() => {
                  resolve(performance.now() - released);
                }),
              );
            });
            observer.observe(counts, { childList: true, subtree: true, characterData: true });
          }),
      );
    await page.waitForTimeout(50); // until the page is listening
    await page.mouse.up();
    times.push(await measured);
    await view(page).getByRole("button", { name: "Clear" }).click();
  }
  show("Lasso to counts, in the view", times);
  expect(times).toHaveLength(REPEATS);
});

test("drawing while panning", async ({ page }) => {
  await openInHost(page, options);
  await view(page).getByRole("button", { name: "Pan" }).click();
  const main = view(page).locator("main");
  await main.evaluate(() => {
    const drawings: number[] = [];
    const frames: number[] = [];
    Object.assign(window, { drawings, frames });
    const original = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = (callback) =>
      original((now) => {
        const begin = performance.now();
        callback(now);
        // Reading a pixel makes the browser finish the drawing instead of doing it later.
        document.querySelector("canvas")?.getContext("2d")?.getImageData(0, 0, 1, 1);
        drawings.push(performance.now() - begin);
        frames.push(now);
      });
  });
  await page.mouse.move(...(await onPage(page, 2048, 2048)));
  await page.mouse.down();
  for (let n = 0; n < 60; n += 1) {
    const [x, y] = await onPage(page, 2048 + 8 * n, 2048);
    await page.mouse.move(x, y);
  }
  await page.mouse.up();
  const drawings = await main.evaluate(
    () => (window as unknown as { drawings: number[] }).drawings,
  );
  show(`One frame while panning (${drawings.length} frames)`, drawings);
  expect(drawings.length).toBeGreaterThan(30);
});
