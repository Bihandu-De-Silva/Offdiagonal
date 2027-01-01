import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";
import { contexts, drag, drawLasso, onPage, saves, view } from "./actions";
import contract from "./contract.json" with { type: "json" };
import { IMAGES } from "./images";
import { openInHost, RUN, toolError, toolResult, type Options } from "./host";

const button = (page: Page, name: string | RegExp): Locator =>
  view(page).getByRole("button", { name });
const late = (page: Page) => button(page, /^parcel, late, lost/);

/** Presses Tab until the element has the focus, as someone without a mouse has to. */
async function tabTo(page: Page, target: Locator, key = "Tab"): Promise<void> {
  for (let presses = 0; presses < 40; presses += 1) {
    if (await target.evaluate((element) => element === document.activeElement)) return;
    await page.keyboard.press(key);
  }
  throw new Error(`${key} never reaches ${String(target)}`);
}

test.describe("automatic checks (WCAG 2.2 A and AA)", () => {
  const proposal = { state: () => toolResult(contract.get_map_state) };
  const cases: Record<string, [Options, ((page: Page) => unknown)?]> = {
    ready: [{}],
    preview: [{ displayMode: "inline" }],
    "selected cluster": [{}, (page) => late(page).click()],
    images: [IMAGES, drawLasso],
    proposal: [proposal],
    processing: [{ points: () => toolError(contract.run_not_ready), started: "10% done" }],
    error: [{ points: () => toolError("Timed out"), started: "Timed out" }],
  };
  for (const theme of ["light", "dark"] as const) {
    for (const [name, [options, act]] of Object.entries(cases)) {
      test(`${name}, ${theme}`, async ({ page }) => {
        await openInHost(page, { ...options, theme });
        await act?.(page);
        const { violations, passes } = await new AxeBuilder({ page })
          .include("iframe")
          .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
          .disableRules(["frame-title", "document-title", "html-has-lang"]) // the fake chat app's own
          .analyze();
        expect(violations.map(({ id, nodes }) => [id, nodes.map(({ target }) => target)])).toEqual([]);
        expect(passes.map(({ id }) => id)).toContain("color-contrast"); // it looked inside the view
      });
    }
  }
});

test("the whole workflow works with only the keyboard", async ({ page }) => {
  let modes: object[] = [];
  const sent = await openInHost(page, {
    displayMode: "inline",
    state: () => toolResult({ failure_modes: modes, selection: null }),
  });

  await tabTo(page, button(page, "Open map"));
  await page.keyboard.press("Enter");
  const map = view(page).getByRole("group", { name: "Map", exact: true });
  await expect(map).toBeFocused();

  await tabTo(page, late(page));
  await page.keyboard.press("Enter");
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  await expect(late(page)).toHaveAttribute("aria-pressed", "true");
  await expect(late(page)).toBeFocused();
  expect(saves(sent)[0]?.params.arguments).toEqual({ run_id: RUN, region: contract.cluster });
  await expect.poll(() => contexts(sent)).toHaveLength(1);

  await tabTo(page, button(page, "Ask about these"), "Shift+Tab");
  await page.keyboard.press("Enter");
  await expect(view(page).getByText("Asked.")).toBeVisible();

  modes = contract.get_map_state.failure_modes; // the agent saves its idea
  const confirm = button(page, "Confirm Very short tickets");
  await expect(confirm).toBeVisible({ timeout: 10_000 });
  await tabTo(page, confirm);
  await page.keyboard.press("Enter");
  const item = view(page).getByRole("listitem").filter({ hasText: "Very short tickets" });
  await expect(item).toContainText("Confirmed by you");
  await expect(item).toBeFocused(); // its button is gone

  await tabTo(page, button(page, "Clear"), "Shift+Tab");
  await page.keyboard.press("Enter");
  await expect(view(page).getByText("Selection cleared.")).toBeVisible();
  await expect(late(page)).toHaveAttribute("aria-pressed", "false");
  await expect(map).toBeFocused();
});

test("the arrow keys, plus, minus and 0 move and zoom the map", async ({ page }) => {
  const sent = await openInHost(page, { viewState: null });
  const last = () => sent.at(-1)?.params.state as { zoom: number; x: number; y: number };
  await tabTo(page, view(page).getByRole("group", { name: "Map", exact: true }));
  await expect(view(page).getByText("Arrow keys move the map")).toBeVisible();
  await page.keyboard.press("+");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowDown");
  await expect.poll(() => last()?.zoom).toBeCloseTo(1.6);
  expect(last().x).toBeGreaterThan(2048);
  expect(last().y).toBeGreaterThan(2048);
  await page.keyboard.press("0");
  await expect.poll(() => last()).toMatchObject({ zoom: 1, x: 2047.5, y: 2047.5 });
});

test("Try again keeps the focus in the view", async ({ page }) => {
  let broken = true;
  await openInHost(page, {
    points: () => (broken ? toolError("Timed out") : toolResult(contract.get_map_points)),
    started: "Timed out",
  });
  broken = false;
  await tabTo(page, button(page, "Try again"));
  await page.keyboard.press("Enter");
  await expect(view(page).getByText("1,000 rows, 140 errors")).toBeVisible();
  await expect(view(page).locator("#numbers")).toBeFocused();
});

test("a chat app that keeps get_run to itself gets a list without names", async ({ page }) => {
  const sent = await openInHost(page, { run: () => toolError("Not allowed") });
  await button(page, "group 8 1 error").click();
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  expect(saves(sent)[0]?.params.arguments).toEqual({ run_id: RUN, region: contract.cluster });
});

test("messages appear in places that a screen reader already knows", async ({ page }) => {
  await openInHost(page);
  // An element that is not displayed is missing from what the screen reader sees.
  for (const place of ["#numbers", "#counts", "#outcome", "#superseded"]) {
    await expect(view(page).locator(place)).toHaveRole("status");
    await expect(view(page).locator(place)).not.toHaveCSS("display", "none");
  }
});

test("at 320 pixels wide, nothing is cut off and everything can be reached", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  await openInHost(page);
  const sizes = await view(page).locator("html").evaluate((root) => [root.scrollWidth, root.clientWidth]);
  expect(sizes[0]).toBe(sizes[1]);
  await late(page).click();
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
});

test.describe("touch", () => {
  test.use({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 700 } });

  /** Sends touches the way a screen does. Playwright itself only offers a tap. */
  async function touchScreen(page: Page) {
    const devtools = await page.context().newCDPSession(page);
    return (type: "Start" | "Move" | "End", places: [number, number][]) =>
      devtools.send("Input.dispatchTouchEvent", {
        type: `touch${type}`,
        touchPoints: places.map(([x, y], id) => ({ x, y, id })),
      });
  }

  test("a tap selects a cluster, a finger draws, and buttons are big enough", async ({ page }) => {
    const sent = await openInHost(page);
    await page.touchscreen.tap(...(await onPage(page, 3050, 3050)));
    await expect.poll(() => saves(sent)).toHaveLength(1);
    expect(saves(sent)[0]?.params.arguments).toEqual({ run_id: RUN, region: contract.cluster });

    const touch = await touchScreen(page);
    const corners = await Promise.all(contract.polygon.points.map(([x = 0, y = 0]) => onPage(page, x, y)));
    await touch("Start", corners.slice(0, 1));
    for (const corner of corners.slice(1)) await touch("Move", [corner]);
    await touch("End", []);
    await expect.poll(() => saves(sent)).toHaveLength(2);
    expect(saves(sent)[1]?.params.arguments).toMatchObject({ region: { kind: "polygon" } });

    for (const one of await view(page).getByRole("button").all()) {
      const box = await one.boundingBox();
      expect(Math.min(box?.width ?? 0, box?.height ?? 0), String(one)).toBeGreaterThan(43.9);
    }
  });

  test("two fingers zoom, and draw nothing", async ({ page }) => {
    const sent = await openInHost(page, { viewState: null });
    const touch = await touchScreen(page);
    const [x, y] = await onPage(page, 2047, 2047);
    await touch("Start", [[x - 20, y]]);
    await touch("Start", [[x - 20, y], [x + 20, y]]);
    await touch("Move", [[x - 40, y], [x + 40, y]]);
    await touch("End", []);
    await expect.poll(() => (sent.at(-1)?.params.state as { zoom?: number })?.zoom).toBeCloseTo(2, 1);
    expect(saves(sent)).toEqual([]);
  });
});

test("drawing with a mouse still works after using the keyboard", async ({ page }) => {
  const sent = await openInHost(page);
  await tabTo(page, late(page));
  await page.keyboard.press("Space");
  await expect.poll(() => saves(sent)).toHaveLength(1);
  await drag(page, contract.polygon.points);
  await page.mouse.up();
  await expect(late(page)).toHaveAttribute("aria-pressed", "false");
  await drawLasso(page);
  await expect.poll(() => saves(sent)).toHaveLength(3);
});
