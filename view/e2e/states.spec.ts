import { expect, test, type Page } from "@playwright/test";
import { contexts, drag, drawLasso, saves, view } from "./actions";
import contract from "./contract.json" with { type: "json" };
import { IMAGES, jpegs } from "./images";
import { openInHost, RUN, toolError, toolResult, type Options } from "./host";

const never = () => new Promise<never>(() => undefined);
const nothingYet = { failure_modes: [], selection: null };
const state = (page: Page, map = 0) => view(page, map).locator("main");

/**
 * Compares the page with the picture in e2e/pictures. Letters and circles have slightly
 * different edges on Windows and macOS, so only Linux compares them, as CI does.
 */
async function looksLike(page: Page, name: string): Promise<void> {
  if (process.platform === "linux") await expect(page).toHaveScreenshot(`${name}.png`);
}

test.describe("each state", () => {
  test.use({ viewport: { width: 760, height: 560 } });

  /** Opens the view, brings it into a state, and checks its name and its picture. */
  function shows(name: string, expected: string, options: Options, act?: (page: Page) => unknown) {
    test(name, async ({ page }) => {
      await openInHost(page, options);
      await act?.(page);
      await expect(state(page)).toHaveAttribute("data-state", expected);
      await looksLike(page, name);
    });
  }

  shows("loading", "loading", { points: never, started: "Loading the map" });
  shows("processing", "processing", {
    points: () => toolError(contract.run_not_ready),
    started: "The run is 10% done",
  });
  shows("ready", "ready", {});
  shows("ready-dark", "ready", { theme: "dark" });
  shows("preview", "ready", { displayMode: "inline" });
  shows("drawing", "drawing", {}, (page) => drag(page, contract.polygon.points));
  shows("saving", "saving", { save: never }, drawLasso);
  shows("selected", "selected", {}, async (page) => {
    await drawLasso(page);
    await expect(view(page).getByText("The agent will see this")).toBeVisible();
  });
  shows("proposal", "selected", { state: () => toolResult(contract.get_map_state) });
  shows("compared", "ready", {
    points: () => toolResult({ ...contract.get_map_points, was_error: [1, 0, 1, 0, 0] }),
  });
  shows("images", "selected", IMAGES, async (page) => {
    await drawLasso(page);
    await expect(view(page).getByText("cat → dog").last()).toBeVisible();
    await expect(view(page).getByText("The agent will see this")).toBeVisible();
  });
  shows("error", "error", {
    points: () => toolError("RUN_FAILED: The run failed. The disk is full."),
    started: "The disk is full.",
  });
  shows("deleted", "error", {
    points: () => toolError(contract.run_deleted),
    started: "This run no longer exists.",
  });
});

test.describe("two maps in one chat", () => {
  test.use({ viewport: { width: 760, height: 1000 } });
  const older = { created_at: 1, seq: 5 };
  const newer = { created_at: 2, seq: 0 };

  test("the older one is switched off", async ({ page }) => {
    const sent = await openInHost(page, { stamps: [older, newer] });
    await expect(state(page, 0)).toHaveAttribute("data-state", "superseded");
    await expect(view(page, 0).getByText("A newer map is open in this chat")).toBeVisible();
    await expect(state(page, 1)).toHaveAttribute("data-state", "ready");
    await looksLike(page, "superseded");

    await drawLasso(page, 0);
    await drawLasso(page, 1);
    await expect(view(page, 1).getByText("40 rows, 20 errors")).toBeVisible();
    await expect.poll(() => contexts(sent)).toHaveLength(1);
    expect([...saves(sent), ...contexts(sent)].map(({ map }) => map)).toEqual([1, 1]);
  });

  test("an older one that starts later is switched off too", async ({ page }) => {
    await openInHost(page, { stamps: [newer, older] });
    await expect(state(page, 1)).toHaveAttribute("data-state", "superseded");
    await expect(state(page, 0)).toHaveAttribute("data-state", "ready");
  });

  test("an answer that comes after the newer map opened doesn't reach the agent", async ({
    page,
  }) => {
    let finish: (answer: Record<string, unknown>) => void = () => undefined;
    const save = () => new Promise<Record<string, unknown>>((resolve) => (finish = resolve));
    const sent = await openInHost(page, { stamps: [older], save });
    await drawLasso(page);
    await expect.poll(() => saves(sent)).toHaveLength(1);
    // What a newer map says when it opens.
    await page.evaluate((stamp) => new BroadcastChannel("offdiagonal-map").postMessage(stamp), newer);
    await expect(state(page)).toHaveAttribute("data-state", "superseded");
    finish(toolResult(contract.save_selection));
    await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
    expect(contexts(sent)).toEqual([]);
  });

  test("the same map in two places stays on", async ({ page }) => {
    await openInHost(page, { stamps: [older, older] });
    for (const map of [0, 1]) await expect(state(page, map)).toHaveAttribute("data-state", "ready");
  });
});

test("the last selection comes back, and the agent is not told again", async ({ page }) => {
  const sent = await openInHost(page, { state: () => toolResult(contract.get_map_state) });
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  await expect(view(page).getByText("Your newest selection, from before.")).toBeVisible();
  await expect(view(page).getByRole("button", { name: "Ask about these" })).toBeVisible();
  expect(sent.map(({ params }) => params.name)).toEqual(["get_map_points"]);
});

test("the place on the map is kept by the chat app, and comes back", async ({ page }) => {
  const kept = { version: 1, run_id: RUN, zoom: 2, x: 1000, y: 1000, by: "y_pred" };
  const sent = await openInHost(page, { viewState: kept });
  await expect(view(page).getByRole("combobox")).toHaveValue("y_pred");
  await view(page).getByRole("button", { name: "Zoom in" }).click();
  await expect.poll(() => sent.at(-1)?.method).toBe("ui/set-view-state");
  expect(sent.at(-1)?.params).toEqual({ state: { ...kept, zoom: 3.2 } });
});

test("a map with an older model shows what changed, and can still show labels", async ({ page }) => {
  const compared = { ...contract.get_map_points, was_error: [1, 0, 1, 0, 0] };
  await openInHost(page, { points: () => toolResult(compared) });
  await expect(
    view(page).getByText("Since the older model: 1 fixed, 2 newly wrong, 1 still wrong"),
  ).toBeVisible();
  await expect(view(page).getByRole("combobox")).toHaveValue("change");
  await expect(view(page).getByRole("list", { name: "Changes since the older model" })).toBeVisible();
  await view(page).getByRole("button", { name: "fixed (1)" }).click();
  await view(page).getByRole("combobox").selectOption("y_true");
  await expect(view(page).getByRole("list", { name: "Errors by label" })).toBeVisible();
});

test("without an older model there is no such choice", async ({ page }) => {
  await openInHost(page);
  await expect(view(page).getByRole("combobox")).toHaveValue("y_true");
  await expect(view(page).getByRole("option")).toHaveCount(2);
});

test("Try again loads the map once the reason is gone", async ({ page }) => {
  let broken = true;
  await openInHost(page, {
    points: () => (broken ? toolError("Timed out") : toolResult(contract.get_map_points)),
    started: "Timed out",
  });
  broken = false;
  await view(page).getByRole("button", { name: "Try again" }).click();
  await expect(state(page)).toHaveAttribute("data-state", "ready");
  await expect(view(page).getByRole("button", { name: "Try again" })).toBeHidden();
});

test("a run that is deleted while its map is open says so", async ({ page }) => {
  let deleted = false;
  await openInHost(page, {
    state: () => (deleted ? toolError(contract.run_deleted) : toolResult(nothingYet)),
  });
  await expect(state(page)).toHaveAttribute("data-state", "ready");
  deleted = true;
  await expect(view(page).getByText("This run no longer exists.")).toBeVisible({ timeout: 10_000 });
  await expect(view(page).getByRole("button", { name: "Try again" })).toBeHidden();
});

test("the images of a selection are painted, and go away with it", async ({ page }) => {
  await openInHost(page, IMAGES);
  await drawLasso(page);
  const pictures = view(page).locator("#thumbnails canvas");
  await expect(pictures).toHaveCount(6);
  // The middle of the first one is orange, so it was really decoded, under the strictest policy.
  const [red = 0, , blue = 255] = await pictures.first().evaluate((canvas) => {
    const context = (canvas as HTMLCanvasElement).getContext("2d");
    return [...(context?.getImageData(48, 36, 1, 1).data ?? [])];
  });
  expect(red - blue).toBeGreaterThan(100);
  await view(page).getByRole("button", { name: "Clear" }).click();
  await expect(view(page).locator("#thumbnails")).toBeHidden();
});

test("a map of texts never asks for images, and a damaged image is left out", async ({ page }) => {
  const sent = await openInHost(page);
  await drawLasso(page);
  await expect(view(page).getByText("The agent will see this")).toBeVisible();
  expect(sent.filter(({ params }) => params.name === "get_thumbnails")).toEqual([]);
  await page.close();
  page = await page.context().newPage();
  const broken = { jpeg: "bm90IGEganBlZw==", y_true: "<b>cat</b>", y_pred: "dog", is_error: true };
  await openInHost(page, {
    ...IMAGES,
    thumbnails: () => toolResult({ images: [broken, { ...broken, jpeg: jpegs[0] }], note: "" }),
  });
  await drawLasso(page);
  await expect(view(page).locator("#thumbnails figure")).toHaveCount(1);
  await expect(view(page).getByText("<b>cat</b> → dog")).toBeVisible();
});

test("why there are no images is said", async ({ page }) => {
  const note = "Images are not shown, because sharing rows is turned off.";
  await openInHost(page, { ...IMAGES, thumbnails: () => toolResult({ images: [], note }) });
  await drawLasso(page);
  await expect(view(page).getByText(note)).toBeVisible();
});
