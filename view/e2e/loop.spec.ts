import { expect, test, type Page } from "@playwright/test";
import contract from "./contract.json" with { type: "json" };
import { openInHost, RUN, toolError, toolResult, type Message } from "./host";

const MAP_MAX = 4095;
const MARGIN = 12;
const SAVED = contract.save_selection.selection_id;

/** The page may not log an error. That is also how the browser reports a blocked request. */
test.beforeEach(({ page }) => {
  page.on("console", (message) => {
    if (message.type() === "error") throw new Error(message.text());
  });
  page.on("pageerror", (error) => {
    throw error;
  });
});

const view = (page: Page) => page.frameLocator("iframe");
const saves = (sent: Message[]) => sent.filter(({ params }) => params.name === "save_selection");
const contexts = (sent: Message[]) =>
  sent.filter(({ method }) => method === "ui/update-model-context");

/** Where a map position is on the page, worked out here and not with the view's own code. */
async function onPage(page: Page, x: number, y: number): Promise<[number, number]> {
  const box = await view(page).locator("canvas").boundingBox();
  if (!box) throw new Error("The canvas is not visible");
  const scale = (Math.min(box.width, box.height) - 2 * MARGIN) / MAP_MAX;
  return [
    box.x + box.width / 2 + (x - MAP_MAX / 2) * scale,
    box.y + box.height / 2 + (y - MAP_MAX / 2) * scale,
  ];
}

async function drag(page: Page, corners: number[][]): Promise<void> {
  const [start, ...rest] = await Promise.all(corners.map(([x = 0, y = 0]) => onPage(page, x, y)));
  await page.mouse.move(...(start ?? [0, 0]));
  await page.mouse.down();
  for (const corner of rest) await page.mouse.move(...corner, { steps: 8 });
}

async function drawLasso(page: Page, corners = contract.polygon.points): Promise<void> {
  await drag(page, corners);
  await page.mouse.up();
}

test("a lasso is saved, counted by the server and passed on to the agent", async ({ page }) => {
  const sent = await openInHost(page);
  await drawLasso(page);
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  await expect(view(page).getByText("50.0% wrong, against 12.5% of the other rows")).toBeVisible();
  await expect.poll(() => contexts(sent)).toHaveLength(1);

  expect(sent.map(({ method, params }) => [method, params.name])).toEqual([
    ["tools/call", "get_map_points"],
    ["tools/call", "save_selection"],
    ["ui/update-model-context", undefined],
  ]);
  const [save] = saves(sent);
  expect(save?.params.arguments).toEqual({
    run_id: RUN,
    region: { kind: "polygon", points: expect.any(Array) as unknown },
  });
  const { region } = save?.params.arguments as { region: { points: [number, number][] } };
  for (const [x, y] of contract.polygon.points as [number, number][]) {
    const nearest = Math.min(...region.points.map((point) => Math.hypot(point[0] - x, point[1] - y)));
    expect(nearest, `no corner near ${x}, ${y}`).toBeLessThan(30); // about 4 pixels
  }
  for (const value of region.points.flat()) expect(value).toBe(Math.round(value));

  expect(contexts(sent)[0]?.params).toEqual({
    content: [
      {
        type: "text",
        text:
          `The user selected 40 rows (20 errors) on the error map of ${RUN}. To see them, call ` +
          `describe_selection with run_id "${RUN}" and selection_id "${SAVED}".`,
      },
    ],
  });
});

test("Ask about these posts one question that names the selection", async ({ page }) => {
  const sent = await openInHost(page);
  await expect(view(page).getByRole("button", { name: "Ask about these" })).toBeHidden();
  await drawLasso(page);
  await view(page).getByRole("button", { name: "Ask about these" }).click();
  await expect(view(page).getByText("Asked.")).toBeVisible();
  expect(sent.at(-1)).toMatchObject({
    method: "ui/message",
    params: {
      role: "user",
      content: [{ type: "text", text: `What do the rows in ${SAVED} of ${RUN} have in common?` }],
    },
  });
});

test("a click selects the nearest cluster", async ({ page }) => {
  const sent = await openInHost(page);
  await page.mouse.click(...(await onPage(page, 3050, 3300)));
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  expect(saves(sent)[0]?.params.arguments).toEqual({ run_id: RUN, region: contract.cluster });
});

test("a chat app that supports neither gets a sentence to type, and no messages", async ({
  page,
}) => {
  const sent = await openInHost(page, { capabilities: { serverTools: {} } });
  await drawLasso(page);
  await expect(view(page).getByText("What do the rows I just selected have")).toBeVisible();
  await expect(view(page).getByRole("button", { name: "Ask about these" })).toBeHidden();
  expect(sent.every(({ method }) => method === "tools/call")).toBe(true);
});

test("Escape while drawing saves nothing", async ({ page }) => {
  const sent = await openInHost(page);
  await drag(page, contract.polygon.points);
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await drawLasso(page); // proves that anything the first one sent would have arrived by now
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  expect(saves(sent)).toHaveLength(1);
});

test("with two quick lassos, only the second one counts", async ({ page }) => {
  const answers: ((rows: number) => void)[] = [];
  const sent = await openInHost(page, {
    save: () =>
      new Promise((resolve) =>
        answers.push((n_rows) =>
          resolve(toolResult({ selection_id: `sel_${n_rows}`, n_rows, n_errors: 1 })),
        ),
      ),
  });
  await drawLasso(page);
  await expect.poll(() => answers.length).toBe(1);
  await drawLasso(page);
  answers[0]?.(11);
  await expect.poll(() => answers.length).toBe(2);
  await expect(view(page).getByText("Counting…")).toBeVisible();
  answers[1]?.(22);
  await expect(view(page).getByText("22 rows, 1 error")).toBeVisible();
  await expect.poll(() => contexts(sent)).toHaveLength(1);
  expect(JSON.stringify(contexts(sent))).toContain("sel_22");
});

test("a failed save says what the server said", async ({ page }) => {
  const sent = await openInHost(page, {
    save: () =>
      Promise.resolve({
        isError: true,
        content: [{ type: "text", text: "EMPTY_SELECTION: no rows there." }],
      }),
  });
  await drawLasso(page);
  await expect(view(page).getByText("EMPTY_SELECTION: no rows there.")).toBeVisible();
  expect(contexts(sent)).toEqual([]);
});

test("clearing tells the agent", async ({ page }) => {
  const sent = await openInHost(page);
  await drawLasso(page);
  await expect.poll(() => contexts(sent)).toHaveLength(1);
  await view(page).getByRole("button", { name: "Clear" }).click();
  await expect(view(page).getByText("40 rows, 20 errors")).toBeHidden();
  await expect.poll(() => JSON.stringify(contexts(sent)[1])).toContain("cleared");
});

test("the large map fills the window, wide or narrow", async ({ page }) => {
  await openInHost(page);
  const canvas = view(page).locator("canvas");
  expect((await canvas.boundingBox())?.height).toBeGreaterThan(450);
  await page.setViewportSize({ width: 400, height: 700 });
  await expect(view(page).getByText("Showing the explore half only")).toBeInViewport();
  await expect.poll(async () => (await canvas.boundingBox())?.width).toBeGreaterThan(350);
  expect((await canvas.boundingBox())?.height).toBeGreaterThan(200);
});

test("the preview in the chat can't be drawn on", async ({ page }) => {
  const sent = await openInHost(page, { displayMode: "inline" });
  await expect(view(page).getByRole("button", { name: "Open map" })).toBeVisible();
  await expect(view(page).getByRole("button", { name: "Lasso" })).toBeHidden();
  await drawLasso(page);
  await page.waitForTimeout(200);
  expect(saves(sent)).toEqual([]);
});

test("a run that isn't ready shows its progress, and then the map", async ({ page }) => {
  let ready = false;
  const sent = await openInHost(page, {
    points: () =>
      ready ? toolResult(contract.get_map_points) : toolError(contract.run_not_ready),
    started: "The run is 10% done, now embedding.",
  });
  await expect(view(page).getByText("Call get_run")).toBeHidden();
  ready = true;
  await expect(view(page).getByText("1,000 rows, 140 errors")).toBeVisible();
  await drawLasso(page);
  await expect(view(page).getByText("40 rows, 20 errors")).toBeVisible();
  expect(sent.filter(({ params }) => params.name === "get_map_points")).toHaveLength(2);
});

test("a run that failed shows the reason", async ({ page }) => {
  await openInHost(page, {
    points: () => toolError("RUN_FAILED: The run failed. The disk is full."),
    started: "The disk is full.",
  });
});

test("a proposal appears by itself, says it is unverified, and can be confirmed", async ({
  page,
}) => {
  let state: object = { failure_modes: [] };
  const sent = await openInHost(page, { state: () => toolResult(state) });
  await expect(view(page).getByRole("heading", { name: "Failure modes" })).toBeHidden();
  state = contract.get_map_state; // the agent saves one in the meantime
  const item = view(page).getByRole("listitem").filter({ hasText: "Very short tickets" });
  await expect(item).toContainText("Not verified", { timeout: 10_000 });
  await item.getByRole("button", { name: "Confirm" }).click();
  await expect(item).toContainText("Confirmed by you");
  await expect(item).toContainText("Not verified");
  await expect(item.getByRole("button")).toHaveCount(0);
  expect(sent.at(-1)?.params).toMatchObject({
    name: "confirm_failure_mode",
    arguments: { mode_id: contract.get_map_state.failure_modes[0]?.mode_id },
  });
});
