import type { FrameLocator, Page } from "@playwright/test";
import contract from "./contract.json" with { type: "json" };
import type { Message } from "./host";

const MAP_MAX = 4095;
const MARGIN = 12;

export const view = (page: Page, map = 0): FrameLocator => page.frameLocator("iframe").nth(map);

export const saves = (sent: Message[]) =>
  sent.filter(({ params }) => params.name === "save_selection");

export const contexts = (sent: Message[]) =>
  sent.filter(({ method }) => method === "ui/update-model-context");

/** Where a map position is on the page, worked out here and not with the view's own code. */
export async function onPage(page: Page, x: number, y: number, map = 0): Promise<[number, number]> {
  const box = await view(page, map).locator("#map canvas").boundingBox();
  if (!box) throw new Error("The canvas is not visible");
  const scale = (Math.min(box.width, box.height) - 2 * MARGIN) / MAP_MAX;
  return [
    box.x + box.width / 2 + (x - MAP_MAX / 2) * scale,
    box.y + box.height / 2 + (y - MAP_MAX / 2) * scale,
  ];
}

export async function drag(page: Page, corners: number[][], map = 0): Promise<void> {
  const [start, ...rest] = await Promise.all(
    corners.map(([x = 0, y = 0]) => onPage(page, x, y, map)),
  );
  await page.mouse.move(...(start ?? [0, 0]));
  await page.mouse.down();
  for (const corner of rest) await page.mouse.move(...corner, { steps: 8 });
}

export async function drawLasso(page: Page, map = 0): Promise<void> {
  await drag(page, contract.polygon.points, map);
  await page.mouse.up();
}
