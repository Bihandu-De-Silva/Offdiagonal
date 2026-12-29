import { expect, test } from "vitest";
import type { Points } from "./points";
import { drawMap } from "./render";

const COLOURS = { surface: "white", correct: "grey", error: "red" };

/** jsdom has no canvas, so this records the circles instead of drawing them. */
function record(points: Partial<Points>) {
  const circles: { x: number; y: number; radius: number; solid: boolean }[] = [];
  let path: typeof circles = [];
  const context = {
    beginPath: () => (path = []),
    moveTo: () => undefined,
    fillRect: () => undefined,
    arc: (x: number, y: number, radius: number) => {
      const circle = { x, y, radius, solid: false };
      path.push(circle);
      circles.push(circle);
    },
    fill: () => path.forEach((circle) => (circle.solid = true)),
    stroke: () => undefined,
  };
  const size = { width: 600, height: 400 };
  drawMap(context as unknown as CanvasRenderingContext2D, size, points as Points, COLOURS);
  return circles;
}

test("errors are larger, solid and on top of the correct rows", () => {
  const [first, second] = record({ x: [10, 10], y: [10, 10], error: [1, 0] });
  expect(first?.solid).toBe(false);
  expect(second?.solid).toBe(true);
  expect(second?.radius).toBeGreaterThan(first?.radius ?? 0);
});

test("the whole map fits and is not stretched", () => {
  const [start, end] = record({ x: [0, 4095], y: [0, 4095], error: [1, 1] });
  if (!start || !end) throw new Error("nothing was drawn");
  expect(end.x - start.x).toBeCloseTo(end.y - start.y);
  for (const { x, y, radius } of [start, end]) {
    expect(Math.min(x, y)).toBeGreaterThan(radius);
    expect(x).toBeLessThan(600 - radius);
    expect(y).toBeLessThan(400 - radius);
  }
});
