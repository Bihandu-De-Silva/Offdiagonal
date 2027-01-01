import { expect, test } from "vitest";
import { groupLabels } from "./groups";
import type { Points } from "./points";
import { drawMap } from "./render";
import { wholeMap, zoomAt, type View } from "./transform";

const COLOURS = { surface: "white", neutral: "grey", ink: "black", groups: ["blue", "orange"] };

// An error with true label 0, an error with true label 1, and a correct row.
const POINTS: Points = {
  x: [1000, 2000, 3000],
  y: [1000, 2000, 3000],
  error: [1, 1, 0],
  y_true: [0, 1, 0],
  y_pred: [1, 0, 0],
  cluster: [0, 0, 0],
  labels: ["a", "b"],
  n_rows: 3,
  n_errors: 2,
};

/** jsdom has no canvas, so this records the circles instead of drawing them. */
function record({ view = wholeMap(600, 400), highlighted = undefined as number | undefined, selected = undefined as number | undefined } = {}) {
  type Circle = { radius: number; fill: string | undefined; alpha: number };
  const circles: Circle[] = [];
  let path: Circle[] = [];
  const context = {
    globalAlpha: 1,
    fillStyle: "",
    beginPath: () => (path = []),
    moveTo: () => undefined,
    fillRect: () => undefined,
    arc: (_x: number, _y: number, radius: number) => {
      const circle: Circle = { radius, fill: undefined, alpha: 0 };
      path.push(circle);
      circles.push(circle);
    },
    fill: () => path.forEach((circle) => (circle.fill = context.fillStyle)),
    stroke: () => path.forEach((circle) => (circle.alpha = context.globalAlpha)),
  };
  const look = { colourBy: "y_true" as const, grouping: groupLabels(POINTS, "y_true"), highlighted };
  drawMap(context as unknown as CanvasRenderingContext2D, view, POINTS, look, COLOURS, selected);
  return circles;
}

test("without colour, errors still differ: larger, solid and on top", () => {
  const [correct, ...errors] = record();
  expect(correct?.fill).toBeUndefined();
  expect(errors).toHaveLength(2);
  for (const error of errors) {
    expect(error.fill).toBeDefined();
    expect(error.radius).toBeGreaterThan(correct?.radius ?? Infinity);
  }
});

test("errors get the colour of their label", () => {
  expect(record().map((circle) => circle.fill)).toEqual([undefined, "blue", "orange"]);
});

test("highlighting a group fades the others and draws it last", () => {
  const [, faded, highlighted] = record({ highlighted: 0 });
  expect(highlighted).toMatchObject({ fill: "blue", alpha: 1 });
  expect(faded?.fill).toBe("orange");
  expect(faded?.alpha).toBeLessThan(0.2);
});

test("points outside the screen are skipped", () => {
  const zoomedIn: View = { ...zoomAt(wholeMap(600, 400), { x: 0, y: 0 }, 30), x: 2000, y: 2000 };
  expect(record({ view: zoomedIn })).toHaveLength(1);
});

test("the outline of a selected cluster goes under the points", () => {
  const circles = record({ selected: 0 });
  // A disc in the text colour with a smaller one in the background colour on it leaves a line.
  expect(circles.slice(0, 6).map(({ fill }) => fill)).toEqual([
    ...["black", "black", "black"],
    ...["white", "white", "white"],
  ]);
  expect(circles.slice(6).map(({ fill }) => fill)).toEqual([undefined, "blue", "orange"]);
  expect(record({ selected: 5 })).toHaveLength(3);
});
