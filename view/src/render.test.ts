import { expect, test } from "vitest";
import { groupLabels, type ColourBy } from "./groups";
import type { Points } from "./points";
import { drawMap } from "./render";
import { wholeMap, zoomAt, type View } from "./transform";

const COLOURS = { surface: "white", neutral: "grey", ink: "black", groups: ["blue", "orange"] };

// An error with true label 0, an error with true label 1, and a correct row.
const POINTS: Points = {
  kind: "text",
  x: [1000, 2000, 3000],
  y: [1000, 2000, 3000],
  error: [1, 1, 0],
  y_true: [0, 1, 0],
  y_pred: [1, 0, 0],
  cluster: [0, 0, 0],
  labels: ["a", "b"],
  n_rows: 3,
  n_errors: 2,
  change: [],
};

/** jsdom has no canvas, so this records the circles instead of drawing them. */
function record({ points = POINTS, colourBy = "y_true" as ColourBy, view = wholeMap(600, 400), highlighted = undefined as number | undefined, selected = undefined as number | undefined } = {}) {
  type Circle = { radius: number; fill: string | undefined; line?: string; alpha: number };
  const circles: Circle[] = [];
  let path: Circle[] = [];
  const context = {
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    beginPath: () => (path = []),
    moveTo: () => undefined,
    fillRect: () => undefined,
    arc: (_x: number, _y: number, radius: number) => {
      const circle: Circle = { radius, fill: undefined, alpha: 0 };
      path.push(circle);
      circles.push(circle);
    },
    fill: () => path.forEach((circle) => (circle.fill = context.fillStyle)),
    stroke: () => path.forEach((circle) => {
        circle.alpha = context.globalAlpha;
        circle.line = context.strokeStyle;
      }),
  };
  const look = { colourBy, grouping: groupLabels(points, colourBy), highlighted };
  drawMap(context as unknown as CanvasRenderingContext2D, view, points, look, COLOURS, selected);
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

test("a fixed error is a ring in its own colour, but only when changes are shown", () => {
  const points = { ...POINTS, change: [0, 1, 2] };
  const colours = { points, colourBy: "change" as const };
  const [fixed, ...errors] = record(colours);
  expect(fixed).toMatchObject({ fill: undefined, line: "grey", alpha: 1 }); // the palette here has 2
  expect(fixed?.radius).toBe(errors[0]?.radius);
  expect(errors.map(({ fill }) => fill)).toEqual(["blue", "grey"]);
  expect(record({ ...colours, highlighted: 0 })[0]?.alpha).toBeLessThan(0.2);
  expect(record({ ...colours, highlighted: 2 })[0]?.alpha).toBe(1);
  expect(record({ points })[0]?.radius).toBeLessThan(errors[0]?.radius ?? 0);
});
