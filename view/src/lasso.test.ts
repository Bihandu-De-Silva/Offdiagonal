import { expect, test } from "vitest";
import { addStep, MAX_CORNERS, readGesture, simplify, type Shape } from "./lasso";
import {
  MAP_MAX,
  mapUnitsPerPixel,
  toScreen,
  wholeMap,
  zoomAt,
  type Position,
  type View,
} from "./transform";

const WHOLE = wholeMap(600, 400);

/** Draws through these places on the screen, as a mouse would: in many small steps. */
function drawOnScreen(view: View, places: [number, number][]) {
  const path: Position[] = [];
  places.forEach(([x, y], n) => {
    const [fromX, fromY] = places[n - 1] ?? [x, y];
    const steps = Math.max(Math.ceil(Math.hypot(x - fromX, y - fromY)), 1);
    for (let step = 1; step <= steps; step += 1) {
      const part = step / steps;
      addStep(view, path, { x: fromX + (x - fromX) * part, y: fromY + (y - fromY) * part });
    }
  });
  return { path, gesture: readGesture(view, path) };
}

function shapeOf(view: View, places: [number, number][]): Shape {
  const { gesture } = drawOnScreen(view, places);
  if (gesture.kind !== "shape") throw new Error(`Expected a shape, not ${gesture.kind}`);
  return gesture.points;
}

/** The area by the even-odd rule, sampled on a grid. The usual formula fails for crossed shapes. */
function contains(shape: Shape, x: number, y: number): boolean {
  return shape.reduce((inside, [x1, y1], n) => {
    const [x2, y2] = shape[(n + 1) % shape.length] ?? [x1, y1];
    if (y1 > y === y2 > y) return inside;
    return x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1 ? !inside : inside;
  }, false);
}

const SQUARE: [number, number][] = [
  [200, 100],
  [300, 100],
  [300, 200],
  [200, 200],
  [200, 103],
];

test("a square keeps its corners and little else", () => {
  expect(shapeOf(WHOLE, SQUARE).length).toBeLessThanOrEqual(6);
});

test("moving less than 3 pixels adds nothing", () => {
  const path: Position[] = [];
  const steps = [100, 102, 104].map((x) => addStep(WHOLE, path, { x, y: 100 }));
  expect(steps).toEqual([true, false, true]);
  expect(path).toHaveLength(2);
});

test("a scribble with thousands of corners is cut to what the server accepts", () => {
  const spiky = Array.from({ length: 1500 }, (_, n): [number, number] => {
    const angle = (n / 1500) * 2 * Math.PI;
    const radius = n % 2 ? 180 : 60;
    return [300 + radius * Math.cos(angle), 200 + radius * Math.sin(angle)];
  });
  const shape = shapeOf(WHOLE, spiky);
  expect(shape.length).toBeGreaterThan(MAX_CORNERS / 2);
  expect(shape.length).toBeLessThanOrEqual(MAX_CORNERS);
});

test("simplifying never moves the outline by more than the tolerance", () => {
  const circle = Array.from({ length: 400 }, (_, n) => ({
    x: 1000 * Math.cos((n / 400) * 2 * Math.PI),
    y: 1000 * Math.sin((n / 400) * 2 * Math.PI),
  }));
  const kept = simplify(circle, 10, 200);
  expect(kept.length).toBeLessThan(60);
  // The sides of the simplified circle dip inside the real one, by at most the tolerance.
  kept.forEach((a, n) => {
    const b = kept[(n + 1) % kept.length] ?? a;
    expect(Math.hypot((a.x + b.x) / 2, (a.y + b.y) / 2)).toBeGreaterThanOrEqual(989);
  });
});

test("a press without movement is a click, also with a shaky hand", () => {
  const still = drawOnScreen(WHOLE, [[250, 150]]);
  const shaky = drawOnScreen(WHOLE, [
    [250, 150],
    [253, 151],
    [250, 150],
  ]);
  expect(still.gesture).toEqual({ kind: "click", at: still.path[0] });
  expect(shaky.gesture.kind).toBe("click");
});

test("a line has no inside, whichever way it runs", () => {
  for (const end of [[400, 100], [200, 300], [400, 300]] as [number, number][]) {
    const there: [number, number][] = [[200, 100], end];
    const back: [number, number][] = [...there, [200, 100]];
    expect(drawOnScreen(WHOLE, there).gesture.kind).toBe("nothing");
    expect(drawOnScreen(WHOLE, back).gesture.kind).toBe("nothing");
  }
});

test("a shape drawn wholly outside the map is nothing", () => {
  // The canvas is wider than the map, so there is empty space to the left of it.
  const outside: [number, number][] = [
    [10, 100],
    [60, 100],
    [60, 200],
    [10, 200],
  ];
  expect(drawOnScreen(WHOLE, outside).gesture.kind).toBe("nothing");
});

test("a lasso past the edge of the map stays within the server's range", () => {
  const everything: [number, number][] = [
    [-50, -50],
    [700, -50],
    [700, 500],
    [-50, 500],
  ];
  const shape = shapeOf(WHOLE, everything);
  expect(shape.flat().every((value) => value >= 0 && value <= MAP_MAX)).toBe(true);
  expect(contains(shape, 1, 1)).toBe(true);
  expect(contains(shape, MAP_MAX - 1, MAP_MAX - 1)).toBe(true);
});

test("a figure eight is a shape, although its two halves cancel out in the area formula", () => {
  const eight: [number, number][] = [
    [200, 100],
    [400, 300],
    [400, 100],
    [200, 300],
    [200, 103],
  ];
  const shape = shapeOf(WHOLE, eight);
  const centre = (x: number, y: number) => {
    const units = mapUnitsPerPixel(WHOLE);
    return [WHOLE.x + (x - 300) * units, WHOLE.y + (y - 200) * units] as const;
  };
  expect(contains(shape, ...centre(230, 200))).toBe(true); // left half
  expect(contains(shape, ...centre(370, 200))).toBe(true); // right half
  expect(contains(shape, ...centre(300, 130))).toBe(false); // above the crossing
});

test("the same area drawn zoomed in and zoomed out gives the same shape", () => {
  const zoomedIn = zoomAt(WHOLE, { x: 250, y: 150 }, 6);
  const area: Position[] = [
    { x: 1500, y: 1300 },
    { x: 1700, y: 1350 },
    { x: 1650, y: 1550 },
    { x: 1480, y: 1500 },
  ];
  const [small, large] = [WHOLE, zoomedIn].map((view) =>
    shapeOf(
      view,
      [...area, ...area.slice(0, 1)].map((corner): [number, number] => {
        const { x, y } = toScreen(view, corner);
        return [x, y];
      }),
    ),
  );
  // One pixel is about 11 map units on the whole map, so allow for the 3 pixel steps.
  let different = 0;
  let inside = 0;
  for (let x = 1400; x < 1800; x += 5) {
    for (let y = 1200; y < 1650; y += 5) {
      const [a, b] = [contains(small ?? [], x, y), contains(large ?? [], x, y)];
      if (a !== b) different += 1;
      if (b) inside += 1;
    }
  }
  expect(inside).toBeGreaterThan(1000);
  expect(different / inside).toBeLessThan(0.15);
});

test("zooming while drawing keeps the start of the path in place", () => {
  const path: Position[] = [];
  addStep(WHOLE, path, { x: 200, y: 100 });
  const start = { ...path[0] };
  addStep(zoomAt(WHOLE, { x: 300, y: 200 }, 4), path, { x: 300, y: 200 });
  expect(path[0]).toEqual(start);
  expect(path[1]).toEqual({ x: MAP_MAX / 2, y: MAP_MAX / 2 });
});
