import { expect, test } from "vitest";
import {
  MAP_MAX,
  MAX_ZOOM,
  panBy,
  toMap,
  toMapUnits,
  toScreen,
  wholeMap,
  zoomAt,
  type View,
} from "./transform";

const PLACES = [0, 1, 1000, 2047, 2048, 3333, MAP_MAX];

/** Different shapes of screen, at every zoom, looking at different places. */
function* views(): Generator<View> {
  for (const [width, height] of [[720, 360], [331, 907], [1600, 1200]] as const) {
    for (let zoom = 1; zoom <= MAX_ZOOM; zoom *= 1.7) {
      for (const x of PLACES) yield { width, height, zoom, x, y: MAP_MAX - x };
    }
  }
}

test("map units survive the trip to the screen and back at any zoom", () => {
  for (const view of views()) {
    for (const x of PLACES) {
      for (const y of PLACES) {
        expect(toMapUnits(view, toScreen(view, { x, y }))).toEqual({ x, y });
      }
    }
  }
});

test("a screen position is never more than one unit off after rounding", () => {
  for (const view of views()) {
    for (const screen of [{ x: 100.3, y: 57 }, { x: view.width / 2, y: view.height / 2 }]) {
      const exact = toMap(view, screen);
      if (Math.min(exact.x, exact.y) < 0 || Math.max(exact.x, exact.y) > MAP_MAX) continue;
      const units = toMapUnits(view, screen);
      expect(Math.abs(units.x - exact.x)).toBeLessThanOrEqual(1);
      expect(Math.abs(units.y - exact.y)).toBeLessThanOrEqual(1);
    }
  }
});

test("positions outside the map become the nearest ones the server accepts", () => {
  const view = wholeMap(720, 360);
  expect(toMapUnits(view, { x: -50, y: 9999 })).toEqual({ x: 0, y: MAP_MAX });
});

test("the whole map fits on the screen and is not stretched", () => {
  const view = wholeMap(720, 360);
  const start = toScreen(view, { x: 0, y: 0 });
  const end = toScreen(view, { x: MAP_MAX, y: MAP_MAX });
  expect(end.x - start.x).toBeCloseTo(end.y - start.y);
  expect(start.y).toBeGreaterThan(0);
  expect(end.y).toBeLessThan(360);
});

test("zooming keeps the point under the pointer in place", () => {
  const view = wholeMap(720, 360);
  const pointer = { x: 400, y: 120 };
  const before = toMap(view, pointer);
  const after = toMap(zoomAt(view, pointer, 5), pointer);
  expect(after.x).toBeCloseTo(before.x);
  expect(after.y).toBeCloseTo(before.y);
});

test("zoom stops at the whole map and at the maximum", () => {
  const view = wholeMap(720, 360);
  expect(zoomAt(view, { x: 0, y: 0 }, 0.01).zoom).toBe(1);
  expect(zoomAt(view, { x: 0, y: 0 }, 1e9).zoom).toBe(MAX_ZOOM);
});

test("dragging moves the map with the pointer, but never off the screen", () => {
  const view = zoomAt(wholeMap(720, 360), { x: 360, y: 180 }, 4);
  const place = { x: 2000, y: 2000 };
  const before = toScreen(view, place);
  const after = toScreen(panBy(view, 30, -20), place);
  expect(after.x - before.x).toBeCloseTo(30);
  expect(after.y - before.y).toBeCloseTo(-20);

  const far = panBy(view, 1e6, 1e6);
  expect([far.x, far.y]).toEqual([0, 0]);
});
