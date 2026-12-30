import { beforeEach, expect, test, vi } from "vitest";
import { addMapControls, wheelFactor, type Tool } from "./controls";
import type { Gesture } from "./lasso";
import { wholeMap, type View } from "./transform";

let canvas: HTMLCanvasElement;
let view: View;
let tool: Tool;
let wheelZooms: boolean;
let gestures: Gesture[];
const onPath = vi.fn();

beforeEach(() => {
  canvas = document.createElement("canvas");
  canvas.setPointerCapture = () => undefined; // jsdom has none
  view = wholeMap(600, 400);
  tool = "lasso";
  wheelZooms = true;
  gestures = [];
  onPath.mockReset();
  addMapControls(canvas, {
    view: () => view,
    change: (update) => (view = update(view)),
    tool: () => tool,
    wheelZooms: () => wheelZooms,
    onPath,
    onGesture: (gesture) => gestures.push(gesture),
  });
});

function scroll(options: WheelEventInit): WheelEvent {
  const event = new WheelEvent("wheel", { deltaY: -100, cancelable: true, ...options });
  canvas.dispatchEvent(event);
  return event;
}

function pointer(type: string, x = 0, y = 0): void {
  const event = new PointerEvent(type, { isPrimary: true, clientX: x, clientY: y });
  // jsdom does no layout, so it leaves these at 0.
  Object.defineProperties(event, { offsetX: { value: x }, offsetY: { value: y } });
  canvas.dispatchEvent(event);
}

function drag(...places: [number, number][]): void {
  places.forEach(([x, y], n) => pointer(n === 0 ? "pointerdown" : "pointermove", x, y));
}

const TRIANGLE: [number, number][] = [
  [200, 100],
  [300, 100],
  [250, 200],
];

test("in the chat, the wheel scrolls the chat unless Ctrl is held", () => {
  wheelZooms = false;
  expect(scroll({}).defaultPrevented).toBe(false);
  expect(view.zoom).toBe(1);
  scroll({ ctrlKey: true });
  expect(view.zoom).toBeGreaterThan(1);
});

test("in the large view, the wheel zooms", () => {
  expect(scroll({}).defaultPrevented).toBe(true);
  expect(view.zoom).toBeGreaterThan(1);
});

test("zooming in and out by the same amount cancels out", () => {
  const up = wheelFactor(new WheelEvent("wheel", { deltaY: -120 }));
  const down = wheelFactor(new WheelEvent("wheel", { deltaY: 120 }));
  expect(up * down).toBeCloseTo(1);
});

test("with the lasso, dragging draws and the map stays where it is", () => {
  const before = view;
  drag(...TRIANGLE);
  expect(onPath).toHaveBeenLastCalledWith(expect.objectContaining({ length: 3 }));
  pointer("pointerup");
  expect(gestures).toEqual([{ kind: "shape", points: expect.anything() as unknown }]);
  expect(onPath).toHaveBeenLastCalledWith(undefined);
  expect(view).toBe(before);
});

test("with pan, dragging moves the map and draws nothing", () => {
  tool = "pan";
  const before = view;
  drag(...TRIANGLE);
  pointer("pointerup");
  expect(view.x).toBeLessThan(before.x);
  expect(onPath).not.toHaveBeenCalled();
  expect(gestures).toEqual([]);
});

test("Escape drops the shape, and the rest of that drag draws nothing", () => {
  drag(...TRIANGLE);
  const escape = new KeyboardEvent("keydown", { key: "Escape", cancelable: true });
  window.dispatchEvent(escape);
  expect(escape.defaultPrevented).toBe(true);
  expect(onPath).toHaveBeenLastCalledWith(undefined);
  pointer("pointermove", 100, 300);
  pointer("pointerup");
  expect(gestures).toEqual([]);
});

test("Escape is left to the chat app when nothing is being drawn", () => {
  const escape = new KeyboardEvent("keydown", { key: "Escape", cancelable: true });
  window.dispatchEvent(escape);
  expect(escape.defaultPrevented).toBe(false);
});

test("a shape is dropped when the browser takes the pointer away", () => {
  drag(...TRIANGLE);
  pointer("lostpointercapture");
  pointer("pointerup");
  expect(gestures).toEqual([]);
  expect(onPath).toHaveBeenLastCalledWith(undefined);
});
