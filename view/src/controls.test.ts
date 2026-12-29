import { expect, test } from "vitest";
import { addMapControls, wheelFactor } from "./controls";
import { wholeMap, type View } from "./transform";

function scroll(wheelZooms: boolean, options: WheelEventInit): { event: WheelEvent; view: View } {
  const canvas = document.createElement("canvas");
  let view = wholeMap(600, 400);
  addMapControls(canvas, (update) => (view = update(view)), () => wheelZooms);
  const event = new WheelEvent("wheel", { deltaY: -100, cancelable: true, ...options });
  canvas.dispatchEvent(event);
  return { event, view };
}

test("in the chat, the wheel scrolls the chat unless Ctrl is held", () => {
  const plain = scroll(false, {});
  expect(plain.view.zoom).toBe(1);
  expect(plain.event.defaultPrevented).toBe(false);
  expect(scroll(false, { ctrlKey: true }).view.zoom).toBeGreaterThan(1);
});

test("in the large view, the wheel zooms", () => {
  const { event, view } = scroll(true, {});
  expect(view.zoom).toBeGreaterThan(1);
  expect(event.defaultPrevented).toBe(true);
});

test("zooming in and out by the same amount cancels out", () => {
  const up = wheelFactor(new WheelEvent("wheel", { deltaY: -120 }));
  const down = wheelFactor(new WheelEvent("wheel", { deltaY: 120 }));
  expect(up * down).toBeCloseTo(1);
});
