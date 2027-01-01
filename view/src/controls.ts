import { addStep, readGesture, type Gesture } from "./lasso";
import { panBy, zoomAt, type Position, type View } from "./transform";

const PIXELS_PER_LINE = 16; // some mice report the wheel in lines of text

export type Tool = "lasso" | "pan";

export type Controls = {
  view: () => View;
  change: (update: (view: View) => View) => void;
  tool: () => Tool;
  wheelZooms: () => boolean;
  /** The path drawn so far, or undefined once drawing has ended for whatever reason. */
  onPath: (path: Position[] | undefined) => void;
  onGesture: (gesture: Gesture) => void;
};

/** How much to zoom for one wheel event. Scrolling up zooms in. */
export function wheelFactor({ deltaY, deltaMode, ctrlKey }: WheelEvent): number {
  const pixels = deltaMode === WheelEvent.DOM_DELTA_LINE ? deltaY * PIXELS_PER_LINE : deltaY;
  // Browsers report a pinch on a trackpad as Ctrl and the wheel, in much smaller steps.
  return Math.exp(-pixels * (ctrlKey ? 0.01 : 0.002));
}

const KEY_STEP = 60; // pixels
const KEY_ZOOM = 1.6;

/** Lets the user move and zoom the map with the keyboard, while `map` has the focus. */
export function addMapKeys(
  map: HTMLElement,
  controls: Pick<Controls, "change"> & { reset: () => void },
): void {
  const middle = ({ width, height }: View) => ({ x: width / 2, y: height / 2 });
  const actions: Record<string, () => void> = {
    // The map moves the other way, so that more of it appears on the side of the arrow.
    ArrowLeft: () => controls.change((view) => panBy(view, KEY_STEP, 0)),
    ArrowRight: () => controls.change((view) => panBy(view, -KEY_STEP, 0)),
    ArrowUp: () => controls.change((view) => panBy(view, 0, KEY_STEP)),
    ArrowDown: () => controls.change((view) => panBy(view, 0, -KEY_STEP)),
    "+": () => controls.change((view) => zoomAt(view, middle(view), KEY_ZOOM)),
    "-": () => controls.change((view) => zoomAt(view, middle(view), 1 / KEY_ZOOM)),
    "0": controls.reset,
  };
  actions["="] = actions["+"] as () => void; // the same key without Shift on many keyboards
  map.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return; // these are the browser's
    const action = Object.hasOwn(actions, event.key) ? actions[event.key] : undefined;
    if (!action) return;
    event.preventDefault();
    action();
  });
}

/** Lets the user draw on the map or drag it, and zoom it with the wheel. */
export function addMapControls(canvas: HTMLCanvasElement, controls: Controls): void {
  let last: Position | undefined; // while dragging
  let path: Position[] | undefined; // while drawing
  const fingers = new Map<number, Position>();

  function drawTo(event: PointerEvent): void {
    if (path && addStep(controls.view(), path, place(event))) controls.onPath(path);
  }

  function stopDrawing(): void {
    if (!path) return;
    path = undefined;
    controls.onPath(undefined);
  }

  /** Zooms and moves the map so that it stays under both fingers. */
  function pinch(event: PointerEvent): void {
    const other = [...fingers].find(([id]) => id !== event.pointerId)?.[1];
    const before = fingers.get(event.pointerId);
    if (!other || !before) return;
    const now = place(event);
    fingers.set(event.pointerId, now);
    const apart = (finger: Position) => Math.max(Math.hypot(finger.x - other.x, finger.y - other.y), 1);
    const middle = { x: (now.x + other.x) / 2, y: (now.y + other.y) / 2 };
    controls.change((view) =>
      zoomAt(
        panBy(view, (now.x - before.x) / 2, (now.y - before.y) / 2),
        middle,
        apart(now) / apart(before),
      ),
    );
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "touch" && fingers.size < 2) {
      fingers.set(event.pointerId, place(event));
      if (fingers.size === 2) {
        // The first finger wasn't drawing or dragging after all.
        canvas.setPointerCapture(event.pointerId);
        last = undefined;
        stopDrawing();
        return;
      }
    }
    if (event.button !== 0 || !event.isPrimary) return;
    canvas.setPointerCapture(event.pointerId); // so the movement goes on outside the canvas
    if (controls.tool() === "lasso") {
      path = [];
      drawTo(event);
    } else {
      last = { x: event.clientX, y: event.clientY };
    }
  });
  canvas.addEventListener("pointermove", (event) => {
    if (fingers.size === 2) {
      pinch(event);
      return;
    }
    if (fingers.has(event.pointerId)) fingers.set(event.pointerId, place(event));
    if (!event.isPrimary) return;
    drawTo(event);
    if (!last) return;
    const [right, down] = [event.clientX - last.x, event.clientY - last.y];
    last = { x: event.clientX, y: event.clientY };
    controls.change((view) => panBy(view, right, down));
  });
  canvas.addEventListener("pointerup", (event) => {
    if (!event.isPrimary || !path) return;
    const gesture = readGesture(controls.view(), path);
    stopDrawing();
    controls.onGesture(gesture);
  });
  // After every pointerup, and also when the browser takes the pointer away, for example to
  // scroll the chat. A shape cut off like that was never finished, so it is dropped.
  canvas.addEventListener("lostpointercapture", (event) => {
    fingers.delete(event.pointerId);
    last = undefined;
    stopDrawing();
  });
  window.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !path) return;
    event.preventDefault();
    stopDrawing();
  });

  canvas.addEventListener(
    "wheel",
    (event) => {
      // In the middle of a chat, the wheel has to keep scrolling the chat.
      if (!event.ctrlKey && !controls.wheelZooms()) return;
      event.preventDefault();
      controls.change((view) => zoomAt(view, place(event), wheelFactor(event)));
    },
    { passive: false },
  );
}

function place(event: MouseEvent): Position {
  return { x: event.offsetX, y: event.offsetY };
}
