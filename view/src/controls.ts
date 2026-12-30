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

/** Lets the user draw on the map or drag it, and zoom it with the wheel. */
export function addMapControls(canvas: HTMLCanvasElement, controls: Controls): void {
  let last: Position | undefined; // while dragging
  let path: Position[] | undefined; // while drawing

  function drawTo(event: PointerEvent): void {
    if (path && addStep(controls.view(), path, place(event))) controls.onPath(path);
  }

  function stopDrawing(): void {
    if (!path) return;
    path = undefined;
    controls.onPath(undefined);
  }

  canvas.addEventListener("pointerdown", (event) => {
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
  canvas.addEventListener("lostpointercapture", () => {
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
