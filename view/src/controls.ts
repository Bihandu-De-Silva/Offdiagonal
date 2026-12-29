import { panBy, zoomAt, type Position, type View } from "./transform";

const PIXELS_PER_LINE = 16; // some mice report the wheel in lines of text

/** How much to zoom for one wheel event. Scrolling up zooms in. */
export function wheelFactor({ deltaY, deltaMode, ctrlKey }: WheelEvent): number {
  const pixels = deltaMode === WheelEvent.DOM_DELTA_LINE ? deltaY * PIXELS_PER_LINE : deltaY;
  // Browsers report a pinch on a trackpad as Ctrl and the wheel, in much smaller steps.
  return Math.exp(-pixels * (ctrlKey ? 0.01 : 0.002));
}

/** Lets the user drag the map, and zoom it with the wheel. */
export function addMapControls(
  canvas: HTMLCanvasElement,
  change: (update: (view: View) => View) => void,
  wheelZooms: () => boolean,
): void {
  let last: Position | undefined;

  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !event.isPrimary) return;
    canvas.setPointerCapture(event.pointerId); // so the drag goes on outside the canvas
    last = { x: event.clientX, y: event.clientY };
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!last || !event.isPrimary) return;
    const [right, down] = [event.clientX - last.x, event.clientY - last.y];
    last = { x: event.clientX, y: event.clientY };
    change((view) => panBy(view, right, down));
  });
  // Also fires when the browser takes the pointer away, for example to scroll the chat.
  canvas.addEventListener("lostpointercapture", () => (last = undefined));

  canvas.addEventListener(
    "wheel",
    (event) => {
      // In the middle of a chat, the wheel has to keep scrolling the chat.
      if (!event.ctrlKey && !wheelZooms()) return;
      event.preventDefault();
      change((view) => zoomAt(view, { x: event.offsetX, y: event.offsetY }, wheelFactor(event)));
    },
    { passive: false },
  );
}
