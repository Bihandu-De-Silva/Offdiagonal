/** Map positions are whole numbers from 0 to MAP_MAX, the units the server uses. */
export const MAP_MAX = 4095;
export const MAX_ZOOM = 64;
const MARGIN = 12; // pixels, so points on the edge of the map are drawn whole

/** What part of the map is on screen. Screen positions are CSS pixels from the canvas corner. */
export type View = {
  width: number;
  height: number;
  /** 1 shows the whole map. */
  zoom: number;
  /** The map position in the middle of the screen. */
  x: number;
  y: number;
};

export type Position = { x: number; y: number };

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

export function wholeMap(width: number, height: number): View {
  return { width, height, zoom: 1, x: MAP_MAX / 2, y: MAP_MAX / 2 };
}

/** Pixels per map unit. The same in both directions, so the map is never stretched. */
function scale({ width, height, zoom }: View): number {
  return (Math.max(Math.min(width, height) - 2 * MARGIN, 1) / MAP_MAX) * zoom;
}

export function toScreen(view: View, map: Position): Position {
  const pixels = scale(view);
  return {
    x: view.width / 2 + (map.x - view.x) * pixels,
    y: view.height / 2 + (map.y - view.y) * pixels,
  };
}

/** The exact map position. It can lie between units, or outside the map. */
export function toMap(view: View, screen: Position): Position {
  const pixels = scale(view);
  return {
    x: view.x + (screen.x - view.width / 2) / pixels,
    y: view.y + (screen.y - view.height / 2) / pixels,
  };
}

/** The nearest position the server accepts: whole units, inside the map. */
export function nearestUnits({ x, y }: Position): Position {
  return { x: clamp(Math.round(x), 0, MAP_MAX), y: clamp(Math.round(y), 0, MAP_MAX) };
}

export function toMapUnits(view: View, screen: Position): Position {
  return nearestUnits(toMap(view, screen));
}

export function mapUnitsPerPixel(view: View): number {
  return 1 / scale(view);
}

/** Keeps the middle of the screen on the map, so the points can't be lost. */
function keepOnMap(view: View): View {
  return { ...view, x: clamp(view.x, 0, MAP_MAX), y: clamp(view.y, 0, MAP_MAX) };
}

export function panBy(view: View, right: number, down: number): View {
  const pixels = scale(view);
  return keepOnMap({ ...view, x: view.x - right / pixels, y: view.y - down / pixels });
}

/** Zooms so that whatever is under `screen` stays under it. */
export function zoomAt(view: View, screen: Position, factor: number): View {
  const zoomed = { ...view, zoom: clamp(view.zoom * factor, 1, MAX_ZOOM) };
  const before = toMap(view, screen);
  const after = toMap(zoomed, screen);
  return keepOnMap({
    ...zoomed,
    x: zoomed.x + before.x - after.x,
    y: zoomed.y + before.y - after.y,
  });
}
