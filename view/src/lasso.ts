import {
  mapUnitsPerPixel,
  nearestUnits,
  toMap,
  toScreen,
  type Position,
  type View,
} from "./transform";

/** The server refuses more corners than this. */
export const MAX_CORNERS = 200;
const STEP = 3; // pixels to move before another corner is recorded
const CLICK = 5; // pixels a hand may shake during a click

export type Shape = [x: number, y: number][];

export type Gesture =
  | { kind: "shape"; points: Shape }
  | { kind: "click"; at: Position }
  /** A line or a dot: it has no inside. */
  | { kind: "nothing" };

/**
 * Adds where the pointer is to the path, and returns whether it had moved far enough for that.
 *
 * The path is kept in map positions, not pixels, so it stays in place if the map is zoomed while
 * someone is drawing.
 */
export function addStep(view: View, path: Position[], pointer: Position): boolean {
  const last = path.at(-1);
  if (last) {
    const { x, y } = toScreen(view, last);
    if (Math.hypot(pointer.x - x, pointer.y - y) < STEP) return false;
  }
  path.push(toMap(view, pointer));
  return true;
}

/** Decides what a finished path means. */
export function readGesture(view: View, path: Position[]): Gesture {
  const start = path[0];
  if (!start) return { kind: "nothing" };
  const reach = CLICK * mapUnitsPerPixel(view);
  if (path.every(({ x, y }) => Math.hypot(x - start.x, y - start.y) < reach)) {
    return { kind: "click", at: start };
  }

  // Half a pixel can't be seen, so corners that matter less than that are dropped.
  const corners = simplify(path, mapUnitsPerPixel(view) / 2, MAX_CORNERS);
  const points = corners
    .map(nearestUnits)
    .filter(({ x, y }, n, all) => {
      const before = all.at(n - 1);
      return all.length === 1 || x !== before?.x || y !== before.y;
    })
    .map(({ x, y }): [number, number] => [x, y]);
  return hasInside(points) ? { kind: "shape", points } : { kind: "nothing" };
}

/**
 * Ramer-Douglas-Peucker for a closed shape: keeps the corners that stick out more than
 * `tolerance` from the line between their neighbours. The ones that stick out most are kept
 * first, so when `limit` is reached, what is missing is the finest detail.
 */
export function simplify(path: Position[], tolerance: number, limit: number): Position[] {
  const first = path[0];
  if (!first || path.length < 3) return path;
  const closed = [...path, first];

  /** The corner between two others that is farthest from the line that joins them. */
  function widest(from: number, to: number): Part {
    const [start, end] = [closed[from] ?? first, closed[to] ?? first] as [Position, Position];
    const part: Part = { from, to, corner: from, away: 0 };
    for (let n = from + 1; n < to; n += 1) {
      const away = distanceToLine(closed[n] ?? start, start, end);
      if (away > part.away) [part.corner, part.away] = [n, away];
    }
    return part;
  }

  // The whole closed path runs from the start to the start, so its first split is the corner
  // farthest from there.
  const parts = [widest(0, closed.length - 1)];
  const keep = new Set([0]);
  while (keep.size < limit) {
    const next = parts.reduce((a, b) => (b.away > a.away ? b : a));
    if (next.away <= tolerance) break;
    keep.add(next.corner);
    parts.splice(
      parts.indexOf(next),
      1,
      widest(next.from, next.corner),
      widest(next.corner, next.to),
    );
  }
  return path.filter((_, n) => keep.has(n));
}

type Part = { from: number; to: number; corner: number; away: number };

function distance(a: Position, b: Position): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** To the nearest place on the line from `start` to `end`, which may be one place. */
function distanceToLine(corner: Position, start: Position, end: Position): number {
  const [dx, dy] = [end.x - start.x, end.y - start.y];
  const length = dx * dx + dy * dy;
  if (length === 0) return distance(corner, start);
  const along = ((corner.x - start.x) * dx + (corner.y - start.y) * dy) / length;
  const nearest = Math.min(Math.max(along, 0), 1);
  return distance(corner, { x: start.x + nearest * dx, y: start.y + nearest * dy });
}

/**
 * Whether the corners are not all on one line.
 *
 * Adding up the area would be simpler, but the two halves of a figure eight cancel out to zero.
 */
function hasInside(points: Shape): boolean {
  const [first] = points;
  const second = points.find(([x, y]) => x !== first?.[0] || y !== first[1]);
  if (!first || !second) return false;
  const [dx, dy] = [second[0] - first[0], second[1] - first[1]];
  return points.some(([x, y]) => (x - first[0]) * dy !== (y - first[1]) * dx);
}
