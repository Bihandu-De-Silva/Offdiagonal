import type { ColourBy, Grouping } from "./groups";
import { FIXED, type Points } from "./points";
import { toScreen, type Position, type View } from "./transform";

const ERROR_RADIUS = 3;
const CORRECT_RADIUS = 2;
const FIXED_LINE = 1.75;
const FADED = 0.12;
/** Fainter than the errors, but still at least 3:1 against the background (WCAG AA). */
export const CORRECT_ALPHA = 0.75;

export type Colours = {
  surface: string;
  /** Correct rows, and errors in the "other" group. */
  neutral: string;
  /** What the user drew. */
  ink: string;
  groups: string[];
};

export type Look = {
  colourBy: ColourBy;
  grouping: Grouping;
  /** Only this group stands out. Nobody can tell 8 colours apart reliably without it. */
  highlighted: number | undefined;
};

/** What the user is drawing or has selected, on top of the map. */
export type Marks = Shape | { kind: "cluster"; cluster: number };

type Shape = { kind: "path" | "shape"; corners: Position[] };

/** Draws in CSS pixels. The caller scales the context for high-resolution screens. */
export function drawMap(
  context: CanvasRenderingContext2D,
  view: View,
  points: Points,
  look: Look,
  colours: Colours,
  selectedCluster?: number,
): void {
  context.fillStyle = colours.surface;
  context.fillRect(0, 0, view.width, view.height);

  const growth = pointGrowth(view);
  if (selectedCluster !== undefined) outlineCluster(context, view, points, selectedCluster, colours);

  /** Calls `mark` for the points on screen that are errors, or for those that are not. */
  function each(error: number, radius: number, mark: (x: number, y: number, n: number) => void) {
    for (let n = 0; n < points.x.length; n += 1) {
      if (points.error[n] !== error) continue;
      const { x, y } = toScreen(view, { x: points.x[n] ?? 0, y: points.y[n] ?? 0 });
      if (x < -radius || y < -radius || x > view.width + radius || y > view.height + radius) {
        continue;
      }
      mark(x, y, n);
    }
  }

  // Correct rows are small, faint rings and errors are larger, solid discs, so they differ in
  // size and shape as well as colour. They go first, so they never cover an error.
  const showsChange = look.colourBy === "change";
  const ring = CORRECT_RADIUS * growth;
  context.beginPath();
  each(0, ring, (x, y, n) => {
    if (showsChange && points.change[n] === FIXED) return;
    context.moveTo(x + ring, y);
    context.arc(x, y, ring, 0, 2 * Math.PI);
  });
  context.globalAlpha = look.highlighted === undefined ? CORRECT_ALPHA : 0.3;
  context.strokeStyle = colours.neutral;
  context.lineWidth = 1;
  context.stroke();

  // The outline in the background colour keeps neighbouring errors apart.
  const disc = ERROR_RADIUS * growth;
  context.strokeStyle = colours.surface;
  const drawErrors = (wanted: (group: number) => boolean, alpha: number) => {
    context.globalAlpha = alpha;
    each(1, disc, (x, y, n) => {
      const group = look.grouping.groupOf(points[look.colourBy][n] ?? -1);
      if (!wanted(group)) return;
      const colour = look.grouping.groups[group]?.colour ?? null;
      context.fillStyle = (colour !== null && colours.groups[colour]) || colours.neutral;
      context.beginPath();
      context.arc(x, y, disc, 0, 2 * Math.PI);
      context.fill();
      context.stroke();
    });
  };
  // The fixed ones are correct now, so they stay rings, as large and thick as an error is.
  if (showsChange) {
    const colour = look.grouping.groups[FIXED]?.colour ?? 0;
    context.globalAlpha = look.highlighted === undefined || look.highlighted === FIXED ? 1 : FADED;
    context.strokeStyle = colours.groups[colour] ?? colours.neutral;
    context.lineWidth = FIXED_LINE;
    context.beginPath();
    each(0, disc, (x, y, n) => {
      if (points.change[n] !== FIXED) return;
      context.moveTo(x + disc, y);
      context.arc(x, y, disc, 0, 2 * Math.PI);
    });
    context.stroke();
    context.strokeStyle = colours.surface;
    context.lineWidth = 1;
  }
  if (look.highlighted !== undefined) drawErrors((group) => group !== look.highlighted, FADED);
  drawErrors((group) => look.highlighted === undefined || group === look.highlighted, 1);
  context.globalAlpha = 1;
}

/**
 * One line around all points of a cluster that lie close together. It goes under the points: a
 * circle around each would cover them where they are crowded.
 */
function outlineCluster(
  context: CanvasRenderingContext2D,
  view: View,
  points: Points,
  selected: number,
  colours: Colours,
): void {
  const radius = (ERROR_RADIUS + 2) * pointGrowth(view);
  for (const [size, colour] of [[radius + 2, colours.ink], [radius, colours.surface]] as const) {
    context.fillStyle = colour;
    context.beginPath();
    points.cluster.forEach((cluster, n) => {
      if (cluster !== selected) return;
      const { x, y } = toScreen(view, { x: points.x[n] ?? 0, y: points.y[n] ?? 0 });
      context.moveTo(x + size, y);
      context.arc(x, y, size, 0, 2 * Math.PI);
    });
    context.fill();
  }
}

/** Points grow a little as you zoom in, but slower than the map, so crowded ones separate. */
function pointGrowth(view: View): number {
  return Math.min(view.zoom ** 0.25, 2);
}

export function drawMarks(
  context: CanvasRenderingContext2D,
  view: View,
  marks: Shape,
  colours: Colours,
): void {
  context.strokeStyle = colours.ink;
  context.lineWidth = 1.5;
  context.beginPath();
  for (const corner of marks.corners) {
    const { x, y } = toScreen(view, corner);
    context.lineTo(x, y);
  }
  context.closePath();
  context.fillStyle = colours.ink;
  context.globalAlpha = 0.08;
  context.fill("evenodd"); // the same rule as the server's, so a crossed shape looks right
  context.globalAlpha = 1;
  context.setLineDash(marks.kind === "path" ? [5, 4] : []);
  context.stroke();
  context.setLineDash([]);
}

/** Colours come from CSS, which knows the host's theme. */
function readColours(canvas: HTMLCanvasElement): Colours {
  // Real properties, not variables: the browser turns whatever the host sent into plain colours.
  const { backgroundColor, color } = getComputedStyle(canvas);
  const root = getComputedStyle(document.documentElement);
  const groups = [1, 2, 3, 4, 5, 6, 7, 8].map((n) => root.getPropertyValue(`--group-${n}`).trim());
  const ink = getComputedStyle(document.body).color;
  return { surface: backgroundColor, neutral: color, ink, groups };
}

/** Draws, sharp on screens with several pixels per CSS pixel. */
export function paint(
  canvas: HTMLCanvasElement,
  view: View,
  points: Points,
  look: Look,
  marks: Marks | undefined,
): void {
  const context = canvas.getContext("2d");
  if (!context) return;
  const ratio = window.devicePixelRatio;
  const [width, height] = [Math.round(view.width * ratio), Math.round(view.height * ratio)];
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const colours = readColours(canvas);
  const cluster = marks?.kind === "cluster" ? marks.cluster : undefined;
  drawMap(context, view, points, look, colours, cluster);
  if (marks && marks.kind !== "cluster") drawMarks(context, view, marks, colours);
}
