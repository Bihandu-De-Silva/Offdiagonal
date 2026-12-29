import type { Points } from "./points";

const MAP_MAX = 4095;
const ERROR_RADIUS = 3;
const CORRECT_RADIUS = 2;
const MARGIN = 12; // keeps points on the edge of the map whole

export type Colours = { surface: string; correct: string; error: string };

type Size = { width: number; height: number };

/** Draws in CSS pixels. The caller scales the context for high-resolution screens. */
export function drawMap(
  context: CanvasRenderingContext2D,
  { width, height }: Size,
  points: Points,
  colours: Colours,
): void {
  // One scale for both directions, so the map isn't stretched.
  const scale = (Math.min(width, height) - 2 * MARGIN) / MAP_MAX;
  const left = (width - MAP_MAX * scale) / 2;
  const top = (height - MAP_MAX * scale) / 2;
  const screenX = (x: number) => left + x * scale;
  const screenY = (y: number) => top + y * scale;

  context.fillStyle = colours.surface;
  context.fillRect(0, 0, width, height);

  // Correct rows are small, faint rings and errors are large, solid discs, so they differ in
  // size and shape as well as colour. They go first, so they never cover an error.
  context.beginPath();
  points.x.forEach((x, point) => {
    if (points.error[point]) return;
    const [centreX, centreY] = [screenX(x), screenY(points.y[point] ?? 0)];
    context.moveTo(centreX + CORRECT_RADIUS, centreY);
    context.arc(centreX, centreY, CORRECT_RADIUS, 0, 2 * Math.PI);
  });
  context.globalAlpha = 0.45;
  context.strokeStyle = colours.correct;
  context.lineWidth = 1;
  context.stroke();
  context.globalAlpha = 1;

  // The outline in the background colour keeps neighbouring errors apart.
  context.strokeStyle = colours.surface;
  context.fillStyle = colours.error;
  points.x.forEach((x, point) => {
    if (!points.error[point]) return;
    context.beginPath();
    context.arc(screenX(x), screenY(points.y[point] ?? 0), ERROR_RADIUS, 0, 2 * Math.PI);
    context.fill();
    context.stroke();
  });
}

/** Colours come from CSS, which knows the host's theme. */
function readColours(canvas: HTMLCanvasElement): Colours {
  // Real properties, not variables: the browser turns whatever the host sent into plain colours.
  const { backgroundColor, color } = getComputedStyle(canvas);
  const error = getComputedStyle(document.documentElement).getPropertyValue("--error").trim();
  return { surface: backgroundColor, correct: color, error };
}

/** Fits the canvas to its box, sharp on screens with several pixels per CSS pixel, and draws. */
export function paint(canvas: HTMLCanvasElement, points: Points): void {
  const context = canvas.getContext("2d");
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!context || !width || !height) return;
  const ratio = window.devicePixelRatio;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawMap(context, { width, height }, points, readColours(canvas));
}
