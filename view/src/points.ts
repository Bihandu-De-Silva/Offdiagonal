import type { Position } from "./transform";

/** What get_map_points returns. Entry n of every list describes the same point. */
export type Page = {
  kind: "text" | "image";
  x: number[];
  y: number[];
  /** 1 for a wrong prediction, 0 for a correct one. Errors come first. */
  error: number[];
  /** Position in `labels`, or -1 for a label that isn't listed. */
  y_true: number[];
  y_pred: number[];
  cluster: number[];
  labels: string[];
  /** The whole explore half, including rows that were not sent. */
  n_rows: number;
  n_errors: number;
  next_cursor: number | null;
  /** 1 if the older model was wrong, 0 if right, -1 for a row it doesn't have. Often empty. */
  was_error: number[];
};

/** Places in CHANGES, or -1 for a row that both models get right. */
export const STILL_WRONG = 0;
export const NEWLY_WRONG = 1;
export const FIXED = 2;
export const NOT_COMPARED = 3;

export type Points = Omit<Page, "next_cursor" | "was_error"> & {
  /** What happened to each point since the older model. Empty if there is none. */
  change: number[];
};

function changeOf(error: number, before: number): number {
  if (error) return before < 0 ? NOT_COMPARED : before ? STILL_WRONG : NEWLY_WRONG;
  return before === 1 ? FIXED : -1;
}

/**
 * Loads every error, every one that was fixed since the older model, and as many of the other
 * correct rows as fit on the last page.
 *
 * One page is enough for up to 4,000 errors. More correct rows would only make the map slower
 * and harder to read.
 */
export async function loadPoints(fetchPage: (cursor: number) => Promise<Page>): Promise<Points> {
  const { next_cursor, was_error, ...points } = await fetchPage(0);
  let cursor = next_cursor;
  let before = was_error;
  while (cursor !== null && (points.error.at(-1) === 1 || before.at(-1) === 1)) {
    const page = await fetchPage(cursor);
    points.x = points.x.concat(page.x);
    points.y = points.y.concat(page.y);
    points.error = points.error.concat(page.error);
    points.y_true = points.y_true.concat(page.y_true);
    points.y_pred = points.y_pred.concat(page.y_pred);
    points.cluster = points.cluster.concat(page.cluster);
    before = before.concat(page.was_error);
    cursor = page.next_cursor;
  }
  return { ...points, change: before.map((was, n) => changeOf(points.error[n] ?? 0, was)) };
}

const count = (value: number) => value.toLocaleString("en");

export function describeNumbers({ n_rows, n_errors }: Points): string {
  const share = n_rows ? ` (${((100 * n_errors) / n_rows).toFixed(1)}%)` : "";
  return `${count(n_rows)} rows, ${count(n_errors)} errors${share}`;
}

/** A second line, if there is an older model. All of these are on the map, so they can be counted. */
export function describeChange({ change }: Points): string[] {
  if (!change.length) return [];
  const times = (kind: number) => count(change.filter((one) => one === kind).length);
  return [
    `Since the older model: ${times(FIXED)} fixed, ${times(NEWLY_WRONG)} newly wrong, ` +
      `${times(STILL_WRONG)} still wrong`,
  ];
}

/** Says so when the map shows only some of the correct rows, or it would mislead. */
export function describeCorrect(points: Points): string {
  // The fixed ones are all there, and have a mark of their own. The others are a sample.
  const fixed = points.change.filter((one) => one === FIXED).length;
  const shown = points.error.filter((error) => error === 0).length - fixed;
  const total = points.n_rows - points.n_errors - fixed;
  return shown < total ? `correct (sample: ${count(shown)} of ${count(total)})` : "correct";
}

/** The cluster of the drawn point nearest to a place, or undefined if nothing is in a cluster. */
export function nearestCluster(points: Points, at: Position): number | undefined {
  let nearest = Infinity;
  let found: number | undefined;
  points.cluster.forEach((cluster, n) => {
    if (cluster < 0) return;
    const away = Math.hypot((points.x[n] ?? 0) - at.x, (points.y[n] ?? 0) - at.y);
    if (away < nearest) [nearest, found] = [away, cluster];
  });
  return found;
}
