import { expect, test } from "vitest";
import { FIXED, NEWLY_WRONG, NOT_COMPARED, STILL_WRONG, describeChange, describeCorrect, describeNumbers, loadPoints, nearestCluster, type Page } from "./points";

/** A server with `errors` wrong and `correct` right rows. x is the row's place in the order. */
function server(errors: number, correct: number, pageSize: number, fixed = 0) {
  const asked: number[] = [];
  const fetchPage = (cursor: number): Promise<Page> => {
    asked.push(cursor);
    const total = errors + correct;
    const x = Array.from({ length: total }, (_, row) => row).slice(cursor, cursor + pageSize);
    const zeros = x.map(() => 0);
    return Promise.resolve({
      kind: "text",
      x,
      y: zeros,
      error: x.map((row) => (row < errors ? 1 : 0)),
      y_true: zeros,
      y_pred: zeros,
      cluster: zeros,
      labels: ["a"],
      n_rows: total,
      n_errors: errors,
      was_error: fixed ? x.map((row) => (row >= errors && row < errors + fixed ? 1 : 0)) : [],
      next_cursor: cursor + pageSize < total ? cursor + pageSize : null,
    });
  };
  return { asked, fetchPage };
}

test("stops after the first page when it already holds every error", async () => {
  const { asked, fetchPage } = server(3, 100, 10);
  const points = await loadPoints(fetchPage);
  expect(asked).toEqual([0]);
  expect(points.x).toHaveLength(10);
  expect(describeCorrect(points)).toBe("correct (sample: 7 of 100)");
});

test("keeps loading until every error has arrived", async () => {
  const { asked, fetchPage } = server(20, 5, 10);
  const points = await loadPoints(fetchPage);
  expect(asked).toEqual([0, 10, 20]);
  expect(points.x).toEqual(Array.from({ length: 25 }, (_, row) => row));
  expect(points.y).toHaveLength(25);
  expect(points.cluster).toHaveLength(25);
  expect(describeCorrect(points)).toBe("correct");
});

test("describes the whole explore half, not only what is drawn", async () => {
  expect(describeNumbers(await loadPoints(server(210, 1291, 100).fetchPage))).toBe(
    "1,501 rows, 210 errors (14.0%)",
  );
  expect(describeNumbers(await loadPoints(server(0, 0, 10).fetchPage))).toBe("0 rows, 0 errors");
});

test("a click finds the cluster of the nearest point that is in one", async () => {
  const points = await loadPoints(server(3, 0, 10).fetchPage); // at x = 0, 1 and 2
  points.cluster = [7, -1, 4];
  expect(nearestCluster(points, { x: -50, y: 0 })).toBe(7);
  expect(nearestCluster(points, { x: 1.2, y: 0 })).toBe(4);
  points.cluster = [-1, -1, -1];
  expect(nearestCluster(points, { x: 0, y: 0 })).toBeUndefined();
});

test("every fixed error is loaded too, and is not part of the sample", async () => {
  const { asked, fetchPage } = server(4, 30, 10, 12);
  const points = await loadPoints(fetchPage);
  expect(asked).toEqual([0, 10]);
  expect(describeChange(points)).toEqual([
    "Since the older model: 12 fixed, 4 newly wrong, 0 still wrong",
  ]);
  expect(describeCorrect(points)).toBe("correct (sample: 4 of 18)");
});

test("each point says what happened since the older model", async () => {
  const page: Page = { ...(await server(3, 3, 10).fetchPage(0)), was_error: [1, 0, -1, 1, 0, -1] };
  const points = await loadPoints(() => Promise.resolve(page));
  expect(points.change).toEqual([STILL_WRONG, NEWLY_WRONG, NOT_COMPARED, FIXED, -1, -1]);
  const alone = await loadPoints(server(3, 3, 10).fetchPage);
  expect([alone.change, describeChange(alone)]).toEqual([[], []]);
});
