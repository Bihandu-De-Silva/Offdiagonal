import { expect, test } from "vitest";
import { groupLabels, MAX_GROUPS } from "./groups";
import type { Points } from "./points";

/** One error per label, each predicted as the next label. */
function points(labels: number): Points {
  const numbers = Array.from({ length: labels }, (_, label) => label);
  return {
    x: numbers,
    y: numbers,
    error: numbers.map(() => 1),
    y_true: numbers,
    y_pred: numbers.map((label) => (label + 1) % labels),
    cluster: numbers,
    labels: numbers.map((label) => `label ${label}`),
    n_rows: labels,
    n_errors: labels,
  };
}

test("up to 8 labels each get their own colour", () => {
  const { groups } = groupLabels(points(MAX_GROUPS), "y_true");
  expect(groups.map((group) => group.colour)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
});

test("more labels than that become 7 and a grey group for the rest", () => {
  const many = points(20);
  many.y_true[19] = -1; // the server left this label out
  const { groups, groupOf } = groupLabels(many, "y_true");
  expect(groups).toHaveLength(MAX_GROUPS);
  expect(groups.at(-1)).toEqual({ name: "other labels", errors: 13, colour: null });
  expect([groupOf(6), groupOf(7), groupOf(19), groupOf(-1)]).toEqual([6, 7, 7, 7]);
});

test("a label keeps its colour whichever label the map is coloured by", () => {
  const byTrue = groupLabels(points(5), "y_true").groups;
  const byPredicted = groupLabels(points(5), "y_pred").groups;
  expect(byPredicted.map(({ name, colour }) => [name, colour])).toEqual(
    byTrue.map(({ name, colour }) => [name, colour]),
  );
});

test("only errors are counted", () => {
  const some = points(3);
  some.error = [1, 0, 0];
  const counts = groupLabels(some, "y_pred").groups.map((group) => group.errors);
  expect(counts).toEqual([0, 1, 0]);
});
