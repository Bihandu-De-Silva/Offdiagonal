import { NOT_COMPARED, type Points } from "./points";

/** More colours than this can't be told apart. */
export const MAX_GROUPS = 8;

export type ColourBy = "y_true" | "y_pred" | "change";

export type Group = {
  name: string;
  /** How many of the errors on the map are in this group. For "fixed", how many there were. */
  errors: number;
  /** Place in the palette, or null for the grey "other" group. */
  colour: number | null;
  /** These are correct now, so they are rings and not discs. */
  isRing?: boolean;
};

export type Grouping = {
  groups: Group[];
  /** The group of the label at this place in `labels`. -1 is a label the server left out. With
   * the change since the older model it is the group itself. */
  groupOf: (label: number) => number;
};

/**
 * Gives each label a colour, or the 7 with the most errors plus "other" when there are over 8.
 *
 * A label keeps its colour when you switch between true and predicted labels, because the server
 * sorts the labels once for both.
 */
export function groupLabels(points: Points, by: ColourBy): Grouping {
  if (by === "change") return groupChanges(points);
  const { labels } = points;
  // When labels were left out, the list is already far longer than MAX_GROUPS.
  const named = labels.length <= MAX_GROUPS ? labels.length : MAX_GROUPS - 1;
  const groups: Group[] = labels
    .slice(0, named)
    .map((name, colour) => ({ name, errors: 0, colour }));
  if (named < labels.length) groups.push({ name: "other labels", errors: 0, colour: null });

  const groupOf = (label: number) => (label >= 0 && label < named ? label : named);
  points[by].forEach((label, point) => {
    const group = groups[groupOf(label)];
    if (group && points.error[point]) group.errors += 1;
  });
  return { groups, groupOf };
}

/** In the order of the numbers in points.ts. */
const CHANGES: Omit<Group, "errors">[] = [
  { name: "still wrong", colour: 0 },
  { name: "newly wrong", colour: 3 },
  { name: "fixed", colour: 2, isRing: true },
  { name: "wrong, not in the older run", colour: null },
];

function groupChanges({ change }: Points): Grouping {
  const groups = CHANGES.map((group, kind) => ({
    ...group,
    errors: change.filter((one) => one === kind).length,
  }));
  if (!groups[NOT_COMPARED]?.errors) groups.pop();
  return { groups, groupOf: (kind) => kind };
}
