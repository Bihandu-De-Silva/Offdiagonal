import type { Shape } from "./lasso";
import type { Points } from "./points";

/** What the server stores. It works out by itself which rows are inside. */
export type Region =
  { kind: "polygon"; points: Shape } | { kind: "cluster"; cluster_id: number };

/** The server's answer. The view never counts for itself, because it draws only a sample. */
export type Saved = { selection_id: string; n_rows: number; n_errors: number };

/**
 * Sends one request at a time, and drops every request and answer that a newer one replaces.
 *
 * One at a time matters: the server calls whatever arrives last "latest". If two requests were
 * on their way together, the older one could arrive last, and the agent would describe a shape
 * that is no longer on the screen.
 */
export function newestOnly<Input, Output>(send: (input: Input) => Promise<Output>) {
  let newest = 0;
  let previous: Promise<unknown> = Promise.resolve();

  /** Resolves to undefined when something newer took its place. */
  async function request(input: Input): Promise<Output | undefined> {
    const number = ++newest;
    await previous;
    if (number !== newest) return undefined;
    const answer = send(input);
    previous = answer.catch(() => undefined);
    try {
      const output = await answer;
      return number === newest ? output : undefined;
    } catch (error) {
      if (number === newest) throw error;
      return undefined;
    }
  }
  return {
    request,
    /** Drops whatever is still on its way. */
    forget: () => void newest++,
  };
}

const count = (value: number, noun: string) =>
  `${value.toLocaleString("en")} ${noun}${value === 1 ? "" : "s"}`;
const percent = (part: number, whole: number) => `${((100 * part) / whole).toFixed(1)}%`;

/** Two short lines: how much was selected, and how that compares with everything else. */
export function describeSaved(saved: Saved, points: Points): [string, string] {
  const counts = `${count(saved.n_rows, "row")}, ${count(saved.n_errors, "error")}`;
  const others = points.n_rows - saved.n_rows;
  if (others <= 0) return [counts, "This is every row, so there is nothing to compare it with."];
  const rate = percent(saved.n_errors, saved.n_rows);
  const otherRate = percent(points.n_errors - saved.n_errors, others);
  return [counts, `${rate} wrong, against ${otherRate} of the other rows`];
}

/**
 * What the agent is told. Only the IDs and the counts: the agent gets row text from
 * describe_selection, which limits how much it returns and marks it as untrusted.
 */
export function contextFor(run: string, saved: Saved | undefined): string {
  if (!saved) return `The user cleared their selection on the error map of ${run}.`;
  return (
    `The user selected ${count(saved.n_rows, "row")} (${count(saved.n_errors, "error")}) on the ` +
    `error map of ${run}. To see them, call describe_selection with run_id "${run}" and ` +
    `selection_id "${saved.selection_id}".`
  );
}

/** Names the selection, so the answer stays about these rows if the user draws again. */
export function questionFor(run: string, saved: Saved): string {
  return `What do the rows in ${saved.selection_id} of ${run} have in common?`;
}

/** For a chat app that doesn't let the view post. "latest" finds the selection. */
export const QUESTION_TO_TYPE = "What do the rows I just selected have in common?";
