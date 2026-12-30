import { expect, test } from "vitest";
import type { Points } from "./points";
import { contextFor, describeSaved, newestOnly, questionFor } from "./selection";

/** A server that answers only when told to. */
function slowServer() {
  const sent: string[] = [];
  const waiting: { answer: (value: string) => void; fail: (reason: Error) => void }[] = [];
  const send = (input: string) => {
    sent.push(input);
    return new Promise<string>((answer, fail) => waiting.push({ answer, fail }));
  };
  return { sent, waiting, ...newestOnly(send) };
}

const settle = () => new Promise((resolve) => setTimeout(resolve));

test("the answer to an older request is ignored", async () => {
  const { waiting, request } = slowServer();
  const first = request("first");
  await settle();
  const second = request("second");
  waiting[0]?.answer("late");
  expect(await first).toBeUndefined();
  await settle();
  waiting[1]?.answer("current");
  expect(await second).toBe("current");
});

test("the newest request reaches the server last, and skipped ones never do", async () => {
  const { sent, waiting, request } = slowServer();
  void request("first");
  await settle();
  const second = request("second");
  void request("third");
  await settle();
  expect(sent).toEqual(["first"]); // the others wait for its answer
  waiting[0]?.answer("");
  await settle();
  expect(sent).toEqual(["first", "third"]);
  expect(await second).toBeUndefined();
});

test("a failure is reported, unless something newer was asked", async () => {
  const { waiting, request } = slowServer();
  const only = request("only");
  await settle();
  waiting[0]?.fail(new Error("no rows"));
  await expect(only).rejects.toThrow("no rows");

  const older = request("older");
  await settle();
  const newer = request("newer");
  waiting[1]?.fail(new Error("no rows"));
  expect(await older).toBeUndefined();
  await settle();
  waiting[2]?.answer("fine");
  expect(await newer).toBe("fine");
});

test("clearing drops an answer that is still on its way", async () => {
  const { waiting, request, forget } = slowServer();
  const answer = request("shape");
  await settle();
  forget();
  waiting[0]?.answer("too late");
  expect(await answer).toBeUndefined();
});

test("a selection is compared with the rows outside it", () => {
  const points = { n_rows: 1000, n_errors: 140 } as Points;
  const describe = (n_rows: number, n_errors: number) =>
    describeSaved({ selection_id: "sel_1", n_rows, n_errors }, points);
  expect(describe(40, 20)).toEqual(["40 rows, 20 errors", "50.0% wrong, against 12.5% of the other rows"]);
  expect(describe(1, 1)[0]).toBe("1 row, 1 error");
  expect(describe(1000, 140)[1]).toContain("nothing to compare");
});

test("the agent is told where to look and how many rows there are, and nothing else", () => {
  const saved = { selection_id: "sel_1", n_rows: 40, n_errors: 1, text: "private" };
  expect(contextFor("run_1", saved)).toBe(
    "The user selected 40 rows (1 error) on the error map of run_1. To see them, call " +
      'describe_selection with run_id "run_1" and selection_id "sel_1".',
  );
  expect(questionFor("run_1", saved)).toContain("sel_1 of run_1");
  expect(contextFor("run_1", undefined)).toContain("cleared");
});
