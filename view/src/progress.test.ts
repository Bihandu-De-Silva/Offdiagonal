import { expect, test } from "vitest";
import contract from "../e2e/contract.json" with { type: "json" };
import { progressIn, whenReady } from "./progress";

const notReady = () => Promise.reject(new Error(contract.run_not_ready));
const noPause = () => Promise.resolve();

test("the progress is shown without the advice for the agent", () => {
  expect(progressIn(new Error(contract.run_not_ready))).toBe(
    "The run is 10% done, now embedding.",
  );
  expect(progressIn(new Error("RUN_NOT_READY: Something else."))).toBe("Something else.");
  expect(progressIn(new Error("RUN_FAILED: Call get_run to find out."))).toBeUndefined();
  expect(progressIn("RUN_NOT_READY: not an error")).toBeUndefined();
});

test("it tries again until the run is ready", async () => {
  const answers = [notReady, notReady, () => Promise.resolve("points")];
  const shown: string[] = [];
  const result = await whenReady(
    () => (answers.shift() ?? notReady)(),
    (text) => shown.push(text),
    noPause,
  );
  expect(result).toBe("points");
  expect(shown).toHaveLength(2);
});

test("it stops when the run fails", async () => {
  const answers = [notReady, () => Promise.reject(new Error("RUN_FAILED: The disk is full."))];
  const attempt = () => (answers.shift() ?? notReady)();
  await expect(whenReady(attempt, () => undefined, noPause)).rejects.toThrow("disk is full");
  expect(answers).toHaveLength(0);
});
