import { expect, test } from "vitest";
import { explainFailure, stateOf, type Facts } from "./state";

const NOTHING: Facts = {
  superseded: false,
  failed: false,
  processing: false,
  loaded: false,
  drawing: false,
  saving: false,
  selected: false,
};

test("each state follows from what is true", () => {
  const loaded = { ...NOTHING, loaded: true };
  expect(stateOf(NOTHING)).toBe("loading");
  expect(stateOf({ ...NOTHING, processing: true })).toBe("processing");
  expect(stateOf(loaded)).toBe("ready");
  expect(stateOf({ ...loaded, selected: true })).toBe("selected");
  expect(stateOf({ ...loaded, saving: true })).toBe("saving");
  expect(stateOf({ ...loaded, drawing: true, selected: true })).toBe("drawing");
  expect(stateOf({ ...loaded, failed: true, selected: true })).toBe("error");
});

test("a superseded map stays superseded, whatever happens to it", () => {
  const everything = Object.fromEntries(Object.keys(NOTHING).map((key) => [key, true])) as Facts;
  expect(stateOf(everything)).toBe("superseded");
});

test("a deleted run can't be tried again, and anything else can", () => {
  const gone = explainFailure(new Error("NOT_FOUND: no such run. The most recent runs are: x."));
  expect(gone).toMatchObject({ canRetry: false });
  expect(gone.text).toContain("no longer exists");
  expect(gone.text).not.toContain("recent");
  expect(explainFailure(new Error("NOT_FOUND: there are no runs yet.")).canRetry).toBe(false);
  expect(explainFailure("Timed out")).toEqual({
    text: "The map could not be loaded. Timed out",
    canRetry: true,
  });
  const failed = new Error("Error executing tool get_map_points: RUN_FAILED: The disk is full.");
  expect(explainFailure(failed).text).toBe("The map could not be loaded. The disk is full.");
});
