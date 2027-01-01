import { expect, test } from "vitest";
import { recall, remember } from "./memory";

const view = { width: 100, height: 100, zoom: 4, x: 1000, y: 20.5 };
const memory = remember("run_1", view, "y_pred");

test("what was remembered comes back, also through JSON", () => {
  expect(recall(JSON.parse(JSON.stringify(memory)), "run_1")).toEqual(memory);
});

test("showing the changes is remembered too", () => {
  const changes = remember("run_1", view, "change");
  expect(recall(changes, "run_1")).toEqual(changes);
});

test("anything else is ignored", () => {
  const others = [null, undefined, {}, "x", { ...memory, version: 2 }, { ...memory, zoom: 0 }];
  for (const other of [...others, { ...memory, x: null }, { ...memory, by: "mood" }]) {
    expect(recall(other, "run_1")).toBeUndefined();
  }
  expect(recall(memory, "run_2")).toBeUndefined();
});
