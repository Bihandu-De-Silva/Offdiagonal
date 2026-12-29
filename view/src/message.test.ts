import { expect, test } from "vitest";
import { showMessage } from "./message";

test("replaces what was there before", () => {
  const root = document.createElement("main");
  showMessage(root, "first");
  showMessage(root, "second");
  expect(root.textContent).toBe("second");
});

test("shows markup as text instead of running it", () => {
  const root = document.createElement("main");
  const hostile = '<img src="x" onerror="alert(1)">';
  showMessage(root, hostile);
  expect(root.querySelector("img")).toBeNull();
  expect(root.textContent).toBe(hostile);
});
