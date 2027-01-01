import { expect, test, vi } from "vitest";
import { showModes, type Mode } from "./modes";

const mode: Mode = {
  mode_id: "mode_1",
  name: "<img src=x onerror=alert(1)>",
  notes: "",
  severity: "low",
  status: "proposed",
  evidence: "not_supported",
};

function list(modes: Mode[], onConfirm = () => {}): HTMLElement {
  const section = document.createElement("section");
  section.append(document.createElement("ul"));
  showModes(section, modes, onConfirm);
  return section;
}

test("names are shown as text, and an unverified mode says so", () => {
  const section = list([mode]);
  expect(section.querySelector("img")).toBeNull();
  expect(section.textContent).toContain(mode.name);
  expect(section.textContent).toContain("Not verified");
});

test("only a proposal can be confirmed, and once", () => {
  const confirm = vi.fn();
  const buttons = list([mode, { ...mode, status: "confirmed" }], confirm).querySelectorAll("button");
  expect(buttons).toHaveLength(1);
  buttons[0]?.click();
  buttons[0]?.click();
  expect(confirm).toHaveBeenCalledExactlyOnceWith(mode);
});

test("the section is hidden while there is nothing in it", () => {
  expect(list([]).hidden).toBe(true);
  expect(list([mode]).hidden).toBe(false);
});
